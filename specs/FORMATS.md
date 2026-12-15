# Ctrl+F Helsinki — Binary Storage & Wire Formats

Four minimal, zero-dependency, `mmap`-friendly binary formats (`.cfobj`, `.cftil`, `.cfthm`, `.cftxt`)
designed for zero-GPU aerial visual search across `3.10M` physical objects on a tiny €3.79/mo CPU VPS.
All integers and floats are little-endian, and every vector section is **64-byte cache-line aligned**
so ARM64 NEON / x86_64 AVX2 loops never straddle cache lines and Rust casts directly into typed slices
with zero copying.

---

## 1. `.cfobj` (v3) — Spatial-Semantic Object Pack

One self-describing file holding all physical objects sorted by their **2D Hilbert curve index**
over a `256 × 256` spatial grid (`order = 8`, `65,536` cells). Every spatial cell `(gx, gy)` is a
single contiguous slice `cell_offsets[h] .. cell_offsets[h + 1]`.

```
Offset          Section                                     Alignment   Hot / Cold
──────────────────────────────────────────────────────────────────────────────────────────
0               Header (4096 B)                             4096 B      Header
off_calib       Calibration & PCA-512 basis (~4.2 MB)         64 B      Read once
off_cells       Hilbert cell_offsets: u32[65537] (256 KB)     64 B      Hot RAM
off_fg_sq4      4-bit PCA-256 fg:     u8[N × 128] (128 B/o)   64 B      Hot RAM
off_ctx_sq4     4-bit PCA-256 ctx:    u8[N × 128] (128 B/o)   64 B      Hot RAM
off_meta        ObjMeta struct:       24 B × N                64 B      Hot RAM
off_pca_rec     PcaRecord[N]:         1,032 B × N             64 B      Cold SSD (QD=32 pread)
                  (interleaved fg_q[512] + ctx_q[512] + fg_s + ctx_s on one 4 KB NVMe page)
off_fg_s_hot    Stage-1 fg scale:     f32[N] (4 B/o)          64 B      Hot RAM
off_ctx_s_hot   Stage-1 ctx scale:    f32[N] (4 B/o)          64 B      Hot RAM
off_poly        16-pt polygons:       u8[N × 32]              64 B      Cold mmap (MADV_RANDOM)
```

- **Stage 1 (`SQ4-PCA256`, `256 B/obj` hot RAM):** Two 4-bit quantized top-256 PCA views (`[-7..+7]`
  biased by `+7` into nibbles) scanned via ARM64 NEON `vdotq_s32` / x86_64 AVX2 `_mm256_maddubs_epi16`
  using a zero-write per-thread L1 min-heap. Reaches **99.3%–100.0% Top-50 recall** at 4–8× fewer
  cold SSD reads than 1-bit `POPCNT`.
- **Stage 2 (`PcaRecord`, `1,032 B/obj` cold SSD):** Interleaving `fg_q`, `ctx_q`, `fg_s`, and `ctx_s`
  on one 4 KB SSD page halves random IOPS; reading candidates via `QD=32` parallel `pread` achieves
  `31.6×` faster cold-SSD throughput (`2,748 ms → 87 ms` uncached on NVMe). A second Whitened-QE pass
  reads the already-faulted candidates directly via `mmap` with zero syscalls.

### Header (`4096` bytes, zero-padded)
| Offset | Type | Field | Description |
|---:|---|---|---|
| `0` | `[u8; 8]` | `magic` | `"CFOBJ001"` |
| `8` | `u32` | `version` | `3` |
| `12` | `u32` | `n_objects` | Total physical objects `N` |
| `16` | `u32` | `n_fine` | Fine-scale objects (`scale_id == 0`) |
| `20` | `u32` | `n_coarse` | Mid/coarse-scale objects (`scale_id == 1`) |
| `24` | `u32` | `full_dims` | `1024` (SigLIP 2 Large) |
| `28` | `u32` | `pca_dims` | `512` (centered PCA rerank basis) |
| `32` | `u32` | `grid_n` | `256` (`256 × 256 = 65,536` Hilbert cells) |
| `36` | `u32` | `poly_pts` | `16` vertices per polygon |
| `40` | `f32` | `logit_scale` | SigLIP 2 `logit_scale.exp()` |
| `44` | `f32` | `logit_bias` | SigLIP 2 `logit_bias` |
| `48` | `[f32; 4]` | `bounds_tm35` | `[xmin, ymin, xmax, ymax]` in EPSG:3067 (meters) |
| `64` | `[f32; 4]` | `bounds_wgs` | `[lon0, lat0, lon1, lat1]` in WGS84 |
| `80` | `[u64; 10]` | `section_offsets` | Byte offsets of the sections above |

### Calibration Section (`off_calib`, contiguous `f32` arrays)
1. `mu_fg[1024]`, `mu_ctx[1024]` — empirical means of `V_fg` and `V_ctx`
2. `proj_fg[512 × 1024]`, `proj_ctx[512 × 1024]` — row-major PCA-512 bases
3. `eig_fg[512]`, `eig_ctx[512]` — empirical eigenvalues `λ_i` (diagonal covariance `Σ`)

One PCA rotation powers four capabilities with zero extra structures: `SQ4-PCA256` Stage 1,
`8×`-compressed `int8` Stage 2, `1 µs` diagonal Whitened-QE (`w_i = z_i / (λ_i + 0.015)`),
and precomputed Mahalanobis rarity (`sum_i z_i² / (λ_i + 0.015)`).

### `ObjMeta` (`24` bytes per object, `#[repr(C)]`)
| Offset | Type | Field | Description |
|---:|---|---|---|
| `0` | `[f32; 4]` | `bbox_tm35` | `[x0, y0, x1, y1]` in EPSG:3067 meters |
| `16` | `f32` | `area_m2` | Mask area in square meters |
| `20` | `u16` | `rarity_x100` | Precomputed Mahalanobis rarity × 100 (`0` if excluded) |
| `22` | `u8` | `sam_iou_u8` | SAM 2 predicted IoU × 255 |
| `23` | `u8` | `flags` | bit 0: `scale_id` (`0` = fine 5 cm, `1` = mid/coarse) |

---

## 2. `.cftil` — Hilbert-Ordered WebP Map Tile Pack

Single flat file holding `z=11..19` Web Mercator WebP tiles (`256×256`) with content deduplication
(identical open-sea tiles share one 180-byte WebP blob).

```
Offset          Section
──────────────────────────────────────────────────────────────────
0               Header (64 B): magic="CFTIL001", version=1, z_min, z_max, n_tiles, dir_offset, data_offset, sea_off_len
dir_offset      Sorted TileEntry[n_tiles] (16 B each):
                  u64 key        = (z << 48) | hilbert(1 << z, tx, ty)
                  u64 off_len    = (byte_offset << 20) | byte_len   (max 1 MB/tile, 16 TB file)
data_offset     Concatenated WebP blobs in strict Hilbert order
```

Because tiles are stored in strict 2D Hilbert order, **100% of aligned `2×2` and `4×4` tile blocks**
map to consecutive Hilbert keys (`[k0..k0+4)` / `[k0..k0+16)`) and sit literally back-to-back in a
single contiguous chunk on SSD (`0 B` gap).

---

## 3. `.cfthm` — `O(1)` WebP Thumbnail Pack

Indexed directly by the exact same Hilbert-sorted `object_id` (`0..N-1`) as `.cfobj`.

```
Offset          Section
──────────────────────────────────────────────────────────────────
0               Header (64 B): magic="CFTHM001", version=1, n_objects, thumb_px=96, reserved
64              u64 offsets[n_objects + 1]   (len(id) = offsets[id+1] - offsets[id])
...             Concatenated 96×96 WebP thumbnails (~1.0 KB/obj)
```

---

## 4. `.cftxt` (v2) — Pure-Rust SigLIP 2 Text Tower + Zero-Heap BPE Pack

Single flat file powering the zero-dependency pure-Rust SigLIP 2 text encoder (`server/src/cftxt.rs`):

```
Offset          Section                                        Hot / Cold
────────────────────────────────────────────────────────────────────────────────────
0               Header (128 B): magic="CFTXT001", version=2, vocab=256k, d=1024, L=24, ffn=4096, seq=64
off_vocab       Packed UTF-8 piece strings (1.9 MB)            Single-char/byte seed at boot
off_merges      Sorted MergeEntry[M] (16 B: u64 key, u32 rank, u32 out)  Zero-heap mmap binary search (0 MB RAM!)
off_tok_emb     Token embedding table: i8[256k×1024]+f32       Cold SSD mmap (0 MB RAM!)
off_pos_emb     Position embeddings:   f32[64 × 1024]          Hot RAM (256 KB)
off_layers      24 Transformer layers (per-row int8)           Hot RAM (~305 MB)
off_final       Final LayerNorm + Head projection (int8)       Hot RAM (~1 MB)
```

---

## 5. Binary HTTP Wire Protocols

All binary endpoints return `application/octet-stream` with little-endian framing:

- **`/tile_block2/{yr}/{z}/{bx}/{by}`** (`immutable`): Aligned `2×2` Hilbert block (`tx = bx*2..+2, ty = by*2..+2`, `~23–30 KB`, 1 contiguous SSD read, 100% browser & CDN cacheable). Repeated `[u32 tx][u32 ty][u32 len][webp[len]]`.
- **`/tile_pyramid/{yr}/{z0}/{z1}`** (`immutable`, `z1 <= 14`): Whole-metro low-zoom stream (`z=11..13` across all `564 km²` = `192` tiles = `1.72 MB`). Repeated `[u32 z][u32 tx][u32 ty][u32 len][webp[len]]`.
- **`/tile_shaft?z0=&z1=&lon=&lat=`**: Vertical foveated zoom cone (`2×2` centered tiles across `z0..=z1`, e.g. `z=15..19` = `20` tiles = `~145 KB` in 1 RTT). Same 16-byte header per tile as `/tile_pyramid`.
- **`/thumbs_batch?ids=...`** (`immutable`): Single-RTT thumbnail grid for Results / Refine / Count. Repeated `[u32 id][u32 len][webp[len]]`.
- **`/search_bin?...`**: Hybrid binary frame (`3.4×` smaller raw than JSON):
  `[u32 meta_len][u32 n_heat][u32 poly_len][meta_json][6×f32 heat_hdr (if n_heat>0)][n_heat × 5 B (u16 qx, u16 qy, u8 qsc)][poly_bytes (u8 nv, u8[2*nv])]`.
- **`/viewport_polys.bin?lon0=&lat0=&lon1=&lat1=`** (`7.7×` smaller raw than JSON):
  Repeated `[u32 id][7×f32 lon,lat,area,x0,y0,x1,y1][u8 nv][u8[2*nv] poly_q]`.
- JSON endpoints (`/search`, `/view_matches`, `/viewport_polys`, `/pick`, `/count_init`, `/count_draw`) remain available for CLI inspection and scripting (alongside binary `/search_bin`, `/view_matches_bin`, and `/viewport_polys.bin`).
