# Ctrl+F Helsinki

**[Live Demo → helsinki.lassetammela.fi](https://helsinki.lassetammela.fi)**

An interactive, 100% VLM-free, zero-GPU aerial visual search and object-counting engine
covering **564.1 km²** of Greater Helsinki (Helsinki + Vantaa + Helsinki-Vantaa Airport + Otaniemi/Aalto)
at uniform **5 cm/px** — serving **3,098,958** pre-segmented physical objects from a single
**0-crate pure-Rust binary** running on a **2-vCPU Hetzner `cx23` VPS**.

## What It Does

- **Text & Visual Search:** Type `"airplane"`, `"backyard trampoline"`, `"bright red car"`,
  `"solar panels"`, or click any object on the map to find visually similar objects across the metro area.
- **Embedding Algebra & Spatial Joins:** Combine concepts (`tennis court -red clay`) or spatial
  relations (`boat or sailboat near wooden pier`).
- **Interactive Refinement (`+Yes / −No`) & Unbiased Counting (`Count`):** Multi-modal log-odds
  prototype refinement plus Neyman-stratified human-in-the-loop auditing with honest 95% confidence
  intervals — no VLM required.
- **Rare / Weird Mode:** One-click precomputed Mahalanobis outlier ranking across all 3.10M objects.

## Architecture

Offline GPU indexing runs once (`pipeline/`); production serving (`server/`) uses **zero GPUs,
zero Python, zero databases, zero external APIs, and zero external Rust crates** (`[dependencies]`
is empty in `server/Cargo.toml`):

```
Offline GPU Indexing                    Flat mmap Storage (specs/FORMATS.md)       Production Server (0 Crates)
────────────────────                    ────────────────────────────────────       ────────────────────────────
3-scale SAM 2.1 Large (5/20/40cm)  ──▶  metro-5cm-v3.cfobj  (4.19 GB, 868 MB RAM)  ctrl-f-server (~1 MB binary)
Dual-view SigLIP 2 (V_fg + V_ctx)  ──▶  metro-5cm-v3.cfthm  (3.04 GB, 96px WebP)     ├── SQ4-PCA256 NEON/AVX2 Stage 1
Multi-WMS Hilbert tile pyramid     ──▶  metro-5cm.cftil     (3.49 GB, 574k tiles)    ├── QD=32 pread Stage 2 + mmap QE
SigLIP 2 text tower + Gemma BPE    ──▶  siglip2-text.cftxt  (554 MB, 0 MB vocab RAM) ├── Pure-Rust 24-layer Transformer
                                                                                     └── WebGL2 tile + heatmap UI
```

### Production Footprint (`3,098,958` Objects, `564.1 km²`)

| Metric | Measured Value |
|---|---:|
| Physical objects indexed (`5 cm/px`) | `3,098,958` (`3,021,542` fine + `77,416` mid/coarse) |
| Server cold boot (`2-vCPU` Hetzner `cx23`) | `~0.6 s` (`902 KB` stripped `x86-64-v3` binary w/ runtime AVX-512BW) |
| Hot working set (`2-vCPU` Hetzner `cx23`) | `~1.3 GiB` (`868 MB` `.cfobj` hot + `305 MB` `.cftxt` layers) |
| Total cold `mmap` bundle on NVMe | `10.8 GiB` (`.cfobj` + `.cfthm` + `.cftil` + `.cftxt`) |
| Warm end-to-end search (`2-vCPU` Skylake VPS) | `105–135 ms` (`80 ms` 2-stage vector search; `23–32 ms` on 10-core AVX2) |
| Brand-new uncached text encoding (`2-vCPU` CPU) | `~0.7–0.85 s` once (pure-Rust 24-layer SigLIP 2, then cached) |
| Rust external crate dependencies | **`0`** (`std` + POSIX `mmap`/`pread` + NEON/AVX2/AVX-512BW) |

## Repository Structure

```
server/           0-crate pure-Rust HTTP & search engine (strict 4-layer DAG, 14 unit tests, 2 benches)
  src/mmap.rs     Bounds- & alignment-checked POSIX mmap + madvise hints
  src/pool.rs     Persistent generation-barrier thread pool (zero spawn churn)
  src/geo.rs      ETRS-TM35FIN ↔ WGS84 projection, Hilbert curves, SpatialGrid
  src/http.rs     Bounded HTTP/1.1 keep-alive server with write_vectored
  src/cfobj.rs    .cfobj v3 reader: NEON/AVX2 SQ4-PCA256 Stage 1 + QD=32 pread Stage 2
  src/cftxt.rs    Pure-Rust 24-layer int8 SigLIP 2 text tower + zero-heap mmap BPE
  src/media.rs    .cftil Hilbert WebP tile archive + .cfthm O(1) thumbnail archive
  src/count.rs    Neyman-stratified human-in-the-loop counting sessions
  src/engine.rs   Retrieval, adaptive fg/ctx fusion, Whitened-QE, spatial joins
  src/wire.rs     JSON & compact binary HTTP wire encoders/parsers
  src/main.rs     CLI entrypoint & thin HTTP router
pipeline/         Offline GPU indexer (index.py) and bundle packers (pack_cfobj/cftil/cftxt.py)
web/              Strict TypeScript frontend (zero runtime deps; compiled via `tsc -p web/tsconfig.json`)
  index.html      Semantic shell + config bootstrap
  styles.css      Glassmorphic HUD, results drawer, and audit modal styles
  src/            types.d.ts, geo, api, gl (WebGL2 tiles + heatmap), tiles, overlay, camera, modals, main
  dist/           Compiled native ES modules served directly by ctrl-f-server
specs/            Binary format specifications (FORMATS.md) and exact municipal border polygons
```

## Build & Run

### 1. Build, Test & Lint the Rust Server

```bash
cd server
RUSTFLAGS="-C target-cpu=native" cargo test --locked
cargo clippy --locked --all-targets -- -D warnings
RUSTFLAGS="-C target-cpu=native" cargo build --release --locked --bin ctrl-f-server
```

### 2. Run Against Packed Bundles

```bash
./server/target/release/ctrl-f-server \
  --cfobj data/bundle/metro-5cm-v3.cfobj \
  --thumbs data/bundle/metro-5cm-v3.cfthm \
  --tiles data/bundle/metro-5cm.cftil \
  --text data/bundle/siglip2-text.cftxt \
  --border specs/metro_5cm_border.json \
  --query-cache data/bundle/common_queries.qcache \
  --port 8765
```

### 3. Offline Indexing & Packing (GPU)

```bash
uv sync
uv run python -m pipeline.pack_cftxt data/bundle/siglip2-text.cftxt
uv run python -m pipeline.index data/obj_shards/hel --save-thumbs --border-json specs/helsinki_border.json
uv run python -m pipeline.pack_cfobj data/obj_shards/hel data/bundle/metro-5cm-v3.cfobj --thumbs-out data/bundle/metro-5cm-v3.cfthm
uv run python -m pipeline.pack_cftil data/bundle/helsinki-2026.cftil --z-min 11 --z-max 19
```

## Data Attribution & License

- **City of Helsinki** — True Orthophoto `Ortoilmakuva_2026_5cm` (`kartta.hel.fi`), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
- **City of Vantaa** — Orthophoto `historia:orto_2023` (`gis.vantaa.fi`), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
- **Surrounding dark reference basemap** — Esri `World_Dark_Gray_Base`.
- **Code** — [MIT License](LICENSE).
