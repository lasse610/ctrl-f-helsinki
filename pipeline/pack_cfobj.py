"""Pack an object index OR raw `.npz` shard directory into a single Hilbert-sorted `.cfobj` file.

Streaming out-of-core packer: handles millions of objects in <2 GB RAM with zero intermediate
uncompressed merge copy! See `specs/FORMATS.md` for the exact byte layout.

Usage:
  uv run python -m pipeline.pack_cfobj data/obj_shards/hel-full-2026 data/bundle/helsinki-full.cfobj
  uv run python -m pipeline.pack_cfobj data/index_objects/hel-core-v2 data/bundle/hel-core.cfobj
"""

from __future__ import annotations

import argparse
import json
import struct
import time
from pathlib import Path

import numpy as np
from pyproj import Transformer

MAGIC = b"CFOBJ001"
VERSION = 3
HEADER_SIZE = 4096
ALIGN = 64
GRID_N = 256
PCA_DIMS = 512
SQ4_DIMS = 256
FULL_DIMS = 1024

SIGLIP2_LARGE_LOGIT_SCALE = 108.04971313476562
SIGLIP2_LARGE_LOGIT_BIAS = -16.347614288330078

META_DTYPE = np.dtype([
    ("x0", "<f4"), ("y0", "<f4"), ("x1", "<f4"), ("y1", "<f4"),
    ("area_m2", "<f4"),
    ("rarity_x100", "<u2"),
    ("sam_iou_u8", "u1"),
    ("flags", "u1"),
], align=False)
assert META_DTYPE.itemsize == 24

# v2 interleaved cold record (1,032 B): both views + scales sit on one 4 KB SSD page (2x fewer random NVMe reads!)
PCA_REC_DTYPE = np.dtype([
    ("fg_q", "i1", (PCA_DIMS,)),
    ("ctx_q", "i1", (PCA_DIMS,)),
    ("fg_s", "<f4"),
    ("ctx_s", "<f4"),
], align=False)
assert PCA_REC_DTYPE.itemsize == 1032


def hilbert_xy2d(n: int, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Vectorized 2D (x, y) in [0, n) -> Hilbert curve index in [0, n*n)."""
    x = x.astype(np.int64, copy=True)
    y = y.astype(np.int64, copy=True)
    d = np.zeros_like(x)
    s = n >> 1
    while s > 0:
        rx = (x & s) > 0
        ry = (y & s) > 0
        d += s * s * ((3 * rx.astype(np.int64)) ^ ry.astype(np.int64))
        rot = ~ry
        flip = rot & rx
        x = np.where(flip, (n - 1) - x, x)
        y = np.where(flip, (n - 1) - y, y)
        nx = np.where(rot, y, x)
        ny = np.where(rot, x, y)
        x, y = nx, ny
        s >>= 1
    return d.astype(np.uint32)


def fit_pca_from_sample(X: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    X64 = X.astype(np.float64)
    mu = X64.mean(axis=0)
    X64 -= mu
    _, S, Vt = np.linalg.svd(X64, full_matrices=False)
    proj = np.ascontiguousarray(Vt[:k], dtype=np.float32)
    eig = np.ascontiguousarray((S[:k] ** 2) / len(X64), dtype=np.float32)
    return mu.astype(np.float32), proj, eig


def align_up(pos: int) -> int:
    return (pos + (ALIGN - 1)) & ~(ALIGN - 1)


def compute_layout(N: int) -> tuple[list[int], int]:
    """Compute exact 64-byte-aligned v3 section offsets:
    Hot RAM: 4-bit PCA-256 (128 B/view) + ObjMeta (24 B) + f32 scales (4 B/view).
    Cold SSD: interleaved PcaRecord[N] (1,032 B/obj) + poly_u8 (32 B/obj).
    """
    calib_bytes = (2 * FULL_DIMS + 2 * PCA_DIMS * FULL_DIMS + 2 * PCA_DIMS) * 4
    sizes = [
        calib_bytes,                      # 0: calibration floats
        (GRID_N * GRID_N + 1) * 4,        # 1: cell_offsets u32
        N * (SQ4_DIMS // 2),              # 2: fg_sq4 u8[N, 128] (4-bit PCA-256, SIMD-nibble packed!)
        N * (SQ4_DIMS // 2),              # 3: ctx_sq4 u8[N, 128] (4-bit PCA-256, SIMD-nibble packed!)
        N * 24,                           # 4: obj_meta
        N * PCA_REC_DTYPE.itemsize,       # 5: interleaved PcaRecord[N] (1,032 B/obj, cold SSD)
        N * 4,                            # 6: fg_s_hot f32[N] (hot Stage-1 scale)
        N * 4,                            # 7: ctx_s_hot f32[N] (hot Stage-1 scale)
        0,                                # 8: unused in v3
        N * 16 * 2,                       # 9: poly_u8 u8[N, 16, 2] (cold SSD)
    ]
    pos = HEADER_SIZE
    offsets = []
    for sz in sizes:
        if sz == 0:
            offsets.append(0)
            continue
        pos = align_up(pos)
        offsets.append(pos)
        pos += sz
    return offsets, pos


def pack_sq4_256(z_i8: np.ndarray) -> np.ndarray:
    """Pack int8 PCA[:, :256] into 128 bytes/row with 16-byte SIMD-aligned lo/hi nibbles ([-7..+7] + 7)."""
    q4 = (np.clip(np.round(z_i8[:, :SQ4_DIMS].astype(np.float32) / 18.0), -7, 7).astype(np.int32) + 7).astype(np.uint8)
    # Each 32-dim block packs dims[0..16] into low nibbles and dims[16..32] into high nibbles -> zero NEON shuffle!
    blk = q4.reshape(-1, SQ4_DIMS // 32, 2, 16)
    return (blk[:, :, 0, :] | (blk[:, :, 1, :] << 4)).reshape(-1, SQ4_DIMS // 2)


def iter_source_chunks(src_dir: Path):
    """Yield (v_fg, s_fg, v_ctx, s_ctx, bbox, area, iou, scale_id, poly_u8) chunks from shards or merged dir."""
    if (src_dir / "meta.json").exists():
        meta = json.loads((src_dir / "meta.json").read_text())
        N = int(meta["n_objects"])
        v_fg = np.memmap(src_dir / "v_fg.bin", dtype=np.int8, mode="r", shape=(N, FULL_DIMS))
        s_fg = np.memmap(src_dir / "s_fg.bin", dtype=np.float16, mode="r", shape=(N,))
        v_ctx = np.memmap(src_dir / "v_ctx.bin", dtype=np.int8, mode="r", shape=(N, FULL_DIMS))
        s_ctx = np.memmap(src_dir / "s_ctx.bin", dtype=np.float16, mode="r", shape=(N,))
        bbox = np.memmap(src_dir / "bbox_tm35.bin", dtype=np.float32, mode="r", shape=(N, 4))
        area = np.memmap(src_dir / "area_m2.bin", dtype=np.float32, mode="r", shape=(N,))
        iou = np.memmap(src_dir / "sam_iou.bin", dtype=np.float16, mode="r", shape=(N,))
        sc = np.memmap(src_dir / "scale_id.bin", dtype=np.uint8, mode="r", shape=(N,)) if (src_dir / "scale_id.bin").exists() else None
        poly = np.memmap(src_dir / "poly_u8.bin", dtype=np.uint8, mode="r", shape=(N, 16, 2)) if (src_dir / "poly_u8.bin").exists() else None
        for i in range(0, N, 65536):
            j = min(i + 65536, N)
            yield (
                v_fg[i:j], s_fg[i:j], v_ctx[i:j], s_ctx[i:j],
                bbox[i:j], area[i:j], iou[i:j],
                sc[i:j] if sc is not None else np.zeros(j - i, dtype=np.uint8),
                poly[i:j] if poly is not None else np.zeros((j - i, 16, 2), dtype=np.uint8),
                None, None,
            )
    else:
        for f in sorted(src_dir.glob("*.npz")):
            d = np.load(f)
            m = len(d["area_m2"])
            if m == 0:
                continue
            yield (
                d["v_fg"], d["s_fg"], d["v_ctx"], d["s_ctx"],
                d["bbox_tm35"], d["area_m2"], d["sam_iou"],
                d["scale_id"] if "scale_id" in d else np.zeros(m, dtype=np.uint8),
                d["poly_u8"] if "poly_u8" in d else np.zeros((m, 16, 2), dtype=np.uint8),
                d["thumbs_data"] if "thumbs_data" in d else None,
                d["thumbs_len"] if "thumbs_len" in d else None,
            )


def main() -> None:
    ap = argparse.ArgumentParser(description="Stream-pack shards or merged index into single-file .cfobj (+ optional .cfthm)")
    ap.add_argument("src_dir", type=Path, help="Input shard dir (*.npz) OR merged index dir (meta.json)")
    ap.add_argument("out_file", type=Path, help="Output .cfobj path")
    ap.add_argument("--thumbs-out", type=Path, default=None, help="Optional Hilbert-aligned .cfthm WebP thumbnail archive")
    ap.add_argument("--logit-scale", type=float, default=SIGLIP2_LARGE_LOGIT_SCALE)
    ap.add_argument("--logit-bias", type=float, default=SIGLIP2_LARGE_LOGIT_BIAS)
    a = ap.parse_args()

    t0 = time.perf_counter()
    rng = np.random.default_rng(42)

    # PASS 1: Read lightweight metadata + stratified 40k vector sample for PCA-512
    bboxes, areas, ious, scales, tlens = [], [], [], [], []
    samp_fg, samp_ctx = [], []
    is_shards = not (a.src_dir / "meta.json").exists()
    n_files = len(list(a.src_dir.glob("*.npz"))) if is_shards else 1
    per_chunk_samp = max(16, int(45_000 / max(1, n_files if is_shards else 16)))

    for vf, sf, vc, sc, b, ar, io_, sid, _, _, tl in iter_source_chunks(a.src_dir):
        m = len(ar)
        bboxes.append(np.array(b, dtype=np.float32))
        areas.append(np.array(ar, dtype=np.float32))
        ious.append(np.array(io_, dtype=np.float16))
        scales.append(np.array(sid, dtype=np.uint8))
        if a.thumbs_out is not None:
            tlens.append(np.array(tl, dtype=np.uint32) if tl is not None else np.zeros(m, dtype=np.uint32))
        k = min(m, per_chunk_samp)
        pick = rng.choice(m, k, replace=False)
        samp_fg.append(vf[pick].astype(np.float32) * sf[pick].astype(np.float32)[:, None])
        samp_ctx.append(vc[pick].astype(np.float32) * sc[pick].astype(np.float32)[:, None])

    bbox = np.concatenate(bboxes, axis=0)
    area = np.concatenate(areas, axis=0)
    iou = np.concatenate(ious, axis=0)
    scale_id = np.concatenate(scales, axis=0)
    N = len(area)
    n_coarse = int((scale_id == 1).sum())
    print(f"[1/4] Scanned {N:,} objects ({N - n_coarse:,} fine + {n_coarse:,} coarse) in {time.perf_counter()-t0:.1f}s", flush=True)

    # Compute 2D Hilbert curve order (smallest fine objects first within each cell)
    xmin, ymin = float(bbox[:, 0].min()), float(bbox[:, 1].min())
    xmax, ymax = float(bbox[:, 2].max()), float(bbox[:, 3].max())
    cx = (bbox[:, 0] + bbox[:, 2]) * 0.5
    cy = (bbox[:, 1] + bbox[:, 3]) * 0.5
    gx = np.clip(((cx - xmin) / max(xmax - xmin, 1.0) * GRID_N).astype(np.int64), 0, GRID_N - 1)
    gy = np.clip(((cy - ymin) / max(ymax - ymin, 1.0) * GRID_N).astype(np.int64), 0, GRID_N - 1)
    h_idx = hilbert_xy2d(GRID_N, gx, gy)

    perm = np.lexsort((area, scale_id, h_idx)).astype(np.uint32)
    inv_perm = np.empty(N, dtype=np.uint32)
    inv_perm[perm] = np.arange(N, dtype=np.uint32)
    counts = np.bincount(h_idx[perm], minlength=GRID_N * GRID_N).astype(np.uint32)
    cell_offsets = np.zeros(GRID_N * GRID_N + 1, dtype=np.uint32)
    np.cumsum(counts, out=cell_offsets[1:])
    print(f"[2/4] Hilbert-sorted across {int((counts > 0).sum()):,}/{GRID_N*GRID_N:,} occupied cells", flush=True)

    # Fit PCA-512 bases + diagonal eigenvalues on up to 40,000 sampled vectors
    t1 = time.perf_counter()
    S_fg = np.concatenate(samp_fg, axis=0)
    S_ctx = np.concatenate(samp_ctx, axis=0)
    if len(S_fg) > 40_000:
        sub = rng.choice(len(S_fg), 40_000, replace=False)
        S_fg, S_ctx = S_fg[sub], S_ctx[sub]
    mu_fg, proj_fg, eig_fg = fit_pca_from_sample(S_fg, PCA_DIMS)
    mu_ctx, proj_ctx, eig_ctx = fit_pca_from_sample(S_ctx, PCA_DIMS)
    del S_fg, S_ctx, samp_fg, samp_ctx
    print(f"[3/4] Fitted PCA-{PCA_DIMS} bases (fg var={eig_fg.sum():.3f}, ctx var={eig_ctx.sum():.3f}) in {time.perf_counter()-t1:.1f}s", flush=True)

    # PASS 2: Pre-allocate exact .cfobj file and stream-scatter each chunk straight into Hilbert order!
    t2 = time.perf_counter()
    offsets, total_bytes = compute_layout(N)
    a.out_file.parent.mkdir(parents=True, exist_ok=True)
    tmp_out = a.out_file.with_suffix(".cfobj.tmp")
    with open(tmp_out, "wb") as fh:
        fh.truncate(total_bytes)

    mm = np.memmap(tmp_out, dtype=np.uint8, mode="r+", shape=(total_bytes,))
    # Write header + calibration + cell offsets
    to_wgs = Transformer.from_crs("EPSG:3067", "EPSG:4326", always_xy=True)
    lon0, lat0 = to_wgs.transform(xmin, ymin)
    lon1, lat1 = to_wgs.transform(xmax, ymax)
    hdr = struct.pack(
        "<8sIIIIIIIIff4f4f10Q",
        MAGIC, VERSION, N, N - n_coarse, n_coarse, FULL_DIMS, PCA_DIMS, GRID_N, 16,
        float(a.logit_scale), float(a.logit_bias),
        xmin, ymin, xmax, ymax,
        float(lon0), float(lat0), float(lon1), float(lat1),
        *offsets,
    )
    mm[: len(hdr)] = np.frombuffer(hdr, dtype=np.uint8)
    calib_bytes = b"".join(arr.astype("<f4").tobytes() for arr in (mu_fg, mu_ctx, proj_fg, proj_ctx, eig_fg, eig_ctx))
    mm[offsets[0] : offsets[0] + len(calib_bytes)] = np.frombuffer(calib_bytes, dtype=np.uint8)
    mm[offsets[1] : offsets[1] + cell_offsets.nbytes] = np.frombuffer(cell_offsets.astype("<u4").tobytes(), dtype=np.uint8)

    # Create typed views directly onto the output mmap (zero extra RAM!)
    out_fg_sq4 = np.ndarray((N, SQ4_DIMS // 2), dtype=np.uint8, buffer=mm, offset=offsets[2])
    out_ctx_sq4 = np.ndarray((N, SQ4_DIMS // 2), dtype=np.uint8, buffer=mm, offset=offsets[3])
    out_meta = np.ndarray((N,), dtype=META_DTYPE, buffer=mm, offset=offsets[4])
    out_pca = np.ndarray((N,), dtype=PCA_REC_DTYPE, buffer=mm, offset=offsets[5])
    out_fg_s_hot = np.ndarray((N,), dtype="<f4", buffer=mm, offset=offsets[6])
    out_ctx_s_hot = np.ndarray((N,), dtype="<f4", buffer=mm, offset=offsets[7])
    out_poly = np.ndarray((N, 16, 2), dtype=np.uint8, buffer=mm, offset=offsets[9])

    # Pre-fill static ObjMeta fields in Hilbert order
    bbox_s = bbox[perm]
    area_s = area[perm]
    iou_s = np.clip(iou[perm].astype(np.float32), 0.0, 1.0)
    scale_s = scale_id[perm]
    out_meta["x0"] = bbox_s[:, 0]
    out_meta["y0"] = bbox_s[:, 1]
    out_meta["x1"] = bbox_s[:, 2]
    out_meta["y1"] = bbox_s[:, 3]
    out_meta["area_m2"] = area_s
    out_meta["sam_iou_u8"] = np.clip(np.round(iou_s * 255.0), 0, 255).astype(np.uint8)
    out_meta["flags"] = scale_s & 1
    out_meta["rarity_x100"] = 0

    inv_eig_fg = 1.0 / (eig_fg + 0.015)
    proj_fg_T = np.ascontiguousarray(proj_fg.T)
    proj_ctx_T = np.ascontiguousarray(proj_ctx.T)

    mm_thm = None
    tmp_thm = None
    thm_offs = None
    if a.thumbs_out is not None:
        all_tl = np.concatenate(tlens, axis=0)
        tl_s = all_tl[perm].astype(np.uint64)
        thm_data_start = 64 + (N + 1) * 8
        thm_offs = np.empty(N + 1, dtype="<u8")
        thm_offs[0] = thm_data_start
        np.cumsum(tl_s, out=thm_offs[1:])
        thm_offs[1:] += thm_data_start
        thm_total = int(thm_offs[-1])
        a.thumbs_out.parent.mkdir(parents=True, exist_ok=True)
        tmp_thm = a.thumbs_out.with_suffix(".cfthm.tmp")
        with open(tmp_thm, "wb") as tfh:
            tfh.truncate(thm_total)
        mm_thm = np.memmap(tmp_thm, dtype=np.uint8, mode="r+", shape=(thm_total,))
        th_hdr = struct.pack("<8sIII44x", b"CFTHM001", 1, N, 96)
        mm_thm[:64] = np.frombuffer(th_hdr, dtype=np.uint8)
        mm_thm[64 : 64 + thm_offs.nbytes] = np.frombuffer(thm_offs.tobytes(), dtype=np.uint8)

    cursor = 0
    for vf, sf, vc, sc, _, ar, io_, sid, poly, td, tl in iter_source_chunks(a.src_dir):
        m = len(ar)
        dst = inv_perm[cursor : cursor + m]
        cursor += m

        Xf = vf.astype(np.float32) * sf.astype(np.float32)[:, None] - mu_fg
        Xc = vc.astype(np.float32) * sc.astype(np.float32)[:, None] - mu_ctx

        Zf = Xf @ proj_fg_T
        Zc = Xc @ proj_ctx_T
        scf = (np.abs(Zf).max(axis=1) / 127.0 + 1e-12).astype(np.float32)
        scc = (np.abs(Zc).max(axis=1) / 127.0 + 1e-12).astype(np.float32)
        fg_q8 = np.clip(np.round(Zf / scf[:, None]), -127, 127).astype(np.int8)
        ctx_q8 = np.clip(np.round(Zc / scc[:, None]), -127, 127).astype(np.int8)

        out_fg_sq4[dst] = pack_sq4_256(fg_q8)
        out_ctx_sq4[dst] = pack_sq4_256(ctx_q8)
        out_fg_s_hot[dst] = scf * 18.0
        out_ctx_s_hot[dst] = scc * 18.0
        out_pca["fg_q"][dst] = fg_q8
        out_pca["ctx_q"][dst] = ctx_q8
        out_pca["fg_s"][dst] = scf
        out_pca["ctx_s"][dst] = scc
        out_poly[dst] = poly

        if mm_thm is not None and td is not None and tl is not None:
            t_cur = 0
            for j_i in range(m):
                ln = int(tl[j_i])
                if ln > 0:
                    di = int(dst[j_i])
                    o0 = int(thm_offs[di])
                    mm_thm[o0 : o0 + ln] = td[t_cur : t_cur + ln]
                    t_cur += ln

        rare = ((Zf * Zf) * inv_eig_fg[None, :]).sum(axis=1)
        io_f = np.clip(io_.astype(np.float32), 0.0, 1.0)
        ok_r = (io_f >= 0.82) & (ar >= 12.0) & (ar <= 1500.0) & (sid == 0)
        out_meta["rarity_x100"][dst] = np.where(ok_r, np.clip(np.round(rare * 100.0), 1, 65535), 0).astype(np.uint16)

    mm.flush()
    del out_fg_sq4, out_ctx_sq4, out_fg_s_hot, out_ctx_s_hot, out_meta, out_pca, out_poly, mm
    tmp_out.rename(a.out_file)
    if mm_thm is not None and tmp_thm is not None:
        mm_thm.flush()
        del mm_thm
        tmp_thm.rename(a.thumbs_out)
        print(f"[4b/4] Packed {N:,} WebP thumbnails -> {a.thumbs_out} ({a.thumbs_out.stat().st_size/1e6:.1f} MB)", flush=True)

    mb = a.out_file.stat().st_size / 1e6
    hot_mb = (cell_offsets.nbytes + N * (128 + 128 + 24)) / 1e6
    print(f"[4/4] Packed {N:,} objects -> {a.out_file} ({mb:.1f} MB total, {hot_mb:.1f} MB hot RAM) in {time.perf_counter()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
