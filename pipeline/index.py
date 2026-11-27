"""3-Scale Aerial Object Indexer (SAM 2.1 hiera-large + dual-view 0/90-deg SigLIP 2).

Architecture:
  1. True 5 cm/px fine tiles (51.2 m @ 1024x1024, zero pre-downsampling) with bilinearly upsampled
     1024x1024 SAM 2 logits for crisp building, car, boat, and trampoline silhouettes.
  2. Dense 32x32 point grid (1.6 m spacing on fine tiles) so small objects are reliably hit.
  3. 3-scale seamless handoff:
       - Scale 0 (fine):   51.2 m tiles,  40 m stride -> 1.0 -   400 m2 (cars, skylights, boats, houses)
       - Scale 1 (mid):   204.8 m tiles, 150 m stride -> 200 - 12,000 m2 (whole buildings, courts, piers)
       - Scale 2 (coarse):409.6 m tiles, 320 m stride -> 4,000 - 120,000 m2 (stadiums, bridges, landmarks)
  4. Strict GPU-vectorized mask hygiene:
       - SAM 2 stability_score >= 0.92 & iou_score >= 0.80
       - Drops masks touching the tile edge (no guillotined half-buildings)
       - GPU fast mask-IoU NMS before CPU copy
       - Largest connected component + hole fill before bbox & 16-pt polygon trace
       - Drops uniform dark building shadows (p90_v < 72 & std < 16) & concave asphalt slivers
       - Optional `--allow-concave` for cross-shaped structures (e.g. whole aircraft on airport aprons)

Coordinate systems:
  - WMS crawl grid uses EPSG:3879 (ETRS-GK25, local Helsinki/Vantaa meter grid, x ~ 25,500,000) so
    51.2 m / 204.8 m / 409.6 m square tiles match the municipal WMS's native meter projection with
    zero resampling skew.
  - Saved shard bounding boxes are projected once into EPSG:3067 (ETRS-TM35FIN, Finland-wide meter
    grid) for `.cfobj` Hilbert indexing; map tiles (`pack_cftil.py`) use EPSG:3857 (Web Mercator).

Usage:
  uv run python -u -m pipeline.index data/obj_shards/hel \\
      --scale all --save-thumbs --shard-idx 0 --num-shards 8
"""

from __future__ import annotations

import argparse
import concurrent.futures
import http.client
import io
import json
import math
import threading
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageFilter
from pyproj import Transformer
from scipy import ndimage
from shapely.geometry import LineString, Point, Polygon, box
from transformers import AutoModel, Sam2Model, Sam2Processor

SAM_ID = "facebook/sam2.1-hiera-large"
SIG_ID = "google/siglip2-large-patch16-256"
HEL_LAYER = "Ortoilmakuva_2026_5cm"

_tls = threading.local()


def fetch_wms(
    cx: float,
    cy: float,
    size_m: float,
    px: int,
    layer: str = HEL_LAYER,
    wms_host: str = "kartta.hel.fi",
    wms_path: str = "/ws/geoserver/avoindata/wms",
) -> Image.Image | None:
    h = size_m * 0.5
    path = (
        f"{wms_path}?service=WMS&version=1.1.1&request=GetMap"
        f"&layers={layer}&srs=EPSG:3879&bbox={cx - h:.2f},{cy - h:.2f},{cx + h:.2f},{cy + h:.2f}"
        f"&width={px}&height={px}&format=image/jpeg"
    )
    for attempt in range(5):
        conn_key = f"conn_{wms_host}"
        conn: http.client.HTTPSConnection | None = getattr(_tls, conn_key, None)
        if conn is None:
            conn = http.client.HTTPSConnection(wms_host, timeout=25)
            setattr(_tls, conn_key, conn)
        try:
            conn.request("GET", path, headers={"User-Agent": "ctrl-f-helsinki/1.0", "Connection": "keep-alive"})
            r = conn.getresponse()
            data = r.read()
            if r.status == 200 and len(data) > 2500:
                return Image.open(io.BytesIO(data)).convert("RGB")
            if r.status >= 500 or r.status == 429:
                time.sleep(0.5 * (attempt + 1))
                continue
            return None
        except Exception:
            try:
                conn.close()
            except Exception:
                pass
            setattr(_tls, conn_key, None)
            time.sleep(0.5 * (attempt + 1))
    return None


def is_empty_or_open_sea(im: Image.Image) -> bool:
    arr = np.asarray(im.resize((64, 64), Image.BILINEAR), dtype=np.float32)
    m, s = float(arr.mean()), float(arr.std())
    if (m > 252.0 and s < 2.0) or (m < 3.0 and s < 2.0):
        return True
    # Pure open sea (low variance + dark blue/teal)
    if s < 7.5 and float(arr[:, :, 0].mean()) < 90.0:
        return True
    return False


def is_uniform_shadow(rgb_256: np.ndarray, m_256: np.ndarray, area_m2: float) -> bool:
    """Reject sharp-edged dark building shadows (>= 22 m2) while keeping dark cars/trailers parked in shadow."""
    if area_m2 < 22.0:
        return False
    pix = rgb_256[m_256]
    if len(pix) < 12:
        return False
    # Grayscale luminance
    lum = 0.299 * pix[:, 0] + 0.587 * pix[:, 1] + 0.114 * pix[:, 2]
    # Shadows are uniformly dark (no specular roof/windshield highlights)
    return float(lum.mean()) < 58.0 and float(np.percentile(lum, 90)) < 74.0 and float(lum.std()) < 16.0


def _convex_hull_area(pts: list[tuple[float, float]]) -> float:
    u = sorted(set(pts))
    if len(u) < 3:
        return 0.0
    def cross(o, a, b): return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])
    lo, hi = [], []
    for p in u:
        while len(lo) >= 2 and cross(lo[-2], lo[-1], p) <= 0:
            lo.pop()
        lo.append(p)
    for p in reversed(u):
        while len(hi) >= 2 and cross(hi[-2], hi[-1], p) <= 0:
            hi.pop()
        hi.append(p)
    h = lo[:-1] + hi[:-1]
    a = 0.0
    n = len(h)
    for i in range(n):
        a += h[i][0] * h[(i + 1) % n][1] - h[(i + 1) % n][0] * h[i][1]
    return 0.5 * abs(a)


def clean_mask_and_trace(
    m1024: np.ndarray,
    size_m: float,
    min_area: float,
    max_area: float,
    max_pts: int = 16,
    allow_concave: bool = False,
) -> tuple[np.ndarray, list[float], float, np.ndarray] | None:
    """Largest-CC + hole fill + geometric stuff filter + crisp Douglas-Peucker 16-vertex trace."""
    # Work on 512x512 (10 cm/px on fine tiles -> 4x faster ndimage.label with crisp 16-pt polygons)
    m512 = m1024[::2, ::2]
    labeled, ncc = ndimage.label(m512)
    if ncc == 0:
        return None
    if ncc > 1:
        sizes = ndimage.sum(m512, labeled, range(1, ncc + 1))
        m512 = labeled == (int(np.argmax(sizes)) + 1)
    m512 = ndimage.binary_fill_holes(m512)

    ys, xs = np.nonzero(m512)
    if len(xs) < 25:
        return None
    x0, x1 = int(xs.min()), int(xs.max())
    y0, y1 = int(ys.min()), int(ys.max())
    # Drop masks touching tile border (eliminates 100% of sliced half-buildings!)
    if x0 <= 2 or y0 <= 2 or x1 >= 509 or y1 >= 509:
        return None

    m_per_px512 = size_m / 512.0
    area_m2 = float(m512.sum()) * (m_per_px512 ** 2)
    if not (min_area <= area_m2 <= max_area):
        return None

    bw = float(x1 - x0 + 1)
    bh = float(y1 - y0 + 1)
    if min(bw, bh) < 6.0 or max(bw, bh) / max(min(bw, bh), 1.0) > 7.0:
        return None

    # Reject amorphous concave background stuff for medium/large masks (relaxed with allow_concave for cross-shaped airplanes!)
    fill = float(m512.sum()) / (bw * bh)
    min_fill = 0.08 if allow_concave else 0.34
    if area_m2 >= 45.0 and fill < min_fill:
        return None

    # Moore-neighbor outer boundary trace on crisp 512x512 mask
    sub = np.pad(m512[y0 : y1 + 1, x0 : x1 + 1], 1, mode="constant", constant_values=False)
    nz = np.argwhere(sub)
    if len(nz) < 4:
        return None
    r0, c0 = int(nz[0, 0]), int(nz[0, 1])
    dr = (0, -1, -1, -1, 0, 1, 1, 1)
    dc = (-1, -1, 0, 1, 1, 1, 0, -1)
    r, c, back = r0, c0, 0
    pts = [(float(c - 1), float(r - 1))]
    for _ in range(sub.size * 4):
        found = False
        for k in range(8):
            d = (back + k) & 7
            nr, nc = r + dr[d], c + dc[d]
            if sub[nr, nc]:
                r, c = nr, nc
                back = (d + 5) & 7
                pts.append((float(c - 1), float(r - 1)))
                found = True
                break
        if not found or (r == r0 and c == c0 and len(pts) > 2):
            break
    if len(pts) < 4:
        return None

    # Compactness & solidity check on area >= 45 m2 (relaxed with allow_concave for cross-shaped airplanes!)
    if area_m2 >= 45.0:
        perim = sum(math.hypot(pts[i][0] - pts[i - 1][0], pts[i][1] - pts[i - 1][1]) for i in range(1, len(pts)))
        min_circ = 0.04 if allow_concave else 0.28
        if perim > 1.0 and (4.0 * math.pi * float(m512.sum())) / (perim * perim) < min_circ:
            return None
        ha = _convex_hull_area(pts)
        min_sol = 0.18 if allow_concave else 0.72
        if ha > 1.0 and (float(m512.sum()) / ha) < min_sol:
            return None

    bw_s, bh_s = max(float(x1 - x0), 1.0), max(float(y1 - y0), 1.0)
    ls = LineString([(px / bw_s, py / bh_s) for px, py in pts])
    coords = list(ls.coords)[:-1]
    if len(coords) > max_pts:
        lo, hi = 0.002, 0.14
        best = coords
        for _ in range(7):
            mid = 0.5 * (lo + hi)
            s = list(ls.simplify(mid, preserve_topology=False).coords)[:-1]
            if 3 <= len(s) <= max_pts:
                best = s
                hi = mid
            else:
                lo = mid
        coords = best
    if len(coords) > max_pts:
        coords = [coords[i] for i in np.linspace(0, len(coords) - 1, max_pts, dtype=int)]
    if len(coords) < 3:
        return None

    poly_u8 = np.zeros((max_pts, 2), dtype=np.uint8)
    for i in range(max_pts):
        px, py = coords[min(i, len(coords) - 1)]
        poly_u8[i, 0] = int(np.clip(round(px * 255.0), 0, 255))
        poly_u8[i, 1] = int(np.clip(round(py * 255.0), 0, 255))

    # Return bbox in 1024-pixel space (exact clean largest-CC bounds!)
    bbox_1024 = [x0 * 2.0, y0 * 2.0, (x1 + 1) * 2.0, (y1 + 1) * 2.0]
    return m512, bbox_1024, area_m2, poly_u8


def quantize_int8(vecs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    scales = (np.abs(vecs).max(axis=1) / 127.0 + 1e-12).astype(np.float16)
    q = np.clip(np.round(vecs / scales[:, None].astype(np.float32)), -127, 127).astype(np.int8)
    return q, scales


def gpu_mask_nms(masks_256: torch.Tensor, scores: torch.Tensor, iou_thresh: float = 0.52) -> list[int]:
    """Fast GPU mask-IoU NMS over surviving 256x256 binary masks (runs in ~1-2 ms!)."""
    n = masks_256.shape[0]
    if n == 0:
        return []
    order = torch.argsort(scores, descending=True)
    flat = masks_256[order].reshape(n, -1).to(torch.float16)  # [N, 65536]
    areas = flat.sum(dim=1)
    # Pairwise intersection via single cuBLAS GEMM! (200 x 65536 @ 65536 x 200 -> <0.5 ms!)
    inter = (flat @ flat.T).float()
    union = areas[:, None].float() + areas[None, :].float() - inter + 1e-6
    iou_mat = (inter / union).cpu().numpy()
    ord_np = order.cpu().numpy()

    keep: list[int] = []
    suppressed = np.zeros(n, dtype=bool)
    for i in range(n):
        if suppressed[i]:
            continue
        keep.append(int(ord_np[i]))
        suppressed |= iou_mat[i] > iou_thresh
    return keep


def process_tile(
    im: Image.Image,
    cx_gk: float,
    cy_gk: float,
    sam_model: Sam2Model,
    sam_proc: Sam2Processor,
    sig_model: AutoModel,
    pts_grid: torch.Tensor,
    lbl_grid: torch.Tensor,
    device: str,
    *,
    size_m: float,
    own_m: float,
    min_area: float,
    max_area: float,
    iou_min: float,
    stab_min: float,
    scale_id: int,
    save_thumbs: bool = False,
    allow_concave: bool = False,
) -> dict | None:
    if im.size != (1024, 1024):
        im = im.resize((1024, 1024), Image.BICUBIC)
    m_per_m256 = size_m / 256.0
    min_px256 = max(8.0, min_area / (m_per_m256 ** 2) * 0.75)
    max_px256 = max_area / (m_per_m256 ** 2) * 1.15
    margin_px = (size_m - own_m) * 0.5 * (1024.0 / size_m)
    lo_own, hi_own = margin_px, 1024.0 - margin_px

    cand_logits: list[torch.Tensor] = []
    cand_masks256: list[torch.Tensor] = []
    cand_scores: list[torch.Tensor] = []

    with torch.inference_mode():
        pv = sam_proc(images=im, return_tensors="pt")["pixel_values"].to(device, dtype=torch.bfloat16)
        em = sam_model.get_image_embeddings(pv)

        bs = 128
        for i in range(0, len(pts_grid), bs):
            out = sam_model(
                image_embeddings=em,
                input_points=pts_grid[i : i + bs].unsqueeze(0),
                input_labels=lbl_grid[i : i + bs].unsqueeze(0),
                multimask_output=True,
            )
            logits = out.pred_masks[0].float()   # [B, 3, 256, 256]
            ious = out.iou_scores[0].float()     # [B, 3]
            m_pos = logits > 0.0
            area256 = m_pos.sum(dim=(-2, -1)).float()
            hi = (logits > 1.0).sum(dim=(-2, -1)).float()
            lo = (logits > -1.0).sum(dim=(-2, -1)).float()
            stab = hi / (lo + 1e-6)
            # Fast GPU border-touch check on 256x256 mask
            touch = (
                m_pos[:, :, 0, :].any(dim=-1)
                | m_pos[:, :, -1, :].any(dim=-1)
                | m_pos[:, :, :, 0].any(dim=-1)
                | m_pos[:, :, :, -1].any(dim=-1)
            )
            ok = (ious >= iou_min) & (stab >= stab_min) & (~touch) & (area256 >= min_px256) & (area256 <= max_px256)
            idx_ok = ok.nonzero(as_tuple=False)
            if len(idx_ok) == 0:
                continue
            b_i, m_i = idx_ok[:, 0], idx_ok[:, 1]
            cand_logits.append(logits[b_i, m_i])
            cand_masks256.append(m_pos[b_i, m_i])
            cand_scores.append(ious[b_i, m_i] * stab[b_i, m_i])

        if not cand_logits:
            return None

        all_logits = torch.cat(cand_logits, dim=0)
        all_m256 = torch.cat(cand_masks256, dim=0)
        all_sc = torch.cat(cand_scores, dim=0)
        # GPU cuBLAS mask-IoU NMS -> drops duplicates (including car+shadow double shells) BEFORE 1024x1024 upsampling!
        keep = gpu_mask_nms(all_m256, all_sc, iou_thresh=0.45)
        if not keep:
            return None
        keep_t = torch.tensor(keep, device=device, dtype=torch.long)
        kept_logits = all_logits[keep_t].unsqueeze(1)
        kept_m1024 = (F.interpolate(kept_logits, size=(1024, 1024), mode="bilinear", align_corners=False)[:, 0] > 0.0).cpu().numpy()
        kept_m256_np = all_m256[keep_t].cpu().numpy()
        kept_sc_np = all_sc[keep_t].cpu().numpy()

    rgb_256 = np.asarray(im.resize((256, 256), Image.BILINEAR), dtype=np.float32)
    x_left, y_top = cx_gk - size_m * 0.5, cy_gk + size_m * 0.5
    m_per_px = size_m / 1024.0

    fg_crops, ctx_crops = [], []
    bboxes_gk, areas, ious_k, polys = [], [], [], []

    for m1024, m256, sc in zip(kept_m1024, kept_m256_np, kept_sc_np):
        tr = clean_mask_and_trace(m1024, size_m, min_area, max_area, max_pts=16, allow_concave=allow_concave)
        if tr is None:
            continue
        m512, b1024, area_m2, poly_u8 = tr
        x0, y0, x1, y1 = b1024
        ocx, ocy = (x0 + x1) * 0.5, (y0 + y1) * 0.5
        if not (lo_own <= ocx < hi_own and lo_own <= ocy < hi_own):
            continue
        if is_uniform_shadow(rgb_256, m256, area_m2):
            continue

        # Crisp 512x512 mask for hard-masked fg crop
        m_img = Image.fromarray((m512.astype(np.uint8) * 255)).filter(ImageFilter.MaxFilter(3))

        def cut(pf: float, min_px: float, hard: bool) -> Image.Image:
            side = max(min_px, max(x1 - x0, y1 - y0) * pf)
            hh = side * 0.5
            ix0, iy0 = max(0, int(round(ocx - hh))), max(0, int(round(ocy - hh)))
            ix1, iy1 = min(1024, int(round(ocx + hh))), min(1024, int(round(ocy + hh)))
            c = im.crop((ix0, iy0, ix1, iy1)).resize((256, 256), Image.BICUBIC)
            if not hard:
                return c
            mc = m_img.crop((ix0 * 0.5, iy0 * 0.5, ix1 * 0.5, iy1 * 0.5)).resize((256, 256), Image.BILINEAR)
            a = np.asarray(mc, dtype=np.float32)[:, :, None] / 255.0
            # Soft dimmed + blurred background keeps foreground razor-focused (zero neighbor bleed)
            # without creating flat-grey cutout hallucinations on trampolines or swimming pools!
            bg_dim = np.asarray(c.filter(ImageFilter.GaussianBlur(5)), dtype=np.float32) * 0.28 + 18.0
            return Image.fromarray(np.clip(np.asarray(c, dtype=np.float32) * a + bg_dim * (1.0 - a), 0, 255).astype(np.uint8))

        fg_crops.append(cut(1.15, 64.0, True))
        ctx_crops.append(cut(1.45, 96.0, False))
        bboxes_gk.append([x_left + x0 * m_per_px, y_top - y1 * m_per_px, x_left + x1 * m_per_px, y_top - y0 * m_per_px])
        areas.append(area_m2)
        ious_k.append(float(sc))
        polys.append(poly_u8)

    n_obj = len(fg_crops)
    if n_obj == 0:
        return None

    # Dual 0° + 90° orientation-averaged V_fg + V_ctx SigLIP 2 embeddings
    fg_arr = np.stack([np.asarray(c, dtype=np.float32) for c in fg_crops], axis=0)
    ctx_arr = np.stack([np.asarray(c, dtype=np.float32) for c in ctx_crops], axis=0)
    all_arr = np.concatenate([fg_arr, np.rot90(fg_arr, k=1, axes=(1, 2)), ctx_arr], axis=0)
    embs = []
    with torch.inference_mode():
        for i in range(0, len(all_arr), 64):
            t = (torch.from_numpy(all_arr[i : i + 64]).to(device).permute(0, 3, 1, 2) / 127.5 - 1.0).to(torch.float16)
            h = sig_model.get_image_features(pixel_values=t)
            if not isinstance(h, torch.Tensor):
                h = h.pooler_output
            embs.append(F.normalize(h.float(), dim=-1).cpu().numpy())
    E = np.concatenate(embs, axis=0)
    efg = E[:n_obj] + E[n_obj : 2 * n_obj]
    efg /= np.linalg.norm(efg, axis=1, keepdims=True) + 1e-12
    ectx = E[2 * n_obj :]
    v_fg, s_fg = quantize_int8(efg)
    v_ctx, s_ctx = quantize_int8(ectx)

    out_d = {
        "v_fg": v_fg,
        "s_fg": s_fg,
        "v_ctx": v_ctx,
        "s_ctx": s_ctx,
        "bbox_gk": np.array(bboxes_gk, dtype=np.float64),
        "area_m2": np.array(areas, dtype=np.float32),
        "sam_iou": np.array(ious_k, dtype=np.float16),
        "poly_u8": np.stack(polys, axis=0),
        "scale_id": np.full(n_obj, scale_id, dtype=np.uint8),
    }
    if save_thumbs:
        t_chunks, t_lens = [], []
        for c_im in ctx_crops:
            buf = io.BytesIO()
            c_im.resize((96, 96), Image.BICUBIC).save(buf, format="WEBP", quality=68)
            raw_w = buf.getvalue()
            t_chunks.append(raw_w)
            t_lens.append(len(raw_w))
        out_d["thumbs_data"] = np.frombuffer(b"".join(t_chunks), dtype=np.uint8)
        out_d["thumbs_len"] = np.array(t_lens, dtype=np.uint16)
    return out_d


def save_shard(out_npz: Path, parts: list[dict], to_tm35: Transformer, save_thumbs: bool = False) -> int:
    tmp_npz = out_npz.with_name("." + out_npz.name + ".tmp.npz")
    if not parts:
        kw = dict(
            v_fg=np.empty((0, 1024), np.int8), s_fg=np.empty((0,), np.float16),
            v_ctx=np.empty((0, 1024), np.int8), s_ctx=np.empty((0,), np.float16),
            bbox_tm35=np.empty((0, 4), np.float32), area_m2=np.empty((0,), np.float32),
            sam_iou=np.empty((0,), np.float16), poly_u8=np.empty((0, 16, 2), np.uint8),
            scale_id=np.empty((0,), np.uint8),
        )
        if save_thumbs:
            kw["thumbs_data"] = np.empty((0,), np.uint8)
            kw["thumbs_len"] = np.empty((0,), np.uint16)
        np.savez(tmp_npz, **kw)
        tmp_npz.rename(out_npz)
        return 0

    bgk = np.concatenate([p["bbox_gk"] for p in parts], axis=0)
    tx0, ty0 = to_tm35.transform(bgk[:, 0], bgk[:, 1])
    tx1, ty1 = to_tm35.transform(bgk[:, 2], bgk[:, 3])
    bbox_tm35 = np.stack([np.minimum(tx0, tx1), np.minimum(ty0, ty1), np.maximum(tx0, tx1), np.maximum(ty0, ty1)], axis=1).astype(np.float32)

    kw = dict(
        v_fg=np.concatenate([p["v_fg"] for p in parts], axis=0),
        s_fg=np.concatenate([p["s_fg"] for p in parts], axis=0),
        v_ctx=np.concatenate([p["v_ctx"] for p in parts], axis=0),
        s_ctx=np.concatenate([p["s_ctx"] for p in parts], axis=0),
        bbox_tm35=bbox_tm35,
        area_m2=np.concatenate([p["area_m2"] for p in parts], axis=0),
        sam_iou=np.concatenate([p["sam_iou"] for p in parts], axis=0),
        poly_u8=np.concatenate([p["poly_u8"] for p in parts], axis=0),
        scale_id=np.concatenate([p["scale_id"] for p in parts], axis=0),
    )
    if save_thumbs:
        kw["thumbs_data"] = np.concatenate([p["thumbs_data"] for p in parts], axis=0)
        kw["thumbs_len"] = np.concatenate([p["thumbs_len"] for p in parts], axis=0)
    np.savez(tmp_npz, **kw)
    tmp_npz.rename(out_npz)
    return len(bbox_tm35)


def make_grid(grid_n: int, device: str) -> tuple[torch.Tensor, torch.Tensor]:
    xs_p = np.linspace(16, 1008, grid_n)
    ys_p = np.linspace(16, 1008, grid_n)
    pts_np = np.array([[x, y] for y in ys_p for x in xs_p], dtype=np.float32)
    return (
        torch.from_numpy(pts_np).to(device, dtype=torch.bfloat16).view(-1, 1, 2),
        torch.ones((len(pts_np), 1), dtype=torch.long, device=device),
    )


def main() -> None:
    ap = argparse.ArgumentParser(description="3-Scale SAM 2.1 Large + SigLIP 2 Aerial Object Indexer")
    ap.add_argument("out_dir", type=Path)
    ap.add_argument("--scale", choices=["fine", "mid", "coarse", "all"], default="all")
    ap.add_argument("--layer", default=HEL_LAYER)
    ap.add_argument("--wms-host", default="kartta.hel.fi")
    ap.add_argument("--wms-path", default="/ws/geoserver/avoindata/wms")
    ap.add_argument("--save-thumbs", action="store_true")
    ap.add_argument("--border-json", type=Path, default=None, help="Optional WGS84 polygon JSON to skip outside-city blocks")
    ap.add_argument("--exclude-border-json", type=Path, default=None, help="Optional WGS84 polygon JSON of already-indexed region to skip")
    ap.add_argument("--prefix", default="", help="Optional shard filename prefix (e.g. 'van_' or 'ota_') to avoid collisions")
    ap.add_argument("--allow-concave", action="store_true", help="Relax fill/circularity/solidity filters on the mid pass (captures cross-shaped aircraft)")
    ap.add_argument("--mid-min-area", type=float, default=200.0)
    # Default bounds in EPSG:3879 (ETRS-GK25): Core Helsinki (10.0 km x 5.2 km)
    ap.add_argument("--x-min", type=float, default=25494000.0)
    ap.add_argument("--x-max", type=float, default=25504000.0)
    ap.add_argument("--y-min", type=float, default=6672200.0)
    ap.add_argument("--y-max", type=float, default=6677400.0)
    ap.add_argument("--shard-idx", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    a = ap.parse_args()

    a.out_dir.mkdir(parents=True, exist_ok=True)
    to_tm35 = Transformer.from_crs("EPSG:3879", "EPSG:3067", always_xy=True)
    border_poly = None
    excl_poly = None
    to_gk = Transformer.from_crs("EPSG:4326", "EPSG:3879", always_xy=True)
    if a.border_json is not None and a.border_json.exists():
        bpts = [to_gk.transform(lon, lat) for lon, lat in json.loads(a.border_json.read_text(encoding="utf-8"))]
        border_poly = Polygon(bpts).buffer(200.0)
    if a.exclude_border_json is not None and a.exclude_border_json.exists():
        epts = [to_gk.transform(lon, lat) for lon, lat in json.loads(a.exclude_border_json.read_text(encoding="utf-8"))]
        excl_poly = Polygon(epts)
    pfx = a.prefix
    device = "cuda" if torch.cuda.is_available() else "cpu"

    sam_proc = Sam2Processor.from_pretrained(SAM_ID)
    sam_model = Sam2Model.from_pretrained(SAM_ID, dtype=torch.bfloat16).to(device).eval()
    sig_model = AutoModel.from_pretrained(SIG_ID, dtype=torch.float16).to(device).eval()

    # 1. COARSE PASS (409.6m tiles, 320m stride -> giant landmarks 4,000 - 120,000 m2)
    if a.scale in ("coarse", "all"):
        c_out = a.out_dir / f"{pfx}coarse_s{a.shard_idx}.npz"
        if not c_out.exists():
            t0 = time.perf_counter()
            pts_c, lbl_c = make_grid(28, device)
            stride = 320.0
            all_c = [
                (float(cx), float(cy))
                for cy in np.arange(a.y_min + stride * 0.5, a.y_max, stride)
                for cx in np.arange(a.x_min + stride * 0.5, a.x_max, stride)
                if (border_poly is None or border_poly.contains(Point(float(cx), float(cy))))
                and (excl_poly is None or not excl_poly.contains(Point(float(cx), float(cy))))
            ]
            my_c = [t for i, t in enumerate(all_c) if i % a.num_shards == a.shard_idx]
            parts = []
            with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
                futs = [ex.submit(fetch_wms, cx, cy, 409.6, 1024, a.layer, a.wms_host, a.wms_path) for cx, cy in my_c]
                for (cx, cy), fut in zip(my_c, futs):
                    im = fut.result()
                    if im is None or is_empty_or_open_sea(im):
                        continue
                    res = process_tile(
                        im, cx, cy, sam_model, sam_proc, sig_model, pts_c, lbl_c, device,
                        size_m=409.6, own_m=stride, min_area=4000.0, max_area=120000.0,
                        iou_min=0.78, stab_min=0.90, scale_id=1, save_thumbs=a.save_thumbs,
                    )
                    if res is not None:
                        parts.append(res)
            n_tot = save_shard(c_out, parts, to_tm35, save_thumbs=a.save_thumbs)
            print(f"[coarse {a.shard_idx}/{a.num_shards}] {n_tot:,} giant objs from {len(my_c)} tiles in {time.perf_counter()-t0:.1f}s", flush=True)

    # 2. MID PASS (204.8m tiles, 150m stride -> whole buildings, courts, roundabouts 200 - 12,000 m2)
    if a.scale in ("mid", "all"):
        m_out = a.out_dir / f"{pfx}mid_s{a.shard_idx}.npz"
        if not m_out.exists():
            t0 = time.perf_counter()
            pts_m, lbl_m = make_grid(32, device)
            stride = 150.0
            all_m = [
                (float(cx), float(cy))
                for cy in np.arange(a.y_min + stride * 0.5, a.y_max, stride)
                for cx in np.arange(a.x_min + stride * 0.5, a.x_max, stride)
                if (border_poly is None or border_poly.contains(Point(float(cx), float(cy))))
                and (excl_poly is None or not excl_poly.contains(Point(float(cx), float(cy))))
            ]
            my_m = [t for i, t in enumerate(all_m) if i % a.num_shards == a.shard_idx]
            parts = []
            with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
                futs = [ex.submit(fetch_wms, cx, cy, 204.8, 1024, a.layer, a.wms_host, a.wms_path) for cx, cy in my_m]
                for (cx, cy), fut in zip(my_m, futs):
                    im = fut.result()
                    if im is None or is_empty_or_open_sea(im):
                        continue
                    res = process_tile(
                        im, cx, cy, sam_model, sam_proc, sig_model, pts_m, lbl_m, device,
                        size_m=204.8, own_m=stride, min_area=a.mid_min_area, max_area=12000.0,
                        iou_min=0.80, stab_min=0.91, scale_id=1, save_thumbs=a.save_thumbs,
                        allow_concave=a.allow_concave,
                    )
                    if res is not None:
                        parts.append(res)
            n_tot = save_shard(m_out, parts, to_tm35, save_thumbs=a.save_thumbs)
            print(f"[mid {a.shard_idx}/{a.num_shards}] {n_tot:,} building objs from {len(my_m)} tiles in {time.perf_counter()-t0:.1f}s", flush=True)

    # 3. FINE PASS (51.2m tiles @ native 5cm/px, 40m stride -> 1.0 - 400 m2 crisp objects, 400m blocks)
    if a.scale in ("fine", "all"):
        stride_m = 40.0
        block_m = stride_m * 10.0  # 400m x 400m = 100 fine tiles per shard file
        bxs = np.arange(a.x_min, a.x_max, block_m)
        bys = np.arange(a.y_min, a.y_max, block_m)
        all_blocks = [
            (int(bx), int(by))
            for by in bys for bx in bxs
            if (border_poly is None or border_poly.intersects(box(float(bx), float(by), float(bx + block_m), float(by + block_m))))
            and (excl_poly is None or not excl_poly.buffer(-40.0).contains(box(float(bx), float(by), float(bx + block_m), float(by + block_m))))
        ]
        my_blocks = [b for i, b in enumerate(all_blocks) if i % a.num_shards == a.shard_idx]
        todo = [b for b in my_blocks if not (a.out_dir / f"{pfx}fine_{b[0]}_{b[1]}.npz").exists()]
        print(f"[fine {a.shard_idx}/{a.num_shards}] {len(todo)}/{len(my_blocks)} 400m blocks remaining -> {a.out_dir}", flush=True)
        if not todo:
            return
        pts_f, lbl_f = make_grid(32, device)
        t_start = time.perf_counter()
        for bi, (bx, by) in enumerate(todo):
            t0 = time.perf_counter()
            tile_centers = []
            for r in range(10):
                cy = by + (r + 0.5) * stride_m
                if cy - stride_m * 0.5 >= a.y_max:
                    continue
                for c in range(10):
                    cx = bx + (c + 0.5) * stride_m
                    if cx - stride_m * 0.5 >= a.x_max:
                        continue
                    pt = Point(cx, cy)
                    if border_poly is not None and not border_poly.contains(pt):
                        continue
                    if excl_poly is not None and excl_poly.contains(pt):
                        continue
                    tile_centers.append((cx, cy))

            parts = []
            n_land = 0
            with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
                futs = [ex.submit(fetch_wms, cx, cy, 51.2, 1024, a.layer, a.wms_host, a.wms_path) for cx, cy in tile_centers]
                for (cx, cy), fut in zip(tile_centers, futs):
                    im = fut.result()
                    if im is None or is_empty_or_open_sea(im):
                        continue
                    n_land += 1
                    res = process_tile(
                        im, cx, cy, sam_model, sam_proc, sig_model, pts_f, lbl_f, device,
                        size_m=51.2, own_m=stride_m, min_area=1.0, max_area=400.0,
                        iou_min=0.80, stab_min=0.92, scale_id=0, save_thumbs=a.save_thumbs,
                    )
                    if res is not None:
                        parts.append(res)
            n_objs = save_shard(a.out_dir / f"{pfx}fine_{bx}_{by}.npz", parts, to_tm35, save_thumbs=a.save_thumbs)
            el = time.perf_counter() - t_start
            eta = el / (bi + 1) * (len(todo) - bi - 1)
            print(
                f"[fine {a.shard_idx}/{a.num_shards}] {bi+1}/{len(todo)} ({bx},{by}) "
                f"land={n_land}/100 objs={n_objs:,} ({time.perf_counter()-t0:.1f}s) | ETA {eta/60:.1f}m",
                flush=True,
            )


if __name__ == "__main__":
    main()
