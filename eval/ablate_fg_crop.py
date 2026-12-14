#!/usr/bin/env python3
"""
Local SigLIP 2 Large (`google/siglip2-large-patch16-256`) foreground-crop ablation
on the 48 audited Area-Frame cells using native 5.0 cm/px WMS orthophotos.

Directly tests whether `V_fg` dark-dimming (`bg * 0.28 + 18`), hard masking, or crop scale
causes black/dark cars to collapse to median P("car") = 0.120 while white cars stay at 0.454.
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFilter
from transformers import AutoModel, AutoProcessor

REPO = Path("/Users/lasse/Documents/programming/ctrl-f-finland")
MANIFEST = REPO / "data/eval/area_frame_manifest.json"
GT = REPO / "data/eval/area_frame_gt.json"
WMS_CACHE = REPO / "data/eval/wms5cm_cache"
MODEL_ID = "google/siglip2-large-patch16-256"
PROMPTS = [
    ("car", "overhead aerial photograph of car"),
    ("red", "overhead aerial photograph of bright red car"),
    ("white", "overhead aerial photograph of white car"),
    ("black", "overhead aerial photograph of black car"),
    ("blue", "overhead aerial photograph of blue car"),
]

# Known cftil-vs-WMS date-mismatch cells (excluded so labels match native 5 cm WMS pixels cleanly)
DATE_MISMATCH_CELLS = {"9701_167109", "9882_167088"}


def pip(x: float, y: float, poly: list[list[float]]) -> bool:
    n = len(poly)
    inside = False
    j = n - 1
    for i in range(n):
        xi, yi = poly[i]
        xj, yj = poly[j]
        if ((yi > y) != (yj > y)) and (x < (xj - xi) * (y - yi) / (yj - yi + 1e-18) + xi):
            inside = not inside
        j = i
    return inside


def avg_precision(scores: np.ndarray, labels: np.ndarray) -> float:
    ord_i = np.argsort(-scores)
    yl = labels[ord_i]
    tp = np.cumsum(yl)
    prec = tp / np.arange(1, len(yl) + 1)
    return float((prec * yl).sum() / max(1, yl.sum()))


def prec_at_recall(scores: np.ndarray, labels: np.ndarray, target_r: float) -> float:
    ord_i = np.argsort(-scores)
    yl = labels[ord_i]
    tp = np.cumsum(yl)
    rec = tp / max(1, yl.sum())
    idx = int(np.searchsorted(rec, target_r))
    if idx >= len(yl):
        idx = len(yl) - 1
    return float(tp[idx] / (idx + 1))


def make_crops(im: Image.Image, vx0: float, vy1: float, obj: dict) -> dict[str, Image.Image]:
    """Generate all 6 crop variants for one SAM2 object on native 5.0 cm/px (20 px/m) WMS image."""
    b = obj["bbox"]
    x0 = (b[0] - vx0) * 20.0
    x1 = (b[2] - vx0) * 20.0
    y0 = (vy1 - b[3]) * 20.0
    y1 = (vy1 - b[1]) * 20.0
    ocx, ocy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
    W, H = im.size

    # Rasterize top-down polygon mask at native 5 cm resolution inside tight crop
    poly_px = [((px - vx0) * 20.0, (vy1 - py) * 20.0) for px, py in obj["poly"]]

    def cut_box(pf: float, min_px: float) -> tuple[Image.Image, np.ndarray]:
        side = max(min_px, max(x1 - x0, y1 - y0) * pf)
        hh = side * 0.5
        ix0 = max(0, int(round(ocx - hh)))
        iy0 = max(0, int(round(ocy - hh)))
        ix1 = min(W, int(round(ocx + hh)))
        iy1 = min(H, int(round(ocy + hh)))
        if ix1 <= ix0 + 1:
            ix1 = min(W, ix0 + 2)
        if iy1 <= iy0 + 1:
            iy1 = min(H, iy0 + 2)
        crop = im.crop((ix0, iy0, ix1, iy1)).resize((256, 256), Image.BICUBIC)
        # Rasterize polygon into crop coordinates (256x256) with light dilation matching index.py MaxFilter(3)
        sx = 256.0 / (ix1 - ix0)
        sy = 256.0 / (iy1 - iy0)
        m_im = Image.new("L", (256, 256), 0)
        ImageDraw.Draw(m_im).polygon([((px - ix0) * sx, (py - iy0) * sy) for px, py in poly_px], fill=255)
        m_im = m_im.filter(ImageFilter.MaxFilter(5)).filter(ImageFilter.GaussianBlur(1.5))
        a = np.asarray(m_im, dtype=np.float32)[:, :, None] / 255.0
        return crop, a

    c_fg, a_fg = cut_box(1.15, 64.0)
    c_ctx, _ = cut_box(1.45, 96.0)
    arr = np.asarray(c_fg, dtype=np.float32)
    blur5 = np.asarray(c_fg.filter(ImageFilter.GaussianBlur(5)), dtype=np.float32)
    blur9 = np.asarray(c_fg.filter(ImageFilter.GaussianBlur(9)), dtype=np.float32)

    def blend(bg: np.ndarray) -> Image.Image:
        return Image.fromarray(np.clip(arr * a_fg + bg * (1.0 - a_fg), 0, 255).astype(np.uint8))

    # Mean surrounding asphalt/border color (neutral local mean)
    bg_ring = arr[a_fg[:, :, 0] < 0.2]
    local_mean = bg_ring.mean(axis=0) if len(bg_ring) >= 32 else np.array([128.0, 128.0, 128.0], dtype=np.float32)
    mean_bg = np.broadcast_to(local_mean[None, None, :], arr.shape)

    return {
        "0_prod_dim28": blend(blur5 * 0.28 + 18.0),   # exact index.py:406
        "1_light_dim60": blend(blur5 * 0.60 + 36.0),  # gentler dim
        "2_blur_only": blend(blur9),                  # blur bg, ZERO darkening!
        "3_local_mean": blend(mean_bg),               # flat local-mean bg (no darkening, no neighbor cars)
        "4_raw_tight": c_fg,                          # unmasked tight pf=1.15
        "5_ctx_145": c_ctx,                           # standard V_ctx pf=1.45
    }


def main() -> None:
    t0 = time.time()
    with MANIFEST.open() as f:
        m = json.load(f)
    with GT.open() as f:
        gt = json.load(f)

    # Collect all in-cell SAM2 objects from non-mismatched audited cells with human labels
    items: list[dict] = []
    for c in m["cells"]:
        cid = c["cell_id"]
        g = gt["cells"].get(cid)
        if not g or not g.get("done") or cid in DATE_MISMATCH_CELLS:
            continue
        pts = g["points"]
        objs = c["sam2_objects"]
        matched: dict[int, dict] = {}
        for pt in pts:
            px, py = float(pt["x"]), float(pt["y"])
            best_o, best_d = None, 999.0
            for o in objs:
                if not (2.5 <= o["area"] <= 60.0):
                    continue
                b = o["bbox"]
                in_p = b[0] - 0.5 <= px <= b[2] + 0.5 and b[1] - 0.5 <= py <= b[3] + 0.5 and pip(px, py, o["poly"])
                if in_p:
                    d = math.hypot(px - o["cx"], py - o["cy"])
                    if d < best_d:
                        best_d, best_o = d, o
            if best_o is not None and best_o["id"] not in matched:
                matched[best_o["id"]] = pt

        im = Image.open(WMS_CACHE / f"wms5cm_{cid}.png").convert("RGB")
        vx0, vy1 = c["tm35"][0] - 10.0, c["tm35"][3] + 10.0
        for o in objs:
            if not o["in_cell"]:
                continue
            pt = matched.get(o["id"])
            items.append({
                "cell_id": cid,
                "stratum": c["stratum"],
                "obj": o,
                "is_veh": 1 if pt is not None else 0,
                "color": pt["color"] if pt else "none",
                "vehicle": pt["vehicle"] if pt else "none",
                "shadow": bool(pt.get("shadow")) if pt else False,
                "crops": make_crops(im, vx0, vy1, o),
            })

    n_veh = sum(x["is_veh"] for x in items)
    print(f"Prepared {len(items)} in-cell objects ({n_veh} vehicles, {len(items)-n_veh} non-vehicles) in {time.time()-t0:.1f}s")

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    print(f"Loading {MODEL_ID} on {device}...")
    proc = AutoProcessor.from_pretrained(MODEL_ID)
    model = AutoModel.from_pretrained(MODEL_ID, torch_dtype=torch.float16 if device != "cpu" else torch.float32).to(device).eval()

    logit_scale = float(model.logit_scale.exp().item())
    logit_bias = float(model.logit_bias.item())
    print(f"Model loaded: logit_scale={logit_scale:.3f}, logit_bias={logit_bias:.3f}")

    # Encode text prompts (exact production SigLIP2 text embeddings)
    txt_inputs = proc(text=[p for _, p in PROMPTS], padding="max_length", max_length=64, truncation=True, return_tensors="pt").to(device)
    with torch.inference_mode():
        th = model.get_text_features(**txt_inputs)
        if not isinstance(th, torch.Tensor):
            th = th.pooler_output
        T_emb = F.normalize(th.float(), dim=-1).cpu().numpy()  # (5, 1024)

    variant_names = list(items[0]["crops"].keys())
    y = np.array([x["is_veh"] for x in items])
    colors = np.array([x["color"] for x in items])
    vehicles = np.array([x["vehicle"] for x in items])
    shadows = np.array([x["shadow"] for x in items])
    strata = np.array([x["stratum"] for x in items])

    # Sanity-check our prod_dim28 against stored s2_fg("car") from metro-5cm-v3.cfobj!
    stored_fg = np.array([x["obj"]["s2_fg"][0] for x in items])
    stored_ctx = np.array([x["obj"]["s2_ctx"][0] for x in items])

    results = {}
    for vname in variant_names:
        tv = time.time()
        # Dual 0° + 90° orientation-averaged embeddings matching pipeline/index.py:423-434
        imgs_0 = [np.asarray(x["crops"][vname], dtype=np.float32) for x in items]
        imgs_90 = [np.rot90(a, k=1, axes=(0, 1)) for a in imgs_0]
        all_arr = np.stack(imgs_0 + imgs_90, axis=0)
        embs = []
        with torch.inference_mode():
            for i in range(0, len(all_arr), 64):
                batch = torch.from_numpy(all_arr[i : i + 64]).to(device).permute(0, 3, 1, 2) / 127.5 - 1.0
                if device != "cpu":
                    batch = batch.to(torch.float16)
                h = model.get_image_features(pixel_values=batch)
                if not isinstance(h, torch.Tensor):
                    h = h.pooler_output
                embs.append(F.normalize(h.float(), dim=-1).cpu().numpy())
        E = np.concatenate(embs, axis=0)
        n = len(items)
        efg = E[:n] + E[n:]
        efg /= np.linalg.norm(efg, axis=1, keepdims=True) + 1e-12
        probs = 1.0 / (1.0 + np.exp(-np.clip(logit_scale * (efg @ T_emb.T) + logit_bias, -20.0, 20.0)))
        p_car = probs[:, 0]
        results[vname] = probs

        ap = avg_precision(p_car, y)
        p80 = prec_at_recall(p_car, y, 0.80)
        p90 = prec_at_recall(p_car, y, 0.90)
        p95 = prec_at_recall(p_car, y, 0.95)
        r50 = float((p_car[y == 1] >= 0.50).mean())
        p50 = float((y[p_car >= 0.50] == 1).mean()) if (p_car >= 0.50).any() else 0.0
        bleed_h3 = int(((y == 0) & (strata == "H3") & (p_car >= 0.30)).sum())
        tot_h3_neg = int(((y == 0) & (strata == "H3")).sum())
        bleed_all = int(((y == 0) & (p_car >= 0.30)).sum())
        tot_neg = int((y == 0).sum())

        med_w = float(np.median(p_car[(y == 1) & (colors == "white")]))
        med_r = float(np.median(p_car[(y == 1) & (colors == "red")]))
        med_bl = float(np.median(p_car[(y == 1) & (colors == "blue")]))
        med_bk_sun = float(np.median(p_car[(y == 1) & (colors == "black") & (~shadows)]))
        med_bk_sh = float(np.median(p_car[(y == 1) & (colors == "black") & shadows]))
        r50_bk = float((p_car[(y == 1) & (colors == "black")] >= 0.50).mean())
        r50_w = float((p_car[(y == 1) & (colors == "white")] >= 0.50).mean())
        r50_van = float((p_car[(y == 1) & (vehicles == "van")] >= 0.50).mean())

        print(
            f"\n[{vname}] ({time.time()-tv:.1f}s)\n"
            f"  Ranking: AP={ap:.4f} | P@80%R={p80:.3f} | P@90%R={p90:.3f} | P@95%R={p95:.3f} | @0.50: P={p50:.3f} R={r50:.3f}\n"
            f"  Color med P('car'): white={med_w:.3f} (R@50={r50_w*100:4.1f}%) | red={med_r:.3f} | blue={med_bl:.3f} | black_sun={med_bk_sun:.3f} | black_sh={med_bk_sh:.3f} (black R@50={r50_bk*100:4.1f}%) | van R@50={r50_van*100:4.1f}%\n"
            f"  Non-veh bleed (>=0.30): all={bleed_all}/{tot_neg} ({100*bleed_all/tot_neg:.1f}%) | H3={bleed_h3}/{tot_h3_neg}"
        )

    # Print stored production .cfobj reference & correlation with 0_prod_dim28
    corr_fg = float(np.corrcoef(stored_fg, results["0_prod_dim28"][:, 0])[0, 1])
    corr_ctx = float(np.corrcoef(stored_ctx, results["5_ctx_145"][:, 0])[0, 1])
    print(f"\nSanity check vs production .cfobj PCA-512: corr(stored_fg, 0_prod_dim28)={corr_fg:.3f} | corr(stored_ctx, 5_ctx_145)={corr_ctx:.3f}")
    print(f"Stored .cfobj s2_fg:  AP={avg_precision(stored_fg, y):.4f} | P@90%R={prec_at_recall(stored_fg, y, 0.90):.3f} | P@95%R={prec_at_recall(stored_fg, y, 0.95):.3f}")
    print(f"Stored .cfobj s2_ctx: AP={avg_precision(stored_ctx, y):.4f} | P@90%R={prec_at_recall(stored_ctx, y, 0.90):.3f} | P@95%R={prec_at_recall(stored_ctx, y, 0.95):.3f}")

    # Also check color query AP ("bright red car", "black car", "blue car") across crop variants!
    print("\n=== COLOR-QUERY AP ACROSS CROP VARIANTS ===")
    for col_idx, col_key in [(1, "red"), (2, "white"), (3, "black"), (4, "blue")]:
        yc = ((y == 1) & (colors == col_key)).astype(int)
        row = f"  {col_key:6s} (n={int(yc.sum()):3d}): "
        row += " | ".join(f"{vn.split('_',1)[1]}={avg_precision(results[vn][:, col_idx], yc):.3f}" for vn in variant_names)
        print(row)


if __name__ == "__main__":
    main()
