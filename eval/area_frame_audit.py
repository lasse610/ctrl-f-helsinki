#!/usr/bin/env python3
"""
Ctrl+F Helsinki — Native 5 cm Raw-Pixel 40x40 m Area-Frame Ground-Truth, Adjudication & Stats Tool.

Serves a fast local annotation, disagreement-adjudication, and statistical audit web UI
(http://127.0.0.1:8787) over the exact stratified SRS manifest produced by `area_frame_sample`.

Design principles:
  1. Native 5.0 cm/px imagery: fetches exact EPSG:3067 1200x1200 WMS crops (60x60 m) matching
     exact `.cfobj` provenance (`Ortoilmakuva_2026_5cm` vs `historia:orto_2023`), with a toggle
     to compare against the 15 cm `.cftil` basemap tile.
  2. Strict blindness & lock: hides stratum labels (H0..H3) while counting and locks pin edits
     once SAM2 masks are revealed (unless explicitly unlocked and logged).
  3. Design-based inference: computes Stratified Difference Estimates (Welch-Satterthwaite t-CI),
     Horvitz-Thompson direct estimates, design-weighted SAM2 recall with stratified cluster
     bootstrap 95% CIs, and adjudicated precision / human-miss / date-mismatch rates.
"""

from __future__ import annotations

import argparse
import io
import json
import math
import os
import random
import struct
import threading
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MANIFEST = REPO_ROOT / "data" / "eval" / "area_frame_manifest.json"
DEFAULT_GT = REPO_ROOT / "data" / "eval" / "area_frame_gt.json"
DEFAULT_ADJ = REPO_ROOT / "data" / "eval" / "area_frame_adjudication.json"
DEFAULT_TILE_CACHE = REPO_ROOT / "data" / "eval" / "tile_cache"
DEFAULT_WMS_CACHE = REPO_ROOT / "data" / "eval" / "wms5cm_cache"
TILE_BASE = "https://helsinki.lassetammela.fi"
IMG_PX = 1200  # 60 m x 60 m at exact 5.0 cm/px (cell 40x40 m sits at [200..1000])

# --- Exact ETRS-TM35FIN (EPSG:3067) -> WGS84 (matches server/src/geo.rs to < 1 mm) ---
_A = 6_378_137.0
_F = 1.0 / 298.257222101
_K0 = 0.9996
_E0 = 500_000.0
_LON0 = math.radians(27.0)
_N = _F / (2.0 - _F)
_N2, _N3, _N4 = _N**2, _N**3, _N**4
_A_BAR = _A / (1.0 + _N) * (1.0 + _N2 / 4.0 + _N4 / 64.0)
_B = (
    0.5 * _N - 2.0 / 3.0 * _N2 + 37.0 / 96.0 * _N3 - 1.0 / 360.0 * _N4,
    1.0 / 48.0 * _N2 + 1.0 / 15.0 * _N3 - 437.0 / 1440.0 * _N4,
    17.0 / 480.0 * _N3 - 37.0 / 840.0 * _N4,
    4397.0 / 161280.0 * _N4,
)
_D = (
    2.0 * _N - 2.0 / 3.0 * _N2 - 2.0 * _N3 + 116.0 / 45.0 * _N4,
    7.0 / 3.0 * _N2 - 8.0 / 5.0 * _N3 - 227.0 / 45.0 * _N4,
    56.0 / 15.0 * _N3 - 136.0 / 35.0 * _N4,
    4279.0 / 630.0 * _N4,
)


def tm35_to_wgs84(x: float, y: float) -> tuple[float, float]:
    xi = y / (_K0 * _A_BAR)
    eta = (x - _E0) / (_K0 * _A_BAR)
    xi_p, eta_p = xi, eta
    for j, bj in enumerate(_B):
        k = 2.0 * (j + 1)
        xi_p -= bj * math.sin(k * xi) * math.cosh(k * eta)
        eta_p -= bj * math.cos(k * xi) * math.sinh(k * eta)
    chi = math.asin(math.sin(xi_p) / math.cosh(eta_p))
    phi = chi + sum(dj * math.sin(2.0 * (j + 1) * chi) for j, dj in enumerate(_D))
    lam = _LON0 + math.atan(math.sinh(eta_p) / math.cos(xi_p))
    return math.degrees(lam), math.degrees(phi)


def wgs84_to_tile_f(lon: float, lat: float, z: int = 19) -> tuple[float, float]:
    n = 1 << z
    tx = (lon + 180.0) / 360.0 * n
    lr = math.radians(lat)
    ty = (1.0 - math.log(math.tan(lr) + 1.0 / math.cos(lr)) / math.pi) * 0.5 * n
    return tx, ty


def point_in_poly(x: float, y: float, poly: list[list[float]]) -> bool:
    n = len(poly)
    if n < 3:
        return False
    inside = False
    j = n - 1
    for i in range(n):
        xi, yi = poly[i]
        xj, yj = poly[j]
        if ((yi > y) != (yj > y)) and (x < (xj - xi) * (y - yi) / (yj - yi + 1e-18) + xi):
            inside = not inside
        j = i
    return inside


def t_crit_975(df: float) -> float:
    """Two-sided 95% Student-t critical value (accurate to <0.002 for all df >= 1)."""
    table = [
        (1, 12.706), (2, 4.303), (3, 3.182), (4, 2.776), (5, 2.571),
        (6, 2.447), (7, 2.365), (8, 2.306), (9, 2.262), (10, 2.228),
        (12, 2.179), (15, 2.131), (20, 2.086), (25, 2.060), (30, 2.042),
        (40, 2.021), (60, 2.000), (120, 1.980), (1000, 1.962),
    ]
    if df <= 1.0:
        return 12.706
    if df >= 1000.0:
        return 1.960
    for i in range(len(table) - 1):
        d0, t0 = table[i]
        d1, t1 = table[i + 1]
        if d0 <= df <= d1:
            w = (1.0 / df - 1.0 / d0) / (1.0 / d1 - 1.0 / d0)
            return t0 + w * (t1 - t0)
    return 1.960


def match_cell_1to1(pts: list[dict[str, Any]], objs: list[dict[str, Any]]) -> tuple[dict[int, dict[str, Any]], list[int]]:
    """Strict 1-to-1 greedy matching of human clicks -> vehicle-sized SAM2 polygons (2.5..60 m²).

    Returns:
      matched_by_oid: map from SAM2 object id -> matched human point dict
      unmatched_pt_idxs: indices into `pts` that did not match any vehicle-sized SAM2 mask
    """
    veh_objs = [o for o in objs if 2.5 <= o["area"] <= 60.0]
    candidates: list[tuple[float, int, int]] = []  # (score, pt_idx, obj_idx)
    for pi, pt in enumerate(pts):
        px, py = float(pt["x"]), float(pt["y"])
        for oi, o in enumerate(veh_objs):
            b = o["bbox"]
            in_p = (
                b[0] - 0.5 <= px <= b[2] + 0.5
                and b[1] - 0.5 <= py <= b[3] + 0.5
                and point_in_poly(px, py, o["poly"])
            )
            dist = math.hypot(px - o["cx"], py - o["cy"])
            if in_p:
                candidates.append((dist * 0.1, pi, oi))
            elif dist <= 1.25:
                candidates.append((1.0 + dist * 0.1, pi, oi))
    candidates.sort()
    used_p: set[int] = set()
    used_o: set[int] = set()
    matched_by_oid: dict[int, dict[str, Any]] = {}
    for _, pi, oi in candidates:
        if pi in used_p or oi in used_o:
            continue
        used_p.add(pi)
        used_o.add(oi)
        matched_by_oid[veh_objs[oi]["id"]] = pts[pi]
    unmatched_pt_idxs = [pi for pi in range(len(pts)) if pi not in used_p]
    return matched_by_oid, unmatched_pt_idxs


class AuditState:
    def __init__(
        self,
        manifest_path: Path,
        gt_path: Path,
        adj_path: Path,
        tile_cache_dir: Path,
        wms_cache_dir: Path,
    ) -> None:
        self.manifest_path = manifest_path
        self.gt_path = gt_path
        self.adj_path = adj_path
        self.tile_cache_dir = tile_cache_dir
        self.wms_cache_dir = wms_cache_dir
        self.tile_cache_dir.mkdir(parents=True, exist_ok=True)
        self.wms_cache_dir.mkdir(parents=True, exist_ok=True)
        self.lock = threading.Lock()
        self.tile_lock = threading.Lock()

        with manifest_path.open("r", encoding="utf-8") as f:
            self.manifest: dict[str, Any] = json.load(f)
        self.cells_by_id: dict[str, dict[str, Any]] = {
            c["cell_id"]: c for c in self.manifest["cells"]
        }

        if gt_path.exists():
            with gt_path.open("r", encoding="utf-8") as f:
                self.gt: dict[str, Any] = json.load(f)
        else:
            self.gt = {"version": 1, "seed": self.manifest["seed"], "cells": {}}

        if adj_path.exists():
            with adj_path.open("r", encoding="utf-8") as f:
                self.adj: dict[str, Any] = json.load(f)
        else:
            self.adj = {"version": 1, "items": {}}

    def save_gt(self) -> None:
        tmp = self.gt_path.with_suffix(".json.tmp")
        with tmp.open("w", encoding="utf-8") as f:
            json.dump(self.gt, f, indent=2)
        os.replace(tmp, self.gt_path)

    def save_adj(self) -> None:
        tmp = self.adj_path.with_suffix(".json.tmp")
        with tmp.open("w", encoding="utf-8") as f:
            json.dump(self.adj, f, indent=2)
        os.replace(tmp, self.adj_path)

    def render_wms5cm_png(self, cell_id: str) -> bytes:
        png_path = self.wms_cache_dir / f"wms5cm_{cell_id}.png"
        if png_path.exists():
            return png_path.read_bytes()

        cell = self.cells_by_id[cell_id]
        x0, y0, x1, y1 = cell["tm35"]
        margin = float(self.manifest.get("margin_m", 10.0))
        vx0, vy0, vx1, vy1 = x0 - margin, y0 - margin, x1 + margin, y1 + margin
        if cell.get("wms_source") == "vantaa_2023":
            url = (
                f"https://gis.vantaa.fi/geoserver/wms?service=WMS&version=1.1.1&request=GetMap"
                f"&layers=historia:orto_2023&srs=EPSG:3067&bbox={vx0:.2f},{vy0:.2f},{vx1:.2f},{vy1:.2f}"
                f"&width={IMG_PX}&height={IMG_PX}&format=image/jpeg"
            )
        else:
            url = (
                f"https://kartta.hel.fi/ws/geoserver/avoindata/wms?service=WMS&version=1.1.1&request=GetMap"
                f"&layers=Ortoilmakuva_2026_5cm&srs=EPSG:3067&bbox={vx0:.2f},{vy0:.2f},{vx1:.2f},{vy1:.2f}"
                f"&width={IMG_PX}&height={IMG_PX}&format=image/jpeg"
            )
        req = urllib.request.Request(url, headers={"User-Agent": "ctrl-f-area-frame/1.0"})
        with urllib.request.urlopen(req, timeout=30) as resp:
            raw = resp.read()
        im = Image.open(io.BytesIO(raw)).convert("RGB")
        out = io.BytesIO()
        im.save(out, format="PNG", optimize=False)
        data = out.getvalue()
        tmp = png_path.with_suffix(".tmp")
        tmp.write_bytes(data)
        os.replace(tmp, png_path)
        return data

    def fetch_tile_block(self, z: int, bx: int, by: int) -> dict[tuple[int, int], bytes]:
        block_path = self.tile_cache_dir / f"b_{z}_{bx}_{by}.bin"
        if not block_path.exists():
            with self.tile_lock:
                if not block_path.exists():
                    url = f"{TILE_BASE}/tile_block2/2026/{z}/{bx}/{by}"
                    req = urllib.request.Request(url, headers={"User-Agent": "ctrl-f-area-frame/1.0"})
                    with urllib.request.urlopen(req, timeout=25) as resp:
                        raw = resp.read()
                    tmp = block_path.with_suffix(".tmp")
                    tmp.write_bytes(raw)
                    os.replace(tmp, block_path)
        buf = block_path.read_bytes()
        tiles: dict[tuple[int, int], bytes] = {}
        pos = 0
        while pos + 12 <= len(buf):
            tx, ty, ln = struct.unpack_from("<III", buf, pos)
            pos += 12
            tiles[(tx, ty)] = buf[pos : pos + ln]
            pos += ln
        return tiles

    def render_cftil_png(self, cell_id: str) -> bytes:
        png_path = self.tile_cache_dir / f"cell_{cell_id}.png"
        if png_path.exists():
            return png_path.read_bytes()

        cell = self.cells_by_id[cell_id]
        x0, y0, x1, y1 = cell["tm35"]
        margin = float(self.manifest.get("margin_m", 10.0))
        vx0, vy0, vx1, vy1 = x0 - margin, y0 - margin, x1 + margin, y1 + margin

        z = 19
        tl = wgs84_to_tile_f(*tm35_to_wgs84(vx0, vy1), z)
        tr = wgs84_to_tile_f(*tm35_to_wgs84(vx1, vy1), z)
        bl = wgs84_to_tile_f(*tm35_to_wgs84(vx0, vy0), z)
        br = wgs84_to_tile_f(*tm35_to_wgs84(vx1, vy0), z)

        xs = [tl[0], tr[0], bl[0], br[0]]
        ys = [tl[1], tr[1], bl[1], br[1]]
        tx_min, tx_max = int(math.floor(min(xs))), int(math.floor(max(xs)))
        ty_min, ty_max = int(math.floor(min(ys))), int(math.floor(max(ys)))

        nx = tx_max - tx_min + 1
        ny = ty_max - ty_min + 1
        canvas = Image.new("RGB", (nx * 256, ny * 256), (18, 24, 34))

        blocks_needed = {(tx // 2, ty // 2) for tx in range(tx_min, tx_max + 1) for ty in range(ty_min, ty_max + 1)}
        for bx, by in blocks_needed:
            tiles = self.fetch_tile_block(z, bx, by)
            for (tx, ty), webp in tiles.items():
                if tx_min <= tx <= tx_max and ty_min <= ty <= ty_max and webp:
                    im = Image.open(io.BytesIO(webp)).convert("RGB")
                    canvas.paste(im, ((tx - tx_min) * 256, (ty - ty_min) * 256))

        ix_tl, iy_tl = (tl[0] - tx_min) * 256.0, (tl[1] - ty_min) * 256.0
        ix_tr, iy_tr = (tr[0] - tx_min) * 256.0, (tr[1] - ty_min) * 256.0
        ix_bl, iy_bl = (bl[0] - tx_min) * 256.0, (bl[1] - ty_min) * 256.0
        a = (ix_tr - ix_tl) / IMG_PX
        b = (ix_bl - ix_tl) / IMG_PX
        c = ix_tl
        d = (iy_tr - iy_tl) / IMG_PX
        e = (iy_bl - iy_tl) / IMG_PX
        f = iy_tl

        warped = canvas.transform((IMG_PX, IMG_PX), Image.AFFINE, (a, b, c, d, e, f), Image.BICUBIC)
        out = io.BytesIO()
        warped.save(out, format="PNG", optimize=False)
        data = out.getvalue()
        tmp = png_path.with_suffix(".tmp")
        tmp.write_bytes(data)
        os.replace(tmp, png_path)
        return data

    def prewarm_cells(self, cell_ids: list[str]) -> None:
        def _run() -> None:
            for cid in cell_ids:
                try:
                    self.render_wms5cm_png(cid)
                except Exception:
                    pass
        threading.Thread(target=_run, daemon=True).start()

    def build_adjudication_queue(self) -> list[dict[str, Any]]:
        """Every disagreement across completed cells:
        - 'mask': unmatched in-cell vehicle-sized SAM2 mask with s2_fg('car') >= 0.25 or s1_car >= 0.30
        - 'click': unmatched human click with no matching vehicle-sized SAM2 mask
        """
        with self.lock:
            gt_cells = dict(self.gt.get("cells", {}))
            adj_items = dict(self.adj.get("items", {}))

        queue: list[dict[str, Any]] = []
        for c in self.manifest["cells"]:
            cid = c["cell_id"]
            g = gt_cells.get(cid)
            if not g or not g.get("done"):
                continue
            pts = g.get("points", [])
            objs = c.get("sam2_objects", [])
            matched_by_oid, unmatched_pts = match_cell_1to1(pts, objs)

            # Type A: unmatched high-score SAM2 masks
            for o in objs:
                if not o["in_cell"] or not (2.5 <= o["area"] <= 60.0):
                    continue
                if o["id"] in matched_by_oid:
                    continue
                if o["s2_fg"][0] < 0.25 and o["s1_car"] < 0.30:
                    continue
                key = f"mask:{cid}:{o['id']}"
                queue.append({
                    "key": key,
                    "kind": "mask",
                    "cell_id": cid,
                    "stratum": c["stratum"],
                    "city": c["city"],
                    "wms_source": c.get("wms_source", "helsinki_2026"),
                    "cx": o["cx"],
                    "cy": o["cy"],
                    "area": o["area"],
                    "s1_car": o["s1_car"],
                    "s2_fg_car": o["s2_fg"][0],
                    "s2_ctx_car": o["s2_ctx"][0],
                    "obj_id": o["id"],
                    "poly": o["poly"],
                    "label": adj_items.get(key, {}).get("label"),
                })

            # Type B: unmatched human clicks
            for pi in unmatched_pts:
                pt = pts[pi]
                key = f"click:{cid}:{pi}"
                queue.append({
                    "key": key,
                    "kind": "click",
                    "cell_id": cid,
                    "stratum": c["stratum"],
                    "city": c["city"],
                    "wms_source": c.get("wms_source", "helsinki_2026"),
                    "cx": float(pt["x"]),
                    "cy": float(pt["y"]),
                    "color": pt.get("color", "other"),
                    "vehicle": pt.get("vehicle", "car"),
                    "shadow": bool(pt.get("shadow", False)),
                    "label": adj_items.get(key, {}).get("label"),
                })

        # Sort masks highest s2_fg_car first, then clicks
        queue.sort(key=lambda x: (0 if x["kind"] == "mask" else 1, -(x.get("s2_fg_car", 0.0))))
        return queue

    def compute_stats(self) -> dict[str, Any]:
        with self.lock:
            gt_cells = dict(self.gt.get("cells", {}))
            adj_items = dict(self.adj.get("items", {}))

        strata_meta = self.manifest["strata"]
        done_by_h: dict[str, list[tuple[dict[str, Any], dict[str, Any]]]] = {s["name"]: [] for s in strata_meta}
        prefix_warnings: list[str] = []

        for s in strata_meta:
            h = s["name"]
            h_cells = sorted(
                [c for c in self.manifest["cells"] if c["stratum"] == h],
                key=lambda c: c["stratum_seq"],
            )
            seen_gap = False
            for c in h_cells:
                g = gt_cells.get(c["cell_id"])
                if g and g.get("done"):
                    if seen_gap:
                        prefix_warnings.append(
                            f"{h}: cell #{c['stratum_seq']} audited after an unfinished earlier cell (keep prefix order for pure SRS)"
                        )
                    done_by_h[h].append((c, g))
                else:
                    seen_gap = True

        targets = [
            ("all_vehicles", "All Vehicles", "car_50", lambda pt: True),
            ("red", "Red / Orange", "red_50", lambda pt: pt.get("color") == "red"),
            ("white", "White / Silver", "white_50", lambda pt: pt.get("color") == "white"),
            ("black", "Black / Dark", "black_50", lambda pt: pt.get("color") == "black"),
            ("blue", "Blue", "blue_50", lambda pt: pt.get("color") == "blue"),
            ("van", "Vans / Trucks", "van_50", lambda pt: pt.get("vehicle") == "van"),
        ]

        estimates = []
        for tkey, tlabel, model_key, pred_fn in targets:
            t_model_total = sum(int(s["model_totals"][model_key]) for s in strata_meta)
            t_diff = float(t_model_total)
            t_ht = 0.0
            var_diff = 0.0
            var_ht = 0.0
            v_diff_terms: list[tuple[float, int]] = []
            v_ht_terms: list[tuple[float, int]] = []
            sum_y = 0
            sum_yhat = 0
            stratum_rows = []
            complete_strata = 0

            for s in strata_meta:
                h = s["name"]
                N_h = int(s["N"])
                T_mod_h = int(s["model_totals"][model_key])
                pairs = done_by_h[h]
                n_h = len(pairs)
                if n_h == 0:
                    stratum_rows.append({
                        "stratum": h, "N": N_h, "n": 0, "mean_y": None, "mean_yhat": None,
                        "mean_d": None, "sd_d": None, "var_contrib_diff": 0.0,
                    })
                    continue
                complete_strata += 1
                ys = [sum(1 for pt in g.get("points", []) if pred_fn(pt)) for _, g in pairs]
                yhats = [int(c["model_counts_s1"][model_key]) for c, _ in pairs]
                ds = [y - yh for y, yh in zip(ys, yhats)]
                sum_y += sum(ys)
                sum_yhat += sum(yhats)
                mean_y = sum(ys) / n_h
                mean_yh = sum(yhats) / n_h
                mean_d = sum(ds) / n_h
                t_diff += N_h * mean_d
                t_ht += N_h * mean_y

                if n_h >= 2:
                    s2_d = sum((d - mean_d) ** 2 for d in ds) / (n_h - 1)
                    s2_y = sum((y - mean_y) ** 2 for y in ys) / (n_h - 1)
                    fpc = max(0.0, 1.0 - n_h / N_h)
                    vh_d = (N_h * N_h) * fpc * s2_d / n_h
                    vh_y = (N_h * N_h) * fpc * s2_y / n_h
                    var_diff += vh_d
                    var_ht += vh_y
                    if vh_d > 0:
                        v_diff_terms.append((vh_d, n_h - 1))
                    if vh_y > 0:
                        v_ht_terms.append((vh_y, n_h - 1))
                else:
                    s2_d = 0.0
                    vh_d = 0.0

                stratum_rows.append({
                    "stratum": h,
                    "N": N_h,
                    "n": n_h,
                    "T_model_h": T_mod_h,
                    "mean_y": round(mean_y, 3),
                    "mean_yhat": round(mean_yh, 3),
                    "mean_d": round(mean_d, 3),
                    "sd_d": round(math.sqrt(s2_d), 3) if n_h >= 2 else None,
                    "var_contrib_diff": round(vh_d, 1),
                })

            def _ci(var_val: float, terms: list[tuple[float, int]]) -> tuple[float, float]:
                if var_val <= 0 or not terms:
                    return 0.0, 0.0
                denom = sum((v * v) / df for v, df in terms)
                df_eff = (var_val * var_val) / denom if denom > 0 else 1.0
                tc = t_crit_975(df_eff)
                return tc * math.sqrt(var_val), df_eff

            ci_diff, df_diff = _ci(var_diff, v_diff_terms)
            ci_ht, df_ht = _ci(var_ht, v_ht_terms)
            estimates.append({
                "key": tkey,
                "label": tlabel,
                "model_key": model_key,
                "t_model": t_model_total,
                "t_diff": round(t_diff, 1),
                "ci_diff": round(ci_diff, 1),
                "df_diff": round(df_diff, 1),
                "lo_diff": round(max(0.0, t_diff - ci_diff), 1),
                "hi_diff": round(t_diff + ci_diff, 1),
                "t_ht": round(t_ht, 1),
                "ci_ht": round(ci_ht, 1),
                "df_ht": round(df_ht, 1),
                "sample_y": sum_y,
                "sample_yhat": sum_yhat,
                "complete_strata": complete_strata,
                "strata": stratum_rows,
            })

        # --- Strict 1-to-1 SAM2 Proposal Recall (BOTH pooled AND design-weighted + cluster bootstrap CI) ---
        color_order = ["red", "white", "black", "blue", "other"]
        color_to_s2_idx = {"red": 1, "white": 2, "black": 3, "blue": 4}
        recall_buckets: dict[str, dict[str, int]] = {
            k: {"total": 0, "sam2_veh": 0, "s1_car50": 0, "s2_car50": 0, "s2_color50": 0, "shadow_total": 0, "shadow_sam2_veh": 0}
            for k in ["all"] + color_order + ["van"]
        }
        fp_stats = {"s1_car50_in_cell": 0, "s1_car50_unmatched": 0, "s2_car50_in_cell": 0, "s2_car50_unmatched": 0}
        cell_recall_rows: dict[str, list[tuple[int, int, int]]] = {s["name"]: [] for s in strata_meta}  # (tot, hit, shadow)

        for s in strata_meta:
            h = s["name"]
            for c, g in done_by_h[h]:
                pts = g.get("points", [])
                objs = c.get("sam2_objects", [])
                matched_by_oid, unmatched_pts = match_cell_1to1(pts, objs)
                oid_for_pt = {id(pt): oid for oid, pt in matched_by_oid.items()}
                obj_by_id = {o["id"]: o for o in objs}
                c_tot, c_hit, c_sh = 0, 0, 0

                for pt in pts:
                    col = pt.get("color", "other")
                    is_van = pt.get("vehicle") == "van"
                    is_sh = bool(pt.get("shadow", False))
                    oid = oid_for_pt.get(id(pt))
                    hit_veh = obj_by_id.get(oid) if oid is not None else None
                    c_tot += 1
                    if hit_veh is not None:
                        c_hit += 1
                    if is_sh:
                        c_sh += 1

                    keys_to_bump = ["all"]
                    if col in recall_buckets:
                        keys_to_bump.append(col)
                    if is_van:
                        keys_to_bump.append("van")
                    for bk in keys_to_bump:
                        bkt = recall_buckets[bk]
                        bkt["total"] += 1
                        if is_sh:
                            bkt["shadow_total"] += 1
                        if hit_veh is not None:
                            bkt["sam2_veh"] += 1
                            if is_sh:
                                bkt["shadow_sam2_veh"] += 1
                            if hit_veh["s1_car"] >= 0.50:
                                bkt["s1_car50"] += 1
                            if hit_veh["s2_fg"][0] >= 0.50:
                                bkt["s2_car50"] += 1
                            if bk in color_to_s2_idx and hit_veh["s2_fg"][color_to_s2_idx[bk]] >= 0.50:
                                bkt["s2_color50"] += 1
                            elif bk == "van" and hit_veh["s2_fg"][5] >= 0.50:
                                bkt["s2_color50"] += 1
                cell_recall_rows[h].append((c_tot, c_hit, c_sh))

                for o in objs:
                    if not o["in_cell"]:
                        continue
                    is_matched = o["id"] in matched_by_oid
                    if o["s1_car"] >= 0.50:
                        fp_stats["s1_car50_in_cell"] += 1
                        if not is_matched:
                            fp_stats["s1_car50_unmatched"] += 1
                    if o["s2_fg"][0] >= 0.50:
                        fp_stats["s2_car50_in_cell"] += 1
                        if not is_matched:
                            fp_stats["s2_car50_unmatched"] += 1

        # Exact design-weighted SAM2 recall + stratified cluster bootstrap 95% CI
        w_tot = w_hit = w_sh = 0.0
        for s in strata_meta:
            h, N_h = s["name"], int(s["N"])
            rows = cell_recall_rows[h]
            if not rows:
                continue
            w_cell = N_h / len(rows)
            for ct, ch, cs in rows:
                w_tot += w_cell * ct
                w_hit += w_cell * ch
                w_sh += w_cell * cs

        weighted_recall = (w_hit / w_tot) if w_tot > 0 else None
        weighted_shadow = (w_sh / w_tot) if w_tot > 0 else None
        boot_lo = boot_hi = None
        if w_tot > 0 and all(len(cell_recall_rows[s["name"]]) >= 2 for s in strata_meta):
            rng = random.Random(20261214)
            boots: list[float] = []
            for _ in range(1000):
                bt = bh = 0.0
                for s in strata_meta:
                    h, N_h = s["name"], int(s["N"])
                    rows = cell_recall_rows[h]
                    n_h = len(rows)
                    w_cell = N_h / n_h
                    for _ in range(n_h):
                        ct, ch, _ = rows[rng.randrange(n_h)]
                        bt += w_cell * ct
                        bh += w_cell * ch
                if bt > 0:
                    boots.append(bh / bt)
            boots.sort()
            if boots:
                boot_lo = round(100.0 * boots[int(0.025 * len(boots))], 1)
                boot_hi = round(100.0 * boots[int(0.975 * len(boots))], 1)

        # Adjudication summary
        adj_queue = self.build_adjudication_queue()
        adj_mask_counts: dict[str, int] = {}
        adj_click_counts: dict[str, int] = {}
        adj_done = 0
        for it in adj_queue:
            lbl = it.get("label")
            if lbl:
                adj_done += 1
                if it["kind"] == "mask":
                    adj_mask_counts[lbl] = adj_mask_counts.get(lbl, 0) + 1
                else:
                    adj_click_counts[lbl] = adj_click_counts.get(lbl, 0) + 1

        progress = [
            {
                "stratum": s["name"],
                "label": s["label"],
                "N": s["N"],
                "primary_n": s["primary_n"],
                "done": len(done_by_h[s["name"]]),
            }
            for s in strata_meta
        ]
        total_done = sum(len(v) for v in done_by_h.values())
        primary_done = sum(
            1 for c in self.manifest["cells"]
            if c["primary_order"] is not None and gt_cells.get(c["cell_id"], {}).get("done")
        )
        return {
            "total_done": total_done,
            "primary_done": primary_done,
            "primary_total": sum(int(s["primary_n"]) for s in strata_meta),
            "progress": progress,
            "prefix_warnings": prefix_warnings,
            "estimates": estimates,
            "recall": recall_buckets,
            "weighted": {
                "sam2_recall_pct": round(100.0 * weighted_recall, 1) if weighted_recall is not None else None,
                "sam2_recall_ci": [boot_lo, boot_hi],
                "shadow_share_pct": round(100.0 * weighted_shadow, 1) if weighted_shadow is not None else None,
            },
            "false_positives": fp_stats,
            "adjudication": {
                "total": len(adj_queue),
                "done": adj_done,
                "masks": adj_mask_counts,
                "clicks": adj_click_counts,
            },
        }


HTML_PAGE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Ctrl+F Helsinki · Area-Frame Ground Truth (Native 5 cm)</title>
<style>
  :root {
    --bg: #0c1017; --panel: #141a24; --border: #253042; --text: #e6edf7; --muted: #8b9bb4;
    --accent: #38bdf8; --ok: #34d399; --warn: #fbbf24; --bad: #fb7185;
  }
  * { box-sizing: border-box; }
  body { margin: 0; font: 13px/1.45 -apple-system, BlinkMacSystemFont, "Inter", sans-serif; background: var(--bg); color: var(--text); height: 100vh; display: flex; flex-direction: column; overflow: hidden; }
  header { display: flex; align-items: center; gap: 10px; padding: 8px 14px; background: var(--panel); border-bottom: 1px solid var(--border); flex-shrink: 0; }
  header h1 { font-size: 14px; margin: 0; font-weight: 650; letter-spacing: -0.01em; }
  .tabs { display: flex; gap: 6px; margin-left: 8px; }
  .tab { background: transparent; border: 1px solid var(--border); color: var(--muted); padding: 4px 10px; border-radius: 6px; cursor: pointer; font-size: 12px; font-weight: 600; }
  .tab.active { background: #1e293b; color: var(--text); border-color: var(--accent); }
  .pill { background: #1c2534; border: 1px solid var(--border); border-radius: 99px; padding: 2px 9px; font-size: 12px; color: var(--muted); }
  .pill b { color: var(--text); }
  .spacer { flex: 1; }
  main { flex: 1; display: flex; min-height: 0; }

  #view-annotate, #view-adjudicate { display: flex; flex: 1; min-height: 0; }
  #view-adjudicate, #view-stats { display: none; }
  .sidebar { width: 290px; background: var(--panel); border-right: 1px solid var(--border); display: flex; flex-direction: column; min-height: 0; }
  .sec { padding: 10px 12px; border-bottom: 1px solid var(--border); }
  .sec h2 { margin: 0 0 6px; font-size: 11px; text-transform: uppercase; letter-spacing: 0.06em; color: var(--muted); }
  .palette { display: grid; grid-template-columns: 1fr 1fr; gap: 6px; }
  .cbtn { display: flex; align-items: center; gap: 7px; padding: 6px 8px; border-radius: 6px; border: 1px solid var(--border); background: #111620; color: var(--text); cursor: pointer; font-size: 12px; text-align: left; }
  .cbtn.active { border-color: var(--accent); background: #1a273b; box-shadow: 0 0 0 1px var(--accent) inset; }
  .dot { width: 11px; height: 11px; border-radius: 50%; flex-shrink: 0; border: 1.5px solid rgba(255,255,255,0.85); }
  .kbd { margin-left: auto; font: 11px ui-monospace, monospace; color: var(--muted); background: #0c1017; padding: 1px 5px; border-radius: 4px; border: 1px solid var(--border); }
  .toggles { display: flex; gap: 6px; margin-top: 8px; }
  .tbtn { flex: 1; padding: 5px 7px; border-radius: 6px; border: 1px solid var(--border); background: #111620; color: var(--muted); cursor: pointer; font-size: 12px; font-weight: 550; }
  .tbtn.on { border-color: var(--warn); color: var(--warn); background: rgba(251,191,36,0.10); }
  .tbtn.on-sh { border-color: #a78bfa; color: #c4b5fd; background: rgba(167,139,250,0.12); }

  .cell-list { flex: 1; overflow-y: auto; padding: 6px; }
  .crow { display: flex; align-items: center; gap: 6px; padding: 5px 8px; border-radius: 6px; cursor: pointer; font-size: 12px; border: 1px solid transparent; }
  .crow:hover { background: #1b2332; }
  .crow.active { background: #1d2c42; border-color: var(--accent); }
  .crow .st { font: 650 11px ui-monospace, monospace; padding: 1px 5px; border-radius: 4px; background: #101622; color: var(--muted); }
  .st-H3 { color: #fb7185 !important; } .st-H2 { color: #fbbf24 !important; } .st-H1 { color: #38bdf8 !important; } .st-H0 { color: #94a3b8 !important; }
  .crow .cnt { margin-left: auto; font: 600 11px ui-monospace, monospace; color: var(--muted); }
  .crow.done .cnt { color: var(--ok); }
  .filter-row { display: flex; gap: 4px; margin-bottom: 6px; }
  .fbtn { flex: 1; padding: 3px 0; font-size: 11px; border-radius: 5px; border: 1px solid var(--border); background: #0f141e; color: var(--muted); cursor: pointer; }
  .fbtn.active { color: var(--text); border-color: var(--accent); background: #1a273b; }

  .stage-wrap { flex: 1; display: flex; flex-direction: column; min-width: 0; background: #070a0f; }
  .toolbar { display: flex; align-items: center; gap: 8px; padding: 7px 12px; background: var(--panel); border-bottom: 1px solid var(--border); flex-wrap: wrap; }
  .btn { padding: 5px 11px; border-radius: 6px; border: 1px solid var(--border); background: #1a2332; color: var(--text); cursor: pointer; font-size: 12px; font-weight: 600; }
  .btn:hover { background: #233046; }
  .btn.ok { background: #10b981; border-color: #34d399; color: #041d15; }
  .btn.ok:hover { background: #34d399; }
  .btn.warn { background: rgba(251,191,36,0.16); border-color: var(--warn); color: #fde68a; }
  .btn:disabled { opacity: 0.4; cursor: not-allowed; }
  .canvas-area { flex: 1; position: relative; overflow: hidden; display: flex; align-items: center; justify-content: center; user-select: none; }
  canvas { box-shadow: 0 0 0 1px #243044; }
  #cv { cursor: crosshair; }
  .hud { position: absolute; bottom: 10px; left: 12px; background: rgba(12,16,23,0.9); border: 1px solid var(--border); border-radius: 7px; padding: 6px 10px; font-size: 12px; color: var(--muted); pointer-events: none; }
  .hud b { color: var(--text); }
  .banner { position: absolute; top: 10px; left: 50%; transform: translateX(-50%); background: rgba(251,191,36,0.16); border: 1px solid var(--warn); color: #fde68a; border-radius: 6px; padding: 4px 10px; font-size: 12px; display: none; pointer-events: none; }
  .toast { position: fixed; bottom: 16px; right: 16px; background: #1e293b; border: 1px solid var(--accent); color: var(--text); padding: 7px 12px; border-radius: 7px; font-size: 12px; opacity: 0; transition: opacity .2s; pointer-events: none; z-index: 99; }
  .toast.show { opacity: 1; }

  /* Adjudication panel */
  .adj-actions { display: flex; flex-direction: column; gap: 6px; }
  .abtn { display: flex; align-items: center; gap: 8px; padding: 8px 10px; border-radius: 7px; border: 1px solid var(--border); background: #111620; color: var(--text); cursor: pointer; font-size: 12.5px; text-align: left; }
  .abtn:hover { background: #1b2638; border-color: var(--accent); }
  .abtn.sel { border-color: var(--ok); background: rgba(52,211,153,0.14); }
  .abtn small { display: block; color: var(--muted); font-size: 11px; }

  /* Stats dashboard */
  #view-stats { flex: 1; overflow-y: auto; padding: 18px 24px; }
  .grid2 { display: grid; grid-template-columns: repeat(auto-fit, minmax(460px, 1fr)); gap: 16px; margin-bottom: 16px; }
  .card { background: var(--panel); border: 1px solid var(--border); border-radius: 10px; padding: 14px 16px; }
  .card h3 { margin: 0 0 10px; font-size: 13px; font-weight: 650; display: flex; align-items: center; gap: 8px; }
  table { width: 100%; border-collapse: collapse; font-size: 12px; }
  th, td { text-align: right; padding: 6px 8px; border-bottom: 1px solid #1e2736; }
  th:first-child, td:first-child { text-align: left; }
  th { color: var(--muted); font-weight: 600; font-size: 11px; text-transform: uppercase; letter-spacing: 0.04em; }
  .num-accent { color: var(--accent); font-weight: 650; }
  .num-ok { color: var(--ok); font-weight: 650; }
  .num-warn { color: var(--warn); font-weight: 650; }
  .warn-box { background: rgba(251,191,36,0.10); border: 1px solid var(--warn); color: #fde68a; border-radius: 8px; padding: 8px 12px; margin-bottom: 14px; font-size: 12px; }
  pre.md { background: #0a0e15; border: 1px solid var(--border); border-radius: 8px; padding: 10px 12px; font: 11.5px/1.5 ui-monospace, monospace; color: #cbd5e1; overflow-x: auto; white-space: pre; }
</style>
</head>
<body>
<header>
  <h1>Ctrl+F Helsinki · Area-Frame Audit (Native 5 cm)</h1>
  <div class="tabs">
    <button class="tab active" id="tab-annotate" onclick="setTab('annotate')">1. Annotate (5 cm)</button>
    <button class="tab" id="tab-adjudicate" onclick="setTab('adjudicate')">2. Adjudicate Disagreements</button>
    <button class="tab" id="tab-stats" onclick="setTab('stats')">3. Stats &amp; Recall</button>
  </div>
  <div class="spacer"></div>
  <div class="pill" id="hdr-save" style="color:var(--ok)">Saved ✓</div>
  <div class="pill" id="hdr-prog">Loading…</div>
</header>

<main>
  <!-- TAB 1: ANNOTATE -->
  <section id="view-annotate">
    <aside class="sidebar">
      <div class="sec">
        <h2>Click Vehicle Center (Inside Yellow Square)</h2>
        <div class="palette" id="palette"></div>
        <div class="toggles">
          <button class="tbtn" id="btn-van" onclick="toggleVan()">Van / Truck <span class="kbd">V</span></button>
          <button class="tbtn" id="btn-shadow" onclick="toggleShadow()">In Shadow <span class="kbd">S</span></button>
        </div>
      </div>
      <div class="sec" style="padding-bottom:6px">
        <h2>Blind SRS Cells (Strata Hidden)</h2>
        <div class="filter-row">
          <button class="fbtn active" data-f="primary" onclick="setFilter('primary')">Primary 60</button>
          <button class="fbtn" data-f="todo" onclick="setFilter('todo')">To Do</button>
          <button class="fbtn" data-f="done" onclick="setFilter('done')">Done</button>
          <button class="fbtn" data-f="all" onclick="setFilter('all')">All 120</button>
        </div>
      </div>
      <div class="cell-list" id="cell-list"></div>
    </aside>

    <div class="stage-wrap">
      <div class="toolbar">
        <button class="btn" onclick="stepCell(-1)">← Prev</button>
        <button class="btn" onclick="stepCell(1)">Next →</button>
        <span class="pill" id="cell-meta">—</span>
        <span class="pill" id="cell-counts">0 clicked</span>
        <div class="spacer"></div>
        <button class="btn" id="btn-src" onclick="toggleImgSrc()">Native 5cm WMS <span class="kbd">W</span></button>
        <button class="btn" id="btn-zoom" onclick="toggleZoom()">Zoom 1× <span class="kbd">Z</span></button>
        <button class="btn" id="btn-masks" onclick="toggleMasks()" disabled title="Reveals SAM2 masks AFTER cell is marked Done (locks edits)">Reveal SAM2 <span class="kbd">M</span></button>
        <button class="btn warn" id="btn-unlock" onclick="unlockCell()" style="display:none">Unlock Edit</button>
        <button class="btn" id="btn-undo" onclick="undoLast()">Undo <span class="kbd">⌫</span></button>
        <button class="btn ok" id="btn-done" onclick="markDoneAndNext()">Save &amp; Next <span class="kbd">Space</span></button>
      </div>
      <div class="canvas-area" id="canvas-area">
        <canvas id="cv" width="1200" height="1200"></canvas>
        <div class="banner" id="banner"></div>
        <div class="hud">
          Click <b>center</b> of every vehicle inside the <b>yellow 40×40 m square</b> · Right-click pin to delete · <b>W</b> = toggle 5 cm WMS vs 15 cm .cftil · <b>Z</b> = 2.2× Zoom · <b>Space</b> = Save &amp; Next
        </div>
      </div>
    </div>
  </section>

  <!-- TAB 2: ADJUDICATE DISAGREEMENTS -->
  <section id="view-adjudicate">
    <aside class="sidebar" style="width:330px">
      <div class="sec">
        <h2>Disagreement Review (~3 min total)</h2>
        <div class="pill" id="adj-prog" style="display:inline-block;margin-bottom:8px">Loading…</div>
        <div class="adj-actions" id="adj-actions"></div>
      </div>
      <div class="sec" style="padding-bottom:6px">
        <h2>Queue</h2>
        <div class="filter-row">
          <button class="fbtn active" data-af="todo" onclick="setAdjFilter('todo')">To Do</button>
          <button class="fbtn" data-af="all" onclick="setAdjFilter('all')">All</button>
          <button class="fbtn" data-af="mask" onclick="setAdjFilter('mask')">Masks</button>
          <button class="fbtn" data-af="click" onclick="setAdjFilter('click')">Clicks</button>
        </div>
      </div>
      <div class="cell-list" id="adj-list"></div>
    </aside>

    <div class="stage-wrap">
      <div class="toolbar">
        <button class="btn" onclick="stepAdj(-1)">← Prev</button>
        <button class="btn" onclick="stepAdj(1)">Next →</button>
        <span class="pill" id="adj-meta">—</span>
        <div class="spacer"></div>
        <button class="btn" id="btn-adj-src" onclick="toggleAdjSrc()">Showing: Native 5cm WMS <span class="kbd">W</span></button>
        <button class="btn" id="btn-adj-ov" onclick="toggleAdjOv()">Overlay: ON <span class="kbd">O</span></button>
      </div>
      <div class="canvas-area" id="adj-area">
        <canvas id="adj-cv" width="900" height="900"></canvas>
        <div class="hud" id="adj-hud">
          Press <b>1–6</b> to tag &amp; advance · <b>W</b> = flip Native 5 cm WMS vs 15 cm .cftil tile (spots date mismatches instantly!) · <b>O</b> = hide/show cyan polygon
        </div>
      </div>
    </div>
  </section>

  <!-- TAB 3: STATS -->
  <section id="view-stats"></section>
</main>
<div class="toast" id="toast"></div>

<script>
const COLORS = [
  { key: 'red',   label: 'Red / Orange',   hex: '#f43f5e', kbd: '1' },
  { key: 'white', label: 'White / Silver', hex: '#f8fafc', kbd: '2' },
  { key: 'black', label: 'Black / Dark',   hex: '#94a3b8', kbd: '3' },
  { key: 'blue',  label: 'Blue',           hex: '#38bdf8', kbd: '4' },
  { key: 'other', label: 'Other Color',    hex: '#a3e635', kbd: '5' },
];
const COLOR_MAP = Object.fromEntries(COLORS.map(c => [c.key, c]));

const MASK_LABELS = [
  { key: 'missed_vehicle', label: 'Missed Vehicle', desc: 'Real vehicle inside yellow box that I missed clicking', kbd: '1' },
  { key: 'date_mismatch',  label: 'Date Mismatch (WMS vs .cftil)', desc: 'Real vehicle in native 5 cm WMS, absent on 15 cm .cftil tile', kbd: '2' },
  { key: 'boundary',       label: 'Boundary Straddler', desc: 'Real vehicle whose center is actually outside the yellow line', kbd: '3' },
  { key: 'dup_part',       label: 'Duplicate / Part Mask', desc: 'Second mask or windscreen-only mask on an already-clicked car', kbd: '4' },
  { key: 'shadow',         label: 'Cast Shadow', desc: 'Dark truck / car / building shadow boxed as a vehicle', kbd: '5' },
  { key: 'non_vehicle',    label: 'Non-Vehicle', desc: 'Carport roof, dumpster, trailer, stall marking, etc.', kbd: '6' },
];
const CLICK_LABELS = [
  { key: 'sam2_miss_sun',    label: 'True SAM2 Miss (Sunlit)', desc: 'Clearly visible sunlit vehicle with no SAM2 mask', kbd: '1' },
  { key: 'sam2_miss_shadow', label: 'True SAM2 Miss (Shadow)', desc: 'Vehicle in shadow with no SAM2 mask', kbd: '2' },
  { key: 'sam2_merged',      label: 'Merged / Oversized Mask', desc: 'SAM2 merged vehicle with neighbor or shadow', kbd: '3' },
  { key: 'not_veh_or_date',  label: 'Date Mismatch / Non-Vehicle', desc: 'Only on .cftil (not WMS) or not actually a vehicle', kbd: '4' },
];

const LS_KEY = 'ctrlf_area_frame_gt_v1';
let manifest = null;
let gt = { cells: {} };
let filteredCells = [];
let filterMode = 'primary';
let curIdx = 0;
let activeColor = 'white';
let vanMode = false;
let shadowMode = false;
let showMasks = false;
let imgSrc = 'wms'; // 'wms' (native 5cm) or 'cftil' (15cm)
let cellUnlocked = false;
let zoom = 1, panX = 0, panY = 0;
let dragging = false, dragStart = null, didDrag = false;
let curImg = null, curImgKey = null;
let saveQueue = Promise.resolve(), pendingSaves = 0;
let activeTab = 'annotate';

// Adjudication state
let adjAll = [];
let adjFiltered = [];
let adjFilter = 'todo';
let adjIdx = 0;
let adjSrc = 'wms';
let adjShowOv = true;
let adjImgCache = {};

const cv = document.getElementById('cv');
const ctx = cv.getContext('2d');
const adjCv = document.getElementById('adj-cv');
const adjCtx = adjCv.getContext('2d');

function toast(msg) {
  const el = document.getElementById('toast');
  el.textContent = msg;
  el.classList.add('show');
  clearTimeout(el._t);
  el._t = setTimeout(() => el.classList.remove('show'), 1800);
}
function setSaveBadge(state, text) {
  const el = document.getElementById('hdr-save');
  el.textContent = text;
  el.style.color = state === 'ok' ? 'var(--ok)' : state === 'err' ? 'var(--bad)' : 'var(--warn)';
}
function mirrorLocal() {
  try { localStorage.setItem(LS_KEY, JSON.stringify(gt)); } catch (_) {}
}
function getCellGt(cellId) {
  if (!gt.cells[cellId]) gt.cells[cellId] = { done: false, points: [], note: '' };
  return gt.cells[cellId];
}
function isCellLocked(cellId) {
  const g = getCellGt(cellId);
  return !!(g.revealed && !cellUnlocked);
}

function persistCell(cellId) {
  const snap = JSON.parse(JSON.stringify(getCellGt(cellId)));
  mirrorLocal();
  pendingSaves += 1;
  setSaveBadge('saving', 'Saving…');
  saveQueue = saveQueue.then(async () => {
    try {
      const res = await fetch('/api/save_cell', {
        method: 'POST', cache: 'no-store', keepalive: true,
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ cell_id: cellId, data: snap }),
      });
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      pendingSaves = Math.max(0, pendingSaves - 1);
      if (pendingSaves === 0) setSaveBadge('ok', 'Saved ✓');
    } catch (err) {
      pendingSaves = Math.max(0, pendingSaves - 1);
      setSaveBadge('err', '⚠ Disk save failed');
      toast('Disk save failed — kept in browser storage');
    }
  });
  return saveQueue;
}

function buildPalette() {
  const wrap = document.getElementById('palette');
  wrap.innerHTML = '';
  for (const c of COLORS) {
    const b = document.createElement('button');
    b.className = 'cbtn' + (activeColor === c.key ? ' active' : '');
    b.innerHTML = `<span class="dot" style="background:${c.hex}"></span><span>${c.label}</span><span class="kbd">${c.kbd}</span>`;
    b.onclick = () => { activeColor = c.key; buildPalette(); };
    wrap.appendChild(b);
  }
}
function toggleVan() { vanMode = !vanMode; document.getElementById('btn-van').classList.toggle('on', vanMode); }
function toggleShadow() { shadowMode = !shadowMode; document.getElementById('btn-shadow').classList.toggle('on-sh', shadowMode); }

function setTab(t) {
  activeTab = t;
  ['annotate', 'adjudicate', 'stats'].forEach(k => {
    document.getElementById('tab-' + k).classList.toggle('active', t === k);
    document.getElementById('view-' + k).style.display = t === k ? (k === 'stats' ? 'block' : 'flex') : 'none';
  });
  if (t === 'stats') loadStats();
  else if (t === 'adjudicate') loadAdjudication();
  else fitCanvas();
}

function setFilter(f) {
  filterMode = f;
  document.querySelectorAll('[data-f]').forEach(b => b.classList.toggle('active', b.dataset.f === f));
  rebuildList(filteredCells[curIdx]?.cell_id);
}

function rebuildList(keepCellId) {
  const all = manifest.cells;
  filteredCells = all.filter(c => {
    const isDone = !!gt.cells[c.cell_id]?.done;
    if (filterMode === 'primary') return c.primary_order !== null;
    if (filterMode === 'todo') return c.primary_order !== null && !isDone;
    if (filterMode === 'done') return isDone;
    return true;
  });
  if (!filteredCells.length) filteredCells = all.slice(0, 60);
  if (keepCellId) {
    const idx = filteredCells.findIndex(c => c.cell_id === keepCellId);
    curIdx = idx >= 0 ? idx : 0;
  } else {
    const firstTodo = filteredCells.findIndex(c => !gt.cells[c.cell_id]?.done);
    curIdx = firstTodo >= 0 ? firstTodo : 0;
  }
  renderList();
  loadCurrentCell();
}

function renderList() {
  const el = document.getElementById('cell-list');
  el.innerHTML = '';
  const donePrimary = manifest.cells.filter(c => c.primary_order !== null && gt.cells[c.cell_id]?.done).length;
  const doneAll = manifest.cells.filter(c => gt.cells[c.cell_id]?.done).length;
  document.getElementById('hdr-prog').innerHTML = `Primary: <b>${donePrimary}/60</b> · Done: <b>${doneAll}</b>`;

  filteredCells.forEach((c, i) => {
    const g = gt.cells[c.cell_id];
    const row = document.createElement('div');
    row.className = 'crow' + (i === curIdx ? ' active' : '') + (g?.done ? ' done' : '');
    const ord = c.primary_order !== null ? `#${c.primary_order + 1}` : `R${c.stratum_seq + 1}`;
    const nPts = g?.points?.length ?? 0;
    const tag = g?.done ? `✓ ${nPts}` : (nPts ? `${nPts}…` : '—');
    // Strict blindness: hide stratum label while cell is not yet Done!
    const stBadge = g?.done ? `<span class="st st-${c.stratum}">${c.stratum}</span>` : `<span class="st">?</span>`;
    const srcTag = c.wms_source === 'vantaa_2023' ? 'VAN23' : 'HEL26';
    row.innerHTML = `${stBadge}<span>${ord}</span><span style="color:var(--muted);font-size:11px">${srcTag}</span><span class="cnt">${tag}</span>`;
    row.onclick = () => { curIdx = i; renderList(); loadCurrentCell(); };
    el.appendChild(row);
    if (i === curIdx) row.scrollIntoView({ block: 'nearest' });
  });
}

function updateLockUI(cellId) {
  const locked = isCellLocked(cellId);
  document.getElementById('btn-unlock').style.display = locked ? 'inline-block' : 'none';
  document.getElementById('btn-undo').disabled = locked;
}

function loadCurrentCell() {
  const cell = filteredCells[curIdx];
  if (!cell) return;
  const g = getCellGt(cell.cell_id);
  showMasks = false;
  cellUnlocked = false;
  zoom = 1; panX = 0; panY = 0;
  document.getElementById('btn-zoom').innerHTML = 'Zoom 1× <span class="kbd">Z</span>';
  const mbtn = document.getElementById('btn-masks');
  mbtn.disabled = !g.done;
  mbtn.innerHTML = 'Reveal SAM2 <span class="kbd">M</span>';
  document.getElementById('btn-src').innerHTML = (imgSrc === 'wms' ? 'Native 5cm WMS' : '15cm .cftil') + ' <span class="kbd">W</span>';
  updateLockUI(cell.cell_id);

  const ord = cell.primary_order !== null ? `Cell #${cell.primary_order + 1}/60` : `Reserve #${cell.stratum_seq + 1}`;
  const stTxt = g.done ? ` · ${cell.stratum}` : ' · [stratum hidden]';
  const srcTxt = cell.wms_source === 'vantaa_2023' ? 'Vantaa 2023 (5 cm)' : 'Helsinki 2026 (5 cm)';
  document.getElementById('cell-meta').innerHTML =
    `<b>${ord}</b>${stTxt} · ${srcTxt} · ${cell.center_wgs[1].toFixed(4)}°N, ${cell.center_wgs[0].toFixed(4)}°E`;

  const ban = document.getElementById('banner');
  if (isCellLocked(cell.cell_id)) {
    ban.textContent = '🔒 Cell locked (SAM2 was revealed). Click "Unlock Edit" if you intentionally want to modify (logged).';
    ban.style.display = 'block';
  } else if (cell.is_border_cell) {
    ban.textContent = 'Border cell: only count vehicles inside BOTH the yellow square AND the red border line.';
    ban.style.display = 'block';
  } else {
    ban.style.display = 'none';
  }

  updateCountsPill();
  const key = `${cell.cell_id}:${imgSrc}`;
  curImgKey = key;
  const img = new Image();
  img.onload = () => { if (curImgKey === key) { curImg = img; draw(); } };
  img.src = `/api/cell_img?id=${encodeURIComponent(cell.cell_id)}&src=${imgSrc}`;

  const nextIds = [1, 2, 3].map(k => filteredCells[curIdx + k]?.cell_id).filter(Boolean);
  if (nextIds.length) fetch(`/api/prewarm?ids=${nextIds.join(',')}`).catch(() => {});
  fitCanvas();
}

function updateCountsPill() {
  const cell = filteredCells[curIdx];
  if (!cell) return;
  const pts = getCellGt(cell.cell_id).points;
  const byC = {};
  for (const p of pts) byC[p.color] = (byC[p.color] || 0) + 1;
  const vans = pts.filter(p => p.vehicle === 'van').length;
  const bits = COLORS.filter(c => byC[c.key]).map(c => `${c.key}:${byC[c.key]}`);
  if (vans) bits.push(`van:${vans}`);
  document.getElementById('cell-counts').innerHTML = `<b>${pts.length}</b> vehicle${pts.length === 1 ? '' : 's'}${bits.length ? ' (' + bits.join(', ') + ')' : ''}`;
}

function fitCanvas() {
  const area = document.getElementById('canvas-area');
  const s = Math.max(300, Math.min(area.clientWidth - 20, area.clientHeight - 20));
  cv.style.width = s + 'px';
  cv.style.height = s + 'px';
  draw();
}
window.addEventListener('resize', () => { if (activeTab === 'annotate') fitCanvas(); else if (activeTab === 'adjudicate') fitAdjCanvas(); });

function tm35ToPx(cell, x, y) {
  const m = manifest.margin_m;
  return [(x - (cell.tm35[0] - m)) * 20.0, ((cell.tm35[3] + m) - y) * 20.0];
}
function pxToTm35(cell, px, py) {
  const m = manifest.margin_m;
  return [(cell.tm35[0] - m) + px / 20.0, (cell.tm35[3] + m) - py / 20.0];
}

function draw() {
  const cell = filteredCells[curIdx];
  if (!cell) return;
  ctx.save();
  ctx.fillStyle = '#0c1017';
  ctx.fillRect(0, 0, 1200, 1200);
  ctx.translate(600 + panX, 600 + panY);
  ctx.scale(zoom, zoom);
  ctx.translate(-600, -600);

  if (curImg) ctx.drawImage(curImg, 0, 0, 1200, 1200);

  ctx.fillStyle = 'rgba(0,0,0,0.34)';
  ctx.fillRect(0, 0, 1200, 200); ctx.fillRect(0, 1000, 1200, 200);
  ctx.fillRect(0, 200, 200, 800); ctx.fillRect(1000, 200, 200, 800);

  ctx.strokeStyle = '#facc15';
  ctx.lineWidth = 2.5 / zoom;
  ctx.setLineDash([12 / zoom, 6 / zoom]);
  ctx.strokeRect(200, 200, 800, 800);
  ctx.setLineDash([]);

  ctx.strokeStyle = 'rgba(250,204,21,0.20)';
  ctx.lineWidth = 1.2 / zoom;
  ctx.beginPath();
  ctx.moveTo(600, 200); ctx.lineTo(600, 1000);
  ctx.moveTo(200, 600); ctx.lineTo(1000, 600);
  ctx.stroke();

  if (showMasks && getCellGt(cell.cell_id).done) {
    for (const o of cell.sam2_objects) {
      if (o.area < 2.5 || o.area > 60) continue;
      ctx.beginPath();
      o.poly.forEach(([ox, oy], i) => {
        const [px, py] = tm35ToPx(cell, ox, oy);
        if (i === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
      });
      ctx.closePath();
      const isCar = o.s2_fg[0] >= 0.30 || o.s1_car >= 0.50;
      ctx.strokeStyle = isCar ? 'rgba(0, 238, 255, 0.95)' : 'rgba(148, 163, 184, 0.50)';
      ctx.lineWidth = (isCar ? 2.4 : 1.3) / zoom;
      ctx.stroke();
    }
  }

  const pts = getCellGt(cell.cell_id).points;
  for (const p of pts) {
    const [px, py] = tm35ToPx(cell, p.x, p.y);
    const hex = COLOR_MAP[p.color]?.hex || '#ffffff';
    const r = 8.0 / zoom;
    ctx.beginPath();
    if (p.vehicle === 'van') ctx.rect(px - r, py - r, r * 2, r * 2);
    else ctx.arc(px, py, r, 0, Math.PI * 2);
    ctx.fillStyle = hex; ctx.fill();
    ctx.lineWidth = 2.4 / zoom;
    ctx.strokeStyle = p.shadow ? '#a855f7' : '#090d14';
    ctx.stroke();
  }
  ctx.restore();
}

function eventToImgPx(e) {
  const rect = cv.getBoundingClientRect();
  const cx = (e.clientX - rect.left) * (1200 / rect.width);
  const cy = (e.clientY - rect.top) * (1200 / rect.height);
  return [(cx - 600 - panX) / zoom + 600, (cy - 600 - panY) / zoom + 600];
}
cv.addEventListener('mousedown', (e) => {
  if (e.button === 0 && zoom > 1) { dragging = true; didDrag = false; dragStart = { x: e.clientX, y: e.clientY, px: panX, py: panY }; }
});
window.addEventListener('mousemove', (e) => {
  if (!dragging) return;
  const rect = cv.getBoundingClientRect();
  const dx = (e.clientX - dragStart.x) * (1200 / rect.width);
  const dy = (e.clientY - dragStart.y) * (1200 / rect.height);
  if (Math.hypot(dx, dy) > 5) didDrag = true;
  panX = Math.max(-600 * (zoom - 1), Math.min(600 * (zoom - 1), dragStart.px + dx));
  panY = Math.max(-600 * (zoom - 1), Math.min(600 * (zoom - 1), dragStart.py + dy));
  draw();
});
window.addEventListener('mouseup', () => { dragging = false; });

cv.addEventListener('click', (e) => {
  if (didDrag) { didDrag = false; return; }
  const cell = filteredCells[curIdx];
  if (!cell) return;
  if (isCellLocked(cell.cell_id)) { toast('Cell locked after SAM2 reveal — click Unlock Edit to modify'); return; }
  const [ix, iy] = eventToImgPx(e);
  if (ix < 200 || ix >= 1000 || iy < 200 || iy >= 1000) { toast('Outside yellow 40×40 m square'); return; }
  const [tx, ty] = pxToTm35(cell, ix, iy);
  const g = getCellGt(cell.cell_id);
  if (g.revealed) g.edited_after_reveal = true;
  g.points.push({ x: Number(tx.toFixed(2)), y: Number(ty.toFixed(2)), color: activeColor, vehicle: vanMode ? 'van' : 'car', shadow: shadowMode });
  updateCountsPill(); renderList(); draw(); persistCell(cell.cell_id);
});

cv.addEventListener('contextmenu', (e) => {
  e.preventDefault();
  const cell = filteredCells[curIdx];
  if (!cell || isCellLocked(cell.cell_id)) return;
  const [ix, iy] = eventToImgPx(e);
  const g = getCellGt(cell.cell_id);
  let bestI = -1, bestD = 24 / zoom;
  g.points.forEach((p, idx) => {
    const [px, py] = tm35ToPx(cell, p.x, p.y);
    const d = Math.hypot(px - ix, py - iy);
    if (d < bestD) { bestD = d; bestI = idx; }
  });
  if (bestI >= 0) {
    if (g.revealed) g.edited_after_reveal = true;
    g.points.splice(bestI, 1);
    updateCountsPill(); renderList(); draw(); persistCell(cell.cell_id);
  }
});

function toggleImgSrc() {
  imgSrc = imgSrc === 'wms' ? 'cftil' : 'wms';
  loadCurrentCell();
}
function toggleZoom() {
  zoom = zoom === 1 ? 2.2 : 1; panX = 0; panY = 0;
  document.getElementById('btn-zoom').innerHTML = `Zoom ${zoom === 1 ? '1×' : '2.2×'} <span class="kbd">Z</span>`;
  draw();
}
function toggleMasks() {
  const cell = filteredCells[curIdx];
  if (!cell || !getCellGt(cell.cell_id).done) return;
  const g = getCellGt(cell.cell_id);
  showMasks = !showMasks;
  if (showMasks && !g.revealed) {
    g.revealed = true;
    persistCell(cell.cell_id);
    updateLockUI(cell.cell_id);
  }
  document.getElementById('btn-masks').innerHTML = (showMasks ? 'Hide SAM2' : 'Reveal SAM2') + ' <span class="kbd">M</span>';
  draw();
}
function unlockCell() {
  const cell = filteredCells[curIdx];
  if (!cell) return;
  cellUnlocked = true;
  updateLockUI(cell.cell_id);
  document.getElementById('banner').style.display = 'none';
  toast('Unlocked (edits after reveal are logged)');
}
function undoLast() {
  const cell = filteredCells[curIdx];
  if (!cell || isCellLocked(cell.cell_id)) return;
  const g = getCellGt(cell.cell_id);
  if (g.points.length) {
    if (g.revealed) g.edited_after_reveal = true;
    g.points.pop(); updateCountsPill(); renderList(); draw(); persistCell(cell.cell_id);
  }
}
async function markDoneAndNext() {
  const cell = filteredCells[curIdx];
  if (!cell) return;
  const g = getCellGt(cell.cell_id);
  g.done = true;
  await persistCell(cell.cell_id);
  toast(`Saved (${g.points.length} vehicles)`);
  if (curIdx + 1 < filteredCells.length) { curIdx += 1; renderList(); loadCurrentCell(); }
  else { renderList(); draw(); }
}
function stepCell(delta) {
  const nxt = curIdx + delta;
  if (nxt >= 0 && nxt < filteredCells.length) { curIdx = nxt; renderList(); loadCurrentCell(); }
}

// --- TAB 2: ADJUDICATION ---
async function loadAdjudication() {
  const res = await fetch(`/api/adj_queue?t=${Date.now()}`, { cache: 'no-store' });
  adjAll = await res.json();
  rebuildAdjList();
}
function setAdjFilter(f) {
  adjFilter = f;
  document.querySelectorAll('[data-af]').forEach(b => b.classList.toggle('active', b.dataset.af === f));
  rebuildAdjList();
}
function rebuildAdjList(keepKey) {
  adjFiltered = adjAll.filter(it => {
    if (adjFilter === 'todo') return !it.label;
    if (adjFilter === 'mask') return it.kind === 'mask';
    if (adjFilter === 'click') return it.kind === 'click';
    return true;
  });
  if (!adjFiltered.length) adjFiltered = adjAll;
  if (keepKey) {
    const idx = adjFiltered.findIndex(x => x.key === keepKey);
    adjIdx = idx >= 0 ? idx : 0;
  } else {
    adjIdx = 0;
  }
  renderAdjList();
  renderAdjItem();
}
function renderAdjList() {
  const doneN = adjAll.filter(x => !!x.label).length;
  document.getElementById('adj-prog').innerHTML = `Adjudicated: <b>${doneN}/${adjAll.length}</b>`;
  const el = document.getElementById('adj-list');
  el.innerHTML = '';
  adjFiltered.forEach((it, i) => {
    const row = document.createElement('div');
    row.className = 'crow' + (i === adjIdx ? ' active' : '') + (it.label ? ' done' : '');
    const kindTag = it.kind === 'mask' ? `MASK ${Math.round(it.s2_fg_car * 100)}%` : `CLICK ${it.color}`;
    row.innerHTML = `<span class="st st-${it.stratum}">${it.stratum}</span><span>${kindTag}</span><span class="cnt">${it.label ? '✓ ' + it.label.slice(0, 9) : '—'}</span>`;
    row.onclick = () => { adjIdx = i; renderAdjList(); renderAdjItem(); };
    el.appendChild(row);
    if (i === adjIdx) row.scrollIntoView({ block: 'nearest' });
  });
}
function fitAdjCanvas() {
  const area = document.getElementById('adj-area');
  const s = Math.max(300, Math.min(area.clientWidth - 24, area.clientHeight - 24));
  adjCv.style.width = s + 'px';
  adjCv.style.height = s + 'px';
}
function getAdjImg(cellId, src, cb) {
  const k = `${cellId}:${src}`;
  if (adjImgCache[k]?.complete) { cb(adjImgCache[k]); return; }
  const im = new Image();
  adjImgCache[k] = im;
  im.onload = () => cb(im);
  im.src = `/api/cell_img?id=${encodeURIComponent(cellId)}&src=${src}`;
}
function renderAdjItem() {
  const it = adjFiltered[adjIdx];
  const actWrap = document.getElementById('adj-actions');
  if (!it) {
    actWrap.innerHTML = '<div style="color:var(--ok)">All disagreements adjudicated! Check Tab 3 for results.</div>';
    return;
  }
  const labels = it.kind === 'mask' ? MASK_LABELS : CLICK_LABELS;
  actWrap.innerHTML = '';
  for (const lb of labels) {
    const b = document.createElement('button');
    b.className = 'abtn' + (it.label === lb.key ? ' sel' : '');
    b.innerHTML = `<div style="flex:1"><b>${lb.label}</b><small>${lb.desc}</small></div><span class="kbd">${lb.kbd}</span>`;
    b.onclick = () => saveAdjLabel(lb.key);
    actWrap.appendChild(b);
  }
  document.getElementById('btn-adj-src').innerHTML = `Showing: ${adjSrc === 'wms' ? 'Native 5cm WMS' : '15cm .cftil'} <span class="kbd">W</span>`;
  document.getElementById('btn-adj-ov').innerHTML = `Overlay: ${adjShowOv ? 'ON' : 'OFF'} <span class="kbd">O</span>`;
  const detail = it.kind === 'mask'
    ? `<b>UNMATCHED MASK</b> · ${it.stratum} · ${it.wms_source} · area=${it.area}m² · s2_fg=${Math.round(it.s2_fg_car*100)}% · s2_ctx=${Math.round(it.s2_ctx_car*100)}%`
    : `<b>UNMATCHED CLICK</b> · ${it.stratum} · ${it.wms_source} · color=${it.color} · ${it.vehicle}${it.shadow ? ' · shadow' : ''}`;
  document.getElementById('adj-meta').innerHTML = detail;
  fitAdjCanvas();

  const cell = manifest.cells.find(c => c.cell_id === it.cell_id);
  getAdjImg(it.cell_id, adjSrc, (im) => {
    if (adjFiltered[adjIdx]?.key !== it.key) return;
    // Zoomed 20m x 20m crop (= 400x400 px of 1200x1200) centered on (it.cx, it.cy)
    const [pcx, pcy] = tm35ToPx(cell, it.cx, it.cy);
    const half = 200; // 10 m radius -> 20x20 m zoomed view
    const sx = Math.max(0, Math.min(1200 - 2 * half, pcx - half));
    const sy = Math.max(0, Math.min(1200 - 2 * half, pcy - half));
    const scale = 900 / (2 * half);

    adjCtx.clearRect(0, 0, 900, 900);
    adjCtx.drawImage(im, sx, sy, 2 * half, 2 * half, 0, 0, 900, 900);

    const mapPt = (x, y) => {
      const [px, py] = tm35ToPx(cell, x, y);
      return [(px - sx) * scale, (py - sy) * scale];
    };

    // Draw yellow 40x40 m cell border
    adjCtx.strokeStyle = '#facc15';
    adjCtx.lineWidth = 3;
    adjCtx.setLineDash([12, 6]);
    adjCtx.strokeRect((200 - sx) * scale, (200 - sy) * scale, 800 * scale, 800 * scale);
    adjCtx.setLineDash([]);

    if (adjShowOv) {
      // Draw nearby human clicks in this cell
      const pts = gt.cells[it.cell_id]?.points || [];
      for (const p of pts) {
        const [x, y] = mapPt(p.x, p.y);
        adjCtx.beginPath();
        adjCtx.arc(x, y, 7, 0, Math.PI * 2);
        adjCtx.fillStyle = COLOR_MAP[p.color]?.hex || '#fff';
        adjCtx.fill();
        adjCtx.lineWidth = 2.5; adjCtx.strokeStyle = '#000'; adjCtx.stroke();
      }
      // Draw target mask OR all nearby SAM2 masks for unmatched click
      if (it.kind === 'mask' && it.poly) {
        adjCtx.beginPath();
        it.poly.forEach(([ox, oy], i) => {
          const [x, y] = mapPt(ox, oy);
          if (i === 0) adjCtx.moveTo(x, y); else adjCtx.lineTo(x, y);
        });
        adjCtx.closePath();
        adjCtx.strokeStyle = '#00eeff';
        adjCtx.lineWidth = 3.5;
        adjCtx.stroke();
      } else {
        for (const o of cell.sam2_objects) {
          if (o.area < 2.5 || o.area > 60) continue;
          adjCtx.beginPath();
          o.poly.forEach(([ox, oy], i) => {
            const [x, y] = mapPt(ox, oy);
            if (i === 0) adjCtx.moveTo(x, y); else adjCtx.lineTo(x, y);
          });
          adjCtx.closePath();
          adjCtx.strokeStyle = 'rgba(0,238,255,0.65)';
          adjCtx.lineWidth = 2;
          adjCtx.stroke();
        }
        // Highlight target unmatched click with pulsing ring
        const [tx, ty] = mapPt(it.cx, it.cy);
        adjCtx.beginPath();
        adjCtx.arc(tx, ty, 22, 0, Math.PI * 2);
        adjCtx.strokeStyle = '#fb7185';
        adjCtx.lineWidth = 3.5;
        adjCtx.stroke();
      }
    }
  });
}
function toggleAdjSrc() { adjSrc = adjSrc === 'wms' ? 'cftil' : 'wms'; renderAdjItem(); }
function toggleAdjOv() { adjShowOv = !adjShowOv; renderAdjItem(); }
function stepAdj(d) {
  const nxt = adjIdx + d;
  if (nxt >= 0 && nxt < adjFiltered.length) { adjIdx = nxt; renderAdjList(); renderAdjItem(); }
}
async function saveAdjLabel(lbl) {
  const it = adjFiltered[adjIdx];
  if (!it) return;
  it.label = lbl;
  setSaveBadge('saving', 'Saving…');
  try {
    const res = await fetch('/api/save_adj', {
      method: 'POST', cache: 'no-store', keepalive: true,
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ key: it.key, label: lbl }),
    });
    if (!res.ok) throw new Error();
    setSaveBadge('ok', 'Saved ✓');
  } catch (_) {
    setSaveBadge('err', '⚠ Save failed');
  }
  if (adjFilter === 'todo') {
    rebuildAdjList();
  } else {
    if (adjIdx + 1 < adjFiltered.length) adjIdx += 1;
    renderAdjList(); renderAdjItem();
  }
}

window.addEventListener('keydown', (e) => {
  if (e.target.tagName === 'INPUT' || e.target.tagName === 'TEXTAREA') return;
  const k = e.key.toLowerCase();
  if (activeTab === 'annotate') {
    if (k >= '1' && k <= '5') { activeColor = COLORS[Number(k) - 1].key; buildPalette(); }
    else if (k === 'v') toggleVan();
    else if (k === 's') toggleShadow();
    else if (k === 'z') toggleZoom();
    else if (k === 'w') toggleImgSrc();
    else if (k === 'm') toggleMasks();
    else if (k === 'backspace') { e.preventDefault(); undoLast(); }
    else if (k === ' ' || k === 'enter' || k === '0') { e.preventDefault(); markDoneAndNext(); }
    else if (e.key === 'ArrowRight') stepCell(1);
    else if (e.key === 'ArrowLeft') stepCell(-1);
  } else if (activeTab === 'adjudicate') {
    const it = adjFiltered[adjIdx];
    if (k === 'w') toggleAdjSrc();
    else if (k === 'o') toggleAdjOv();
    else if (e.key === 'ArrowRight') stepAdj(1);
    else if (e.key === 'ArrowLeft') stepAdj(-1);
    else if (it) {
      const labels = it.kind === 'mask' ? MASK_LABELS : CLICK_LABELS;
      const hit = labels.find(l => l.kbd === k);
      if (hit) saveAdjLabel(hit.key);
    }
  }
});

// --- TAB 3: STATS ---
async function loadStats() {
  const res = await fetch(`/api/stats?t=${Date.now()}`, { cache: 'no-store' });
  const st = await res.json();
  const root = document.getElementById('view-stats');

  let warns = '';
  if (st.prefix_warnings.length) warns += `<div class="warn-box"><b>Sampling order note:</b><br>${st.prefix_warnings.join('<br>')}</div>`;

  const estRows = st.estimates.map(e => `
    <tr>
      <td><b>${e.label}</b></td>
      <td>${e.t_model.toLocaleString()}</td>
      <td class="num-accent">${Math.round(e.t_diff).toLocaleString()} ± ${Math.round(e.ci_diff).toLocaleString()}</td>
      <td>[${Math.round(e.lo_diff).toLocaleString()}, ${Math.round(e.hi_diff).toLocaleString()}] (df=${e.df_diff})</td>
      <td>${Math.round(e.t_ht).toLocaleString()} ± ${Math.round(e.ci_ht).toLocaleString()}</td>
      <td>${e.sample_y} / ${e.sample_yhat}</td>
    </tr>`).join('');

  const recKeys = [
    ['all', 'All Vehicles'], ['red', 'Red / Orange'], ['white', 'White / Silver'],
    ['black', 'Black / Dark'], ['blue', 'Blue'], ['other', 'Other Color'], ['van', 'Vans / Trucks'],
  ];
  const pct = (a, b) => b > 0 ? `${(100 * a / b).toFixed(1)}% (${a}/${b})` : '—';
  const recRows = recKeys.map(([k, lbl]) => {
    const r = st.recall[k];
    return `<tr>
      <td><b>${lbl}</b></td>
      <td>${r.total}</td>
      <td class="num-ok">${pct(r.sam2_veh, r.total)}</td>
      <td>${pct(r.s1_car50, r.total)}</td>
      <td>${pct(r.s2_car50, r.total)}</td>
      <td class="num-warn">${k === 'all' || k === 'other' ? '—' : pct(r.s2_color50, r.total)}</td>
      <td>${pct(r.shadow_sam2_veh, r.shadow_total)}</td>
    </tr>`;
  }).join('');

  const w = st.weighted;
  const wTxt = w.sam2_recall_pct !== null
    ? `Design-weighted SAM2 recall: <b style="color:var(--ok)">${w.sam2_recall_pct}%</b> (cluster bootstrap 95% CI [${w.sam2_recall_ci[0]}%, ${w.sam2_recall_ci[1]}%]) · Design-weighted shadow share: <b>${w.shadow_share_pct}%</b>`
    : 'Need >=2 cells per stratum for design-weighted metrics.';

  const adj = st.adjudication;
  const adjMaskStr = Object.entries(adj.masks).map(([k, v]) => `${k}: <b>${v}</b>`).join(' · ') || 'none yet';
  const adjClickStr = Object.entries(adj.clicks).map(([k, v]) => `${k}: <b>${v}</b>`).join(' · ') || 'none yet';

  root.innerHTML = `
    ${warns}
    <div class="card" style="margin-bottom:16px">
      <h3>Design-Weighted Summary &amp; Adjudication Progress</h3>
      <p style="margin:0 0 6px">${wTxt}</p>
      <p style="margin:0;color:var(--muted);font-size:12px">
        Adjudicated: <b style="color:var(--accent)">${adj.done}/${adj.total}</b> · Masks: ${adjMaskStr} · Clicks: ${adjClickStr}
      </p>
    </div>
    <div class="card" style="margin-bottom:16px">
      <h3>City-Wide Unbiased Estimates (Stratified Difference vs Direct HT vs Raw S1)</h3>
      <table>
        <tr><th>Target Class</th><th>Raw Model S1</th><th>Difference Est ± 95% t-CI</th><th>95% Interval (Welch df)</th><th>Direct HT Est</th><th>Sample (y / ŷ)</th></tr>
        ${estRows}
      </table>
    </div>
    <div class="card">
      <h3>Strict 1-to-1 Pooled SAM2 &amp; Model Recall (Un-flipped Polygons)</h3>
      <table>
        <tr><th>Class</th><th>n</th><th>SAM2 Recall</th><th>S1 Car≥50%</th><th>S2 Car≥50%</th><th>S2 Color≥50%</th><th>Shadow Recall</th></tr>
        ${recRows}
      </table>
    </div>
  `;
}

async function boot() {
  buildPalette();
  const ts = Date.now();
  const [mRes, gRes] = await Promise.all([
    fetch(`/api/manifest?t=${ts}`, { cache: 'no-store' }),
    fetch(`/api/gt?t=${ts}`, { cache: 'no-store' }),
  ]);
  manifest = await mRes.json();
  gt = await gRes.json();
  if (!gt.cells) gt.cells = {};
  mirrorLocal();
  rebuildList();
}
boot();
</script>
</body>
</html>
"""


def make_handler(state: AuditState):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            pass

        def _send(self, code: int, ctype: str, body: bytes) -> None:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            u = urlparse(self.path)
            qs = parse_qs(u.query)
            if u.path in ("/", "/index.html"):
                self._send(200, "text/html; charset=utf-8", HTML_PAGE.encode("utf-8"))
            elif u.path == "/api/manifest":
                self._send(200, "application/json", json.dumps(state.manifest).encode("utf-8"))
            elif u.path == "/api/gt":
                with state.lock:
                    body = json.dumps(state.gt).encode("utf-8")
                self._send(200, "application/json", body)
            elif u.path == "/api/adj_queue":
                body = json.dumps(state.build_adjudication_queue()).encode("utf-8")
                self._send(200, "application/json", body)
            elif u.path == "/api/stats":
                body = json.dumps(state.compute_stats()).encode("utf-8")
                self._send(200, "application/json", body)
            elif u.path == "/api/cell_img":
                cid = qs.get("id", [""])[0]
                src = qs.get("src", ["wms"])[0]
                if cid not in state.cells_by_id:
                    self._send(404, "text/plain", b"unknown cell_id")
                    return
                try:
                    png = state.render_cftil_png(cid) if src == "cftil" else state.render_wms5cm_png(cid)
                    self._send(200, "image/png", png)
                except Exception as exc:
                    self._send(500, "text/plain", str(exc).encode("utf-8"))
            elif u.path == "/api/prewarm":
                ids = [x for x in qs.get("ids", [""])[0].split(",") if x in state.cells_by_id]
                state.prewarm_cells(ids[:4])
                self._send(200, "application/json", b'{"ok":true}')
            else:
                self._send(404, "text/plain", b"not found")

        def do_POST(self) -> None:
            u = urlparse(self.path)
            ln = int(self.headers.get("Content-Length", "0"))
            payload = json.loads(self.rfile.read(ln).decode("utf-8"))
            if u.path == "/api/save_cell":
                cid = payload["cell_id"]
                if cid not in state.cells_by_id:
                    self._send(404, "text/plain", b"unknown cell_id")
                    return
                with state.lock:
                    state.gt.setdefault("cells", {})[cid] = payload["data"]
                    state.save_gt()
                self._send(200, "application/json", b'{"ok":true}')
            elif u.path == "/api/save_adj":
                key = payload["key"]
                lbl = payload["label"]
                with state.lock:
                    state.adj.setdefault("items", {})[key] = {"label": lbl}
                    state.save_adj()
                self._send(200, "application/json", b'{"ok":true}')
            else:
                self._send(404, "text/plain", b"not found")

    return Handler


def main() -> None:
    ap = argparse.ArgumentParser(description="Area-Frame 40x40 m Native 5cm Audit & Adjudication UI")
    ap.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    ap.add_argument("--gt", type=Path, default=DEFAULT_GT)
    ap.add_argument("--adj", type=Path, default=DEFAULT_ADJ)
    ap.add_argument("--tile-cache", type=Path, default=DEFAULT_TILE_CACHE)
    ap.add_argument("--wms-cache", type=Path, default=DEFAULT_WMS_CACHE)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8787)
    args = ap.parse_args()

    state = AuditState(args.manifest, args.gt, args.adj, args.tile_cache, args.wms_cache)
    srv = ThreadingHTTPServer((args.host, args.port), make_handler(state))
    print(f"Area-Frame Native 5cm Audit UI running at http://{args.host}:{args.port}/")
    srv.serve_forever()


if __name__ == "__main__":
    main()
