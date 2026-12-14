"""Build a self-hosted, Hilbert-ordered, content-deduped `.cftil` WebP map tile archive.

Fetches 2048x2048 super-tiles (8x8 = 64 tiles per WMS request) at `z_max` (default 19 = 15cm/px),
downsamples cleanly to `z_min` (default 11) in memory, deduplicates uniform sea/blank tiles, and
writes one flat `mmap`-ready `.cftil` file sorted by `(z << 48) | hilbert(1 << z, tx, ty)`.

See `specs/FORMATS.md` Section 2 for the exact binary layout.

Usage:
  .venv/bin/python -m pipeline.pack_cftil data/bundle/helsinki-2026.cftil \
      --z-min 11 --z-max 19 --quality 68 --workers 12
"""

from __future__ import annotations

import argparse
import concurrent.futures
import http.client
import io
import json
import math
import mmap
import os
import struct
import threading
import time
from pathlib import Path

try:
    import numpy as np
    from PIL import Image, ImageDraw
except ImportError:  # `--apply-patch` runs in pure stdlib on minimal VPS hosts
    np = None  # type: ignore[assignment]
    Image = None  # type: ignore[assignment]
    ImageDraw = None  # type: ignore[assignment]

MAGIC = b"CFTIL001"
VERSION = 1
HEADER_SIZE = 64
R_MERC = 20037508.342789244

_tls = threading.local()


def ll_to_tile(lon: float, lat: float, z: int) -> tuple[int, int]:
    n = 1 << z
    x = int((lon + 180.0) / 360.0 * n)
    y = int((1.0 - math.asinh(math.tan(math.radians(lat))) / math.pi) / 2.0 * n)
    return x, y


def hilbert_key(z: int, tx: int, ty: int) -> int:
    """Exact 64-bit Hilbert tile key: (z << 48) | hilbert(1 << z, tx, ty)."""
    n = 1 << z
    x, y, d = tx, ty, 0
    s = n >> 1
    while s > 0:
        rx = 1 if (x & s) else 0
        ry = 1 if (y & s) else 0
        d += s * s * ((3 * rx) ^ ry)
        if ry == 0:
            if rx == 1:
                x = (n - 1) - x
                y = (n - 1) - y
            x, y = y, x
        s >>= 1
    return (z << 48) | d


def hilbert_d2xy(z: int, d: int) -> tuple[int, int]:
    """Inverse of `hilbert_key`: decode 1D Hilbert index `d` at zoom `z` -> `(tx, ty)`."""
    n = 1 << z
    t = d
    x = y = 0
    s = 1
    while s < n:
        rx = 1 & (t >> 1)
        ry = 1 & (t ^ rx)
        if ry == 0:
            if rx == 1:
                x = (s - 1) - x
                y = (s - 1) - y
            x, y = y, x
        x += s * rx
        y += s * ry
        t >>= 2
        s <<= 1
    return x, y


def ll_to_merc(lon: float, lat: float) -> tuple[float, float]:
    mx = lon * R_MERC / 180.0
    my = math.log(math.tan((90.0 + lat) * math.pi / 360.0)) * R_MERC / math.pi
    return mx, my


def load_border_merc(path: Path) -> list[tuple[float, float]]:
    pts = json.loads(path.read_text(encoding="utf-8"))
    return [ll_to_merc(float(lo), float(la)) for lo, la in pts]


def point_in_poly(x: float, y: float, poly: list[tuple[float, float]]) -> bool:
    inside = False
    j = len(poly) - 1
    for i in range(len(poly)):
        xi, yi = poly[i]
        xj, yj = poly[j]
        if ((yi > y) != (yj > y)) and (x < (xj - xi) * (y - yi) / (yj - yi + 1e-15) + xi):
            inside = not inside
        j = i
    return inside


def rasterize_border_mask(
    poly_merc: list[tuple[float, float]], z: int, tx0: int, ty0: int, k: int = 1
) -> np.ndarray:
    """Return boolean `(k*256, k*256)` mask of pixels strictly inside `poly_merc`."""
    n = 1 << z
    span = (2.0 * R_MERC) / n
    x0 = -R_MERC + tx0 * span
    x1 = x0 + k * span
    y1 = R_MERC - ty0 * span
    y0 = y1 - k * span
    px = k * 256
    pts = [((mx - x0) / (x1 - x0) * px, (y1 - my) / (y1 - y0) * px) for mx, my in poly_merc]
    im = Image.new("L", (px, px), 0)
    ImageDraw.Draw(im).polygon(pts, fill=255)
    return np.asarray(im) >= 128


def _tile_poly_relation(
    poly_merc: list[tuple[float, float]], z: int, tx: int, ty: int
) -> str:
    """Fast classification of tile vs polygon: `'inside'`, `'outside'`, or `'straddle'`."""
    n = 1 << z
    span = (2.0 * R_MERC) / n
    x0 = -R_MERC + tx * span
    x1 = x0 + span
    y1 = R_MERC - ty * span
    y0 = y1 - span
    # Quick bbox rejection
    xs = [p[0] for p in poly_merc]
    ys = [p[1] for p in poly_merc]
    if x1 < min(xs) or x0 > max(xs) or y1 < min(ys) or y0 > max(ys):
        return "outside"
    # Sample 4 corners + center + edge midpoints
    xm, ym = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
    hits = [
        point_in_poly(px, py, poly_merc)
        for px, py in ((x0, y0), (x1, y0), (x0, y1), (x1, y1), (xm, ym), (xm, y0), (xm, y1), (x0, ym), (x1, ym))
    ]
    if all(hits):
        return "inside"
    if not any(hits):
        return "outside"
    return "straddle"


def fetch_supertile(
    layer: str,
    z: int,
    tx0: int,
    ty0: int,
    k: int = 8,
    wms_host: str = "kartta.hel.fi",
    wms_path: str = "/ws/geoserver/avoindata/wms",
) -> Image.Image | None:
    """Fetch a (k*256) x (k*256) WebMercator super-tile covering tx0..tx0+k, ty0..ty0+k."""
    n = 1 << z
    span = (2.0 * R_MERC) / n
    x0 = -R_MERC + tx0 * span
    x1 = x0 + k * span
    y1 = R_MERC - ty0 * span
    y0 = y1 - k * span
    px = k * 256
    path = (
        f"{wms_path}?service=WMS&version=1.1.1&request=GetMap"
        f"&layers={layer}&srs=EPSG:3857&bbox={x0:.2f},{y0:.2f},{x1:.2f},{y1:.2f}"
        f"&width={px}&height={px}&format=image/jpeg"
    )
    for attempt in range(6):
        ck = f"conn_{wms_host}"
        conn: http.client.HTTPSConnection | None = getattr(_tls, ck, None)
        if conn is None:
            conn = http.client.HTTPSConnection(wms_host, timeout=30)
            setattr(_tls, ck, conn)
        try:
            conn.request("GET", path, headers={"User-Agent": "ctrl-f-helsinki/1.0", "Connection": "keep-alive"})
            r = conn.getresponse()
            data = r.read()
            if r.status == 200 and len(data) > 1500:
                return Image.open(io.BytesIO(data)).convert("RGB")
            if r.status >= 500 or r.status == 429:
                time.sleep(0.8 * (attempt + 1))
                continue
            return None
        except Exception:
            try:
                conn.close()
            except Exception:
                pass
            setattr(_tls, ck, None)
            time.sleep(0.8 * (attempt + 1))
    return None


def encode_webp(im: Image.Image, quality: int) -> bytes:
    buf = io.BytesIO()
    im.save(buf, format="WEBP", quality=quality, method=4)
    return buf.getvalue()


def classify_tile(im: Image.Image) -> str:
    """Return 'blank' (uniform pure white/black outside border), 'sea' (uniform dark water), or 'land'."""
    arr = np.asarray(im.resize((32, 32), Image.BILINEAR), dtype=np.float32)
    m, s = float(arr.mean()), float(arr.std())
    if (m > 253.0 and s < 1.5) or (m < 2.0 and s < 1.5):
        return "blank"
    if s < 5.0 and float(arr[:, :, 0].mean()) < 90.0:
        return "sea"
    return "land"


def patch_archive(path: Path, layer: str, quality: int, bounds: str) -> None:
    """Surgically repair any missing super-tiles or sub-tile holes inside an existing .cftil in seconds."""
    t0 = time.perf_counter()
    mm = np.memmap(path, dtype=np.uint8, mode="r")
    magic, ver, z_min, z_max, n_tiles, dir_off, data_off, sea_ol = struct.unpack_from("<8sIIIIQQQ", mm, 0)
    assert magic == MAGIC
    dir_arr = np.ndarray((n_tiles, 2), dtype="<u8", buffer=mm, offset=int(dir_off)).copy()
    key_map: dict[int, bytes | None] = {}
    for k_u, ol_u in dir_arr:
        k_i, ol_i = int(k_u), int(ol_u)
        if ol_i == sea_ol:
            key_map[k_i] = None
        else:
            off, ln = ol_i >> 20, ol_i & 0xFFFFF
            key_map[k_i] = bytes(mm[off : off + ln])
    sea_off, sea_len = int(sea_ol >> 20), int(sea_ol & 0xFFFFF)
    sea_webp = bytes(mm[sea_off : sea_off + sea_len])
    del mm

    lon0, lat0, lon1, lat1 = [float(x) for x in bounds.split(",")]
    z_mid = z_max - 3
    tx0, ty1 = ll_to_tile(lon0, lat0, z_mid)
    tx1, ty0 = ll_to_tile(lon1, lat1, z_mid)
    present = {(x, y) for x in range(tx0 - 1, tx1 + 2) for y in range(ty0 - 1, ty1 + 2) if hilbert_key(z_mid, x, y) in key_map}

    # 1. Missing super-tiles surrounded by >=2 neighbors (catches any transient WMS drop!)
    to_fetch: set[tuple[int, int]] = set()
    for x in range(tx0, tx1 + 1):
        for y in range(ty0, ty1 + 1):
            if (x, y) not in present:
                nbrs = sum(((x + dx, y + dy) in present) for dx, dy in ((-1, 0), (1, 0), (0, -1), (0, 1)))
                if nbrs >= 2:
                    to_fetch.add((x, y))
    # 2. Interior present super-tiles missing any z_max sub-tile (e.g. bright white roof)
    for x, y in present:
        if all((x + dx, y + dy) in present for dx, dy in ((-1, 0), (1, 0), (0, -1), (0, 1))):
            for dy in range(8):
                for dx in range(8):
                    if hilbert_key(z_max, x * 8 + dx, y * 8 + dy) not in key_map:
                        to_fetch.add((x, y))
                        break
                else:
                    continue
                break

    print(f"Patching {path.name}: checking {len(to_fetch)} candidate super-tiles...", flush=True)
    added = 0
    for bx, by in sorted(to_fetch):
        im = fetch_supertile(layer, z_max, bx * 8, by * 8, k=8)
        if im is None or classify_tile(im) == "blank":
            continue
        cur = im
        for dz, side in ((0, 8), (1, 4), (2, 2), (3, 1)):
            zz = z_max - dz
            ox, oy = (bx * 8) >> dz, (by * 8) >> dz
            if dz > 0:
                cur = cur.resize((side * 256, side * 256), Image.LANCZOS)
            for r in range(side):
                for c in range(side):
                    tile = cur.crop((c * 256, r * 256, (c + 1) * 256, (r + 1) * 256))
                    tk = classify_tile(tile)
                    if tk == "blank":
                        continue
                    rk = hilbert_key(zz, ox + c, oy + r)
                    if rk not in key_map:
                        added += 1
                    key_map[rk] = None if tk == "sea" else encode_webp(tile, quality)
        present.add((bx, by))

    if added == 0:
        print(f"No missing tiles found in {path.name} (100% clean!)", flush=True)
        return

    # Rebuild overview levels (z_mid - 1 down to z_min) from all z_mid tiles so parent tiles also lose the hole!
    sea_im = Image.open(io.BytesIO(sea_webp)).convert("RGB")
    cur_map: dict[tuple[int, int], Image.Image] = {}
    for x, y in present:
        v = key_map.get(hilbert_key(z_mid, x, y))
        cur_map[(x, y)] = sea_im if v is None else Image.open(io.BytesIO(v)).convert("RGB")
    for zz in range(z_mid - 1, z_min - 1, -1):
        nxt_map: dict[tuple[int, int], Image.Image] = {}
        parents = set((tx >> 1, ty >> 1) for tx, ty in cur_map.keys())
        for px, py in parents:
            canvas = Image.new("RGB", (512, 512), (10, 14, 18))
            for r in range(2):
                for c in range(2):
                    ch = cur_map.get((px * 2 + c, py * 2 + r))
                    if ch is not None:
                        canvas.paste(ch, (c * 256, r * 256))
            small = canvas.resize((256, 256), Image.LANCZOS)
            nxt_map[(px, py)] = small
            key_map[hilbert_key(zz, px, py)] = encode_webp(small, quality)
        cur_map = nxt_map

    records = sorted(key_map.items(), key=lambda kv: kv[0])
    n_new = len(records)
    dir_offset = HEADER_SIZE
    data_offset = dir_offset + n_new * 16
    tmp_out = path.with_suffix(".cftil.tmp")
    with open(tmp_out, "wb") as fh:
        fh.write(b"\x00" * data_offset)
        s_off = fh.tell()
        fh.write(sea_webp)
        s_ol = (s_off << 20) | len(sea_webp)
        new_dir = np.empty((n_new, 2), dtype="<u8")
        for i, (rk, rv) in enumerate(records):
            new_dir[i, 0] = rk
            if rv is None:
                new_dir[i, 1] = s_ol
            else:
                off = fh.tell()
                fh.write(rv)
                new_dir[i, 1] = (off << 20) | len(rv)
        fh.seek(0)
        fh.write(struct.pack("<8sIIIIQQQ", MAGIC, ver, z_min, z_max, n_new, dir_offset, data_offset, s_ol))
        fh.seek(dir_offset)
        new_dir.tofile(fh)
    tmp_out.rename(path)
    print(f"Patched {path.name}: +{added} healed tiles ({n_new:,} total, {path.stat().st_size/1e6:.1f} MB) in {time.perf_counter()-t0:.1f}s", flush=True)


def _composite_overlap(
    old_webp: bytes,
    new_webp: bytes,
    quality: int,
    primary_mask: np.ndarray | None = None,
) -> bytes:
    """Composite overlapping primary tile (`new_webp`) over secondary (`old_webp`), clipping to
    `primary_mask` when provided and replacing any WMS black/white nodata strips cleanly with `old_webp`."""
    new_arr = np.asarray(Image.open(io.BytesIO(new_webp)).convert("RGB"))
    blk = new_arr.max(axis=2) < 12
    wht = new_arr.min(axis=2) > 244
    has_wht_stripe = bool((wht.mean(axis=1) > 0.15).any())
    has_nodata = (float(blk.mean()) >= 0.008) or has_wht_stripe
    if primary_mask is None and not has_nodata:
        return new_webp
    # Stray white+black WMS edge stripe (like Helsinki's northern raster cutoff inside Vantaa): keep clean secondary!
    if primary_mask is None and has_wht_stripe and float(blk.mean()) > 0.03:
        return old_webp
    old_arr = np.asarray(Image.open(io.BytesIO(old_webp)).convert("RGB"))
    use_old = np.zeros(new_arr.shape[:2], dtype=bool)
    if primary_mask is not None:
        use_old |= ~primary_mask
    if has_nodata:
        m = (blk | wht) if has_wht_stripe else blk
        for _ in range(4):
            p = np.pad(m, 1, mode="edge")
            m = (
                p[:-2, :-2] | p[:-2, 1:-1] | p[:-2, 2:]
                | p[1:-1, :-2] | p[1:-1, 1:-1] | p[1:-1, 2:]
                | p[2:, :-2] | p[2:, 1:-1] | p[2:, 2:]
            )
        use_old |= m
    if use_old.all():
        return old_webp
    if not use_old.any():
        return new_webp
    comp = np.where(use_old[:, :, None], old_arr, new_arr)
    return encode_webp(Image.fromarray(comp), quality)


def merge_archives(
    primary_path: Path,
    extra_paths: list[Path],
    out_path: Path,
    quality: int = 65,
    primary_border: Path | None = None,
) -> None:
    """Merge multiple .cftil archives with border-clipped & nodata-aware compositing and rebuild z11..z15."""
    t0 = time.perf_counter()
    key_map: dict[int, bytes | None] = {}
    z_min, z_max, ver = 11, 19, VERSION
    sea_webp = encode_webp(Image.new("RGB", (256, 256), (34, 48, 46)), quality)
    p_poly = load_border_merc(primary_border) if primary_border is not None else None

    # Load extras first, then primary LAST so primary (Helsinki 2026_5cm) wins strictly inside `primary_border`
    # while secondary (Vantaa 2023_5cm) stays untouched outside `primary_border` (eliminating >1 km date seams!).
    sources = list(extra_paths) + [primary_path]
    for si, p in enumerate(sources):
        is_primary = si == len(sources) - 1
        mm = np.memmap(p, dtype=np.uint8, mode="r")
        magic, ver, zmin, zmax, nt, doff, _, s_ol = struct.unpack_from("<8sIIIIQQQ", mm, 0)
        assert magic == MAGIC
        z_min, z_max = min(z_min, int(zmin)), max(z_max, int(zmax))
        dir_arr = np.ndarray((nt, 2), dtype="<u8", buffer=mm, offset=int(doff))
        ov_pairs: list[tuple[int, bytes, bytes, np.ndarray | None]] = []
        skipped_outside = 0
        for k_u, ol_u in dir_arr:
            k_i, ol_i = int(k_u), int(ol_u)
            if ol_i == s_ol:
                key_map.setdefault(k_i, None)
            else:
                off, ln = ol_i >> 20, ol_i & 0xFFFFF
                blob = bytes(mm[off : off + ln])
                prev = key_map.get(k_i)
                # Only pixel-composite overlaps at z >= 16 (z11..z15 are rebuilt cleanly from z16 below!)
                z_cur = k_i >> 48
                if prev is not None and z_cur >= 16:
                    pmask: np.ndarray | None = None
                    if is_primary and p_poly is not None:
                        tx, ty = hilbert_d2xy(z_cur, k_i & ((1 << 48) - 1))
                        rel = _tile_poly_relation(p_poly, z_cur, tx, ty)
                        if rel == "outside":
                            skipped_outside += 1
                            continue
                        if rel == "straddle":
                            pmask = rasterize_border_mask(p_poly, z_cur, tx, ty, k=1)
                    ov_pairs.append((k_i, prev, blob, pmask))
                else:
                    key_map[k_i] = blob
        del mm
        if ov_pairs:
            with concurrent.futures.ThreadPoolExecutor(max_workers=10) as ex:
                results = list(ex.map(lambda t: (t[0], _composite_overlap(t[1], t[2], quality, t[3])), ov_pairs))
            for k_i, comp_b in results:
                key_map[k_i] = comp_b
            print(
                f"  Loaded {p.name} ({nt:,} tiles, composited {len(ov_pairs):,} overlaps, "
                f"skipped {skipped_outside:,} outside border) -> merged keys={len(key_map):,}",
                flush=True,
            )
        else:
            print(f"  Loaded {p.name} ({nt:,} tiles) -> merged keys={len(key_map):,}", flush=True)

    # Rebuild z_mid-1..z_min overview pyramid seamlessly across all merged z_mid (z16) tiles!
    z_mid = z_max - 3
    sea_im = Image.open(io.BytesIO(sea_webp)).convert("RGB")
    cur_map: dict[tuple[int, int], Image.Image] = {}
    # Decode z16 tiles in the Helsinki+Vantaa range (tx: 37200..37450, ty: 18780..19000)
    for tx in range(37200, 37450):
        for ty in range(18780, 19000):
            rk = hilbert_key(z_mid, tx, ty)
            if rk in key_map:
                v = key_map[rk]
                cur_map[(tx, ty)] = sea_im if v is None else Image.open(io.BytesIO(v)).convert("RGB")
    for zz in range(z_mid - 1, z_min - 1, -1):
        nxt_map: dict[tuple[int, int], Image.Image] = {}
        parents = set((tx >> 1, ty >> 1) for tx, ty in cur_map.keys())
        for px, py in parents:
            canvas = Image.new("RGB", (512, 512), (10, 14, 18))
            for r in range(2):
                for c in range(2):
                    ch = cur_map.get((px * 2 + c, py * 2 + r))
                    if ch is not None:
                        canvas.paste(ch, (c * 256, r * 256))
            small = canvas.resize((256, 256), Image.LANCZOS)
            nxt_map[(px, py)] = small
            key_map[hilbert_key(zz, px, py)] = encode_webp(small, quality)
        cur_map = nxt_map

    records = sorted(key_map.items(), key=lambda kv: kv[0])
    n_new = len(records)
    dir_offset = HEADER_SIZE
    data_offset = dir_offset + n_new * 16
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_out = out_path.with_suffix(".cftil.tmp")
    with open(tmp_out, "wb") as fh:
        fh.write(b"\x00" * data_offset)
        s_off = fh.tell()
        fh.write(sea_webp)
        s_ol = (s_off << 20) | len(sea_webp)
        new_dir = np.empty((n_new, 2), dtype="<u8")
        for i, (rk, rv) in enumerate(records):
            new_dir[i, 0] = rk
            if rv is None:
                new_dir[i, 1] = s_ol
            else:
                off = fh.tell()
                fh.write(rv)
                new_dir[i, 1] = (off << 20) | len(rv)
        fh.seek(0)
        fh.write(struct.pack("<8sIIIIQQQ", MAGIC, ver, z_min, z_max, n_new, dir_offset, data_offset, s_ol))
        fh.seek(dir_offset)
        new_dir.tofile(fh)
    tmp_out.rename(out_path)
    print(f"Merged -> {out_path} ({out_path.stat().st_size/1e6:.1f} MB, {n_new:,} tiles) in {time.perf_counter()-t0:.1f}s", flush=True)


def build_seam_patch(
    out_patch: Path,
    primary_border: Path,
    secondary_border: Path,
    quality: int = 68,
    workers: int = 10,
    base_tile_url: str = "https://helsinki.lassetammela.fi/tile",
) -> None:
    """Build a compact `.cftil` patch healing every Vantaa tile overwritten by Helsinki 2026 WMS bleed
    (pure Vantaa tiles -> Vantaa 2023; border straddlers -> exact polygon-clipped Helsinki/Vantaa composite),
    plus cleanly downsampled `z15..z11` overview ancestors."""
    import urllib.request

    t0 = time.perf_counter()
    hel_merc = load_border_merc(primary_border)
    van_merc = load_border_merc(secondary_border)
    z_min, z_max, z_mid, k = 11, 19, 16, 8

    # 1. Probe Helsinki WMS valid-pixel footprint north of lat 60.235 to find ONLY overwritten tiles.
    x0_p, y0_p = ll_to_merc(24.828, 60.235)
    x1_p, y1_p = ll_to_merc(25.233, 60.310)
    probe_url = (
        "https://kartta.hel.fi/ws/geoserver/avoindata/wms"
        f"?service=WMS&version=1.1.1&request=GetMap&layers=Ortoilmakuva_2026_5cm"
        f"&srs=EPSG:3857&bbox={x0_p:.2f},{y0_p:.2f},{x1_p:.2f},{y1_p:.2f}"
        "&width=1024&height=512&format=image/png&transparent=true"
    )
    req = urllib.request.Request(probe_url, headers={"User-Agent": "ctrl-f-helsinki/1.0"})
    with urllib.request.urlopen(req, timeout=30) as r:
        probe_arr = np.asarray(Image.open(io.BytesIO(r.read())).convert("RGBA"))
    valid = (probe_arr[:, :, 3] > 128) & ~(
        (probe_arr[:, :, :3].min(axis=2) > 250) | (probe_arr[:, :, :3].max(axis=2) < 5)
    )

    tx0, ty1 = ll_to_tile(24.828, 60.235, z_mid)
    tx1, ty0 = ll_to_tile(25.233, 60.306, z_mid)
    n16 = 1 << z_mid
    span16 = (2.0 * R_MERC) / n16
    targets: list[tuple[int, int, str]] = []  # (tx16, ty16, 'vantaa' | 'seam')
    for ty in range(ty0, ty1 + 1):
        for tx in range(tx0, tx1 + 1):
            bx0 = -R_MERC + tx * span16
            bx1 = bx0 + span16
            by1 = R_MERC - ty * span16
            by0 = by1 - span16
            px0 = max(0, int((bx0 - x0_p) / (x1_p - x0_p) * 1024))
            px1 = min(1024, int(math.ceil((bx1 - x0_p) / (x1_p - x0_p) * 1024)))
            py0 = max(0, int((y1_p - by1) / (y1_p - y0_p) * 512))
            py1 = min(512, int(math.ceil((y1_p - by0) / (y1_p - y0_p) * 512)))
            if px1 <= px0 or py1 <= py0 or not valid[py0:py1, px0:px1].any():
                continue
            rel_v = _tile_poly_relation(van_merc, z_mid, tx, ty)
            if rel_v == "outside":
                continue
            rel_h = _tile_poly_relation(hel_merc, z_mid, tx, ty)
            if rel_h == "outside":
                targets.append((tx, ty, "vantaa"))
            elif rel_h == "straddle":
                targets.append((tx, ty, "seam"))

    n_van = sum(1 for _, _, m in targets if m == "vantaa")
    n_seam = sum(1 for _, _, m in targets if m == "seam")
    print(
        f"Building seam patch {out_patch.name}: {len(targets)} z16 super-tiles "
        f"({n_van} pure Vantaa + {n_seam} exact border composites)...",
        flush=True,
    )

    sea_im = Image.new("RGB", (256, 256), (34, 48, 46))
    sea_webp = encode_webp(sea_im, quality)
    records: list[tuple[int, bytes | None]] = []
    healed_mid: dict[tuple[int, int], Image.Image] = {}
    lock = threading.Lock()
    done_cnt = [0]

    def process_one(item: tuple[int, int, str]) -> None:
        tx16, ty16, mode = item
        tx19, ty19 = tx16 * 8, ty16 * 8
        van_im = fetch_supertile(
            "historia:orto_2023", z_max, tx19, ty19, k=k, wms_host="gis.vantaa.fi", wms_path="/geoserver/wms"
        )
        if van_im is None:
            with lock:
                done_cnt[0] += 1
            return
        if mode == "seam":
            hel_im = fetch_supertile(
                "Ortoilmakuva_2026_5cm", z_max, tx19, ty19, k=k,
                wms_host="kartta.hel.fi", wms_path="/ws/geoserver/avoindata/wms",
            )
            if hel_im is not None:
                hel_arr = np.asarray(hel_im)
                van_arr = np.asarray(van_im)
                in_hel = rasterize_border_mask(hel_merc, z_max, tx19, ty19, k=k)
                im = Image.fromarray(np.where(in_hel[:, :, None], hel_arr, van_arr))
            else:
                im = van_im
        else:
            im = van_im

        local_recs: list[tuple[int, bytes | None]] = []
        cur = im
        for dz, side in ((0, 8), (1, 4), (2, 2), (3, 1)):
            zz = z_max - dz
            ox, oy = tx19 >> dz, ty19 >> dz
            if dz > 0:
                cur = cur.resize((side * 256, side * 256), Image.LANCZOS)
            for r in range(side):
                for c in range(side):
                    tile = cur.crop((c * 256, r * 256, (c + 1) * 256, (r + 1) * 256))
                    tk = classify_tile(tile)
                    if tk == "blank":
                        continue
                    rk = hilbert_key(zz, ox + c, oy + r)
                    local_recs.append((rk, None if tk == "sea" else encode_webp(tile, quality)))
        with lock:
            records.extend(local_recs)
            healed_mid[(tx16, ty16)] = cur
            done_cnt[0] += 1
            if done_cnt[0] % 50 == 0 or done_cnt[0] == len(targets):
                el = time.perf_counter() - t0
                eta = el / done_cnt[0] * (len(targets) - done_cnt[0])
                print(f"  [{done_cnt[0]:3d}/{len(targets)}] {len(records):,} tiles | {el:.0f}s | ETA {eta:.0f}s", flush=True)

    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        list(ex.map(process_one, targets))

    # 2. Rebuild affected overview ancestors (z15..z11), fetching untouched sibling z16 tiles on demand.
    def fetch_existing_tile(zz: int, tx: int, ty: int) -> Image.Image | None:
        url = f"{base_tile_url}/{zz}/{tx}/{ty}.webp"
        try:
            r_req = urllib.request.Request(url, headers={"User-Agent": "ctrl-f-helsinki/1.0"})
            with urllib.request.urlopen(r_req, timeout=15) as resp:
                if resp.status == 200:
                    return Image.open(io.BytesIO(resp.read())).convert("RGB")
        except Exception:
            pass
        return None

    cur_dirty: dict[tuple[int, int], Image.Image] = dict(healed_mid)
    for zz in range(z_mid - 1, z_min - 1, -1):
        parents = sorted(set((tx >> 1, ty >> 1) for tx, ty in cur_dirty.keys()))
        # Pre-fetch missing untouched siblings in parallel for this level
        missing = [
            (px * 2 + c, py * 2 + r)
            for px, py in parents
            for r in range(2)
            for c in range(2)
            if (px * 2 + c, py * 2 + r) not in cur_dirty
        ]
        if missing:
            with concurrent.futures.ThreadPoolExecutor(max_workers=12) as ex:
                fetched = list(ex.map(lambda xy: (xy, fetch_existing_tile(zz + 1, xy[0], xy[1])), missing))
            for xy, im_s in fetched:
                if im_s is not None:
                    cur_dirty[xy] = im_s
        nxt_dirty: dict[tuple[int, int], Image.Image] = {}
        for px, py in parents:
            canvas = Image.new("RGB", (512, 512), (10, 14, 18))
            has_any = False
            for r in range(2):
                for c in range(2):
                    ch = cur_dirty.get((px * 2 + c, py * 2 + r))
                    if ch is not None:
                        canvas.paste(ch, (c * 256, r * 256))
                        has_any = True
            if not has_any:
                continue
            small = canvas.resize((256, 256), Image.LANCZOS)
            nxt_dirty[(px, py)] = small
            records.append((hilbert_key(zz, px, py), encode_webp(small, quality)))
        cur_dirty = nxt_dirty

    # Dedup & write compact Hilbert-sorted patch `.cftil`
    rec_map: dict[int, bytes | None] = {}
    for rk, rv in records:
        rec_map[rk] = rv
    sorted_recs = sorted(rec_map.items(), key=lambda kv: kv[0])
    n_new = len(sorted_recs)
    dir_offset = HEADER_SIZE
    data_offset = dir_offset + n_new * 16
    out_patch.parent.mkdir(parents=True, exist_ok=True)
    tmp_out = out_patch.with_suffix(".cftil.tmp")
    with open(tmp_out, "wb") as fh:
        fh.write(b"\x00" * data_offset)
        s_off = fh.tell()
        fh.write(sea_webp)
        s_ol = (s_off << 20) | len(sea_webp)
        new_dir = np.empty((n_new, 2), dtype="<u8")
        for i, (rk, rv) in enumerate(sorted_recs):
            new_dir[i, 0] = rk
            if rv is None:
                new_dir[i, 1] = s_ol
            else:
                off = fh.tell()
                fh.write(rv)
                new_dir[i, 1] = (off << 20) | len(rv)
        fh.seek(0)
        fh.write(struct.pack("<8sIIIIQQQ", MAGIC, VERSION, z_min, z_max, n_new, dir_offset, data_offset, s_ol))
        fh.seek(dir_offset)
        new_dir.tofile(fh)
    tmp_out.rename(out_patch)
    print(
        f"Wrote seam patch {out_patch} ({out_patch.stat().st_size/1e6:.1f} MB, {n_new:,} tiles) "
        f"in {time.perf_counter()-t0:.1f}s",
        flush=True,
    )


def apply_patch_streaming(base_path: Path, patch_path: Path) -> None:
    """Pure-stdlib two-mmap streaming merge of a patch `.cftil` into a multi-GB `.cftil` (<30 MB peak RAM)."""
    t0 = time.perf_counter()
    with open(patch_path, "rb") as pf, open(base_path, "rb") as bf:
        pm = mmap.mmap(pf.fileno(), 0, access=mmap.ACCESS_READ)
        bm = mmap.mmap(bf.fileno(), 0, access=mmap.ACCESS_READ)
        p_magic, _, pz_min, pz_max, p_n, p_doff, _, p_sea_ol = struct.unpack_from("<8sIIIIQQQ", pm, 0)
        b_magic, ver, bz_min, bz_max, b_n, b_doff, _, b_sea_ol = struct.unpack_from("<8sIIIIQQQ", bm, 0)
        assert p_magic == MAGIC, "bad patch magic"
        assert b_magic == MAGIC, "bad base magic"
        sea_off, sea_len = b_sea_ol >> 20, b_sea_ol & 0xFFFFF
        sea_webp = bm[sea_off : sea_off + sea_len]

        # Pass 1: count exact merged tile total so we know exact data_offset up front.
        bi = pi = n_out = replaced = inserted = 0
        while bi < b_n and pi < p_n:
            bk = struct.unpack_from("<Q", bm, b_doff + bi * 16)[0]
            pk = struct.unpack_from("<Q", pm, p_doff + pi * 16)[0]
            if bk < pk:
                bi += 1
            elif bk == pk:
                bi += 1
                pi += 1
                replaced += 1
            else:
                pi += 1
                inserted += 1
            n_out += 1
        n_out += (b_n - bi) + (p_n - pi)
        inserted += p_n - pi

        dir_offset = HEADER_SIZE
        data_offset = dir_offset + n_out * 16
        tmp_out = base_path.with_suffix(".cftil.tmp")
        dir_buf = bytearray(n_out * 16)

        with open(tmp_out, "wb", buffering=4 * 1024 * 1024) as out_f:
            out_f.write(b"\x00" * data_offset)
            s_off = out_f.tell()
            out_f.write(sea_webp)
            new_sea_ol = (s_off << 20) | len(sea_webp)

            bi = pi = oi = 0
            while bi < b_n or pi < p_n:
                use_patch = False
                if pi < p_n and bi < b_n:
                    bk, b_ol = struct.unpack_from("<2Q", bm, b_doff + bi * 16)
                    pk, p_ol = struct.unpack_from("<2Q", pm, p_doff + pi * 16)
                    if pk < bk:
                        use_patch = True
                    elif pk == bk:
                        use_patch = True
                        bi += 1
                elif pi < p_n:
                    pk, p_ol = struct.unpack_from("<2Q", pm, p_doff + pi * 16)
                    use_patch = True
                else:
                    bk, b_ol = struct.unpack_from("<2Q", bm, b_doff + bi * 16)

                if use_patch:
                    rk = pk
                    pi += 1
                    if p_ol == p_sea_ol:
                        ol = new_sea_ol
                    else:
                        poff, pln = p_ol >> 20, p_ol & 0xFFFFF
                        off = out_f.tell()
                        out_f.write(pm[poff : poff + pln])
                        ol = (off << 20) | pln
                else:
                    rk = bk
                    bi += 1
                    if b_ol == b_sea_ol:
                        ol = new_sea_ol
                    else:
                        boff, bln = b_ol >> 20, b_ol & 0xFFFFF
                        off = out_f.tell()
                        out_f.write(bm[boff : boff + bln])
                        ol = (off << 20) | bln
                struct.pack_into("<2Q", dir_buf, oi * 16, rk, ol)
                oi += 1

            out_f.seek(0)
            out_f.write(
                struct.pack(
                    "<8sIIIIQQQ",
                    MAGIC, ver, min(bz_min, pz_min), max(bz_max, pz_max), n_out, dir_offset, data_offset, new_sea_ol,
                )
            )
            out_f.seek(dir_offset)
            out_f.write(dir_buf)
        bm.close()
        pm.close()

    os.replace(tmp_out, base_path)
    print(
        f"Applied patch {patch_path.name} -> {base_path.name}: replaced={replaced:,}, inserted={inserted:,}, "
        f"total={n_out:,} ({base_path.stat().st_size/1e6:.1f} MB) in {time.perf_counter()-t0:.1f}s",
        flush=True,
    )


def main() -> None:
    ap = argparse.ArgumentParser(description="Build self-hosted Hilbert-ordered .cftil WebP tile archive")
    ap.add_argument("out_file", type=Path)
    ap.add_argument("--layer", default="Ortoilmakuva_2026_5cm")
    ap.add_argument("--wms-host", default="kartta.hel.fi")
    ap.add_argument("--wms-path", default="/ws/geoserver/avoindata/wms")
    ap.add_argument("--bounds", default="24.828,60.126,25.233,60.305", help="lon0,lat0,lon1,lat1")
    ap.add_argument("--z-min", type=int, default=11)
    ap.add_argument("--z-max", type=int, default=19)
    ap.add_argument("--quality", type=int, default=68)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--patch", action="store_true", help="Repair any missing super-tile / sub-tile holes in existing .cftil")
    ap.add_argument("--merge", nargs="+", type=Path, default=None, help="Merge [primary, extra1, ...] .cftil into out_file")
    ap.add_argument("--primary-border", type=Path, default=None, help="WGS84 border JSON clipping primary tiles during --merge or --build-seam-patch")
    ap.add_argument("--secondary-border", type=Path, default=None, help="WGS84 border JSON for secondary city during --build-seam-patch")
    ap.add_argument("--build-seam-patch", action="store_true", help="Build compact border-seam patch .cftil into out_file")
    ap.add_argument("--apply-patch", type=Path, default=None, help="Stream-merge patch .cftil into existing out_file (pure stdlib, <80 MB RAM)")
    a = ap.parse_args()

    if a.apply_patch is not None:
        apply_patch_streaming(a.out_file, a.apply_patch)
        return
    if a.build_seam_patch:
        assert a.primary_border is not None and a.secondary_border is not None, "need --primary-border and --secondary-border"
        build_seam_patch(a.out_file, a.primary_border, a.secondary_border, quality=a.quality, workers=a.workers)
        return
    if a.merge:
        merge_archives(a.merge[0], a.merge[1:], a.out_file, quality=a.quality, primary_border=a.primary_border)
        return
    if a.patch:
        patch_archive(a.out_file, a.layer, a.quality, a.bounds)
        return

    t0 = time.perf_counter()
    lon0, lat0, lon1, lat1 = [float(x) for x in a.bounds.split(",")]
    zmax = a.z_max
    k = 8  # 8x8 = 64 tiles per 2048x2048 WMS super-tile

    # Align z_max grid to k-tile super-blocks so z_max..z_max-3 come straight out of each super-tile!
    tx_min, ty_max = ll_to_tile(lon0, lat0, zmax)
    tx_max, ty_min = ll_to_tile(lon1, lat1, zmax)
    sx0 = (tx_min // k) * k
    sy0 = (ty_min // k) * k
    sx1 = ((tx_max // k) + 1) * k
    sy1 = ((ty_max // k) + 1) * k

    blocks = [(tx, ty) for ty in range(sy0, sy1, k) for tx in range(sx0, sx1, k)]
    print(f"Building {a.out_file} ({a.layer}, z={a.z_min}..{zmax}, q={a.quality}) from {len(blocks):,} 2048px super-tiles...", flush=True)

    # Shared deduplicated open-sea tile (180 bytes!)
    sea_im = Image.new("RGB", (256, 256), (34, 48, 46))
    sea_webp = encode_webp(sea_im, a.quality)

    # Store z_max tiles as (key, webp_or_None_for_sea) + accumulate z_max-3 (256px) RGB tiles for pyramid!
    z_mid = zmax - 3  # 1 super-tile = exactly ONE 256x256 tile at z_max-3!
    records: list[tuple[int, bytes | None]] = []
    mid_tiles: dict[tuple[int, int], Image.Image] = {}
    lock = threading.Lock()
    stats = {"done": 0, "land_blocks": 0, "sea_tiles": 0, "land_tiles": 0, "blank_blocks": 0}

    def handle_block(tx: int, ty: int) -> None:
        im = fetch_supertile(a.layer, zmax, tx, ty, k=k, wms_host=a.wms_host, wms_path=a.wms_path)
        if im is None:
            with lock:
                stats["done"] += 1
                stats["blank_blocks"] += 1
            return
        kind_b = classify_tile(im)
        if kind_b == "blank":
            with lock:
                stats["done"] += 1
                stats["blank_blocks"] += 1
            return

        local_recs: list[tuple[int, bytes | None]] = []
        n_land, n_sea = 0, 0

        if kind_b == "sea":
            # Entire 8x8 super-tile is uniform open sea -> deduplicate ALL 64 + 16 + 4 + 1 tiles to 180 B!
            for dz, side in ((0, 8), (1, 4), (2, 2), (3, 1)):
                zz = zmax - dz
                bx, by = tx >> dz, ty >> dz
                for r in range(side):
                    for c in range(side):
                        local_recs.append((hilbert_key(zz, bx + c, by + r), None))
                        n_sea += 1
            mid_im = sea_im
        else:
            # Slice & encode z_max (8x8), z_max-1 (4x4), z_max-2 (2x2), and z_max-3 (1x1)!
            cur = im
            for dz, side in ((0, 8), (1, 4), (2, 2), (3, 1)):
                zz = zmax - dz
                bx, by = tx >> dz, ty >> dz
                if dz > 0:
                    cur = cur.resize((side * 256, side * 256), Image.LANCZOS)
                for r in range(side):
                    for c in range(side):
                        tile = cur.crop((c * 256, r * 256, (c + 1) * 256, (r + 1) * 256))
                        tk = classify_tile(tile)
                        if tk == "blank":
                            continue
                        if tk == "sea":
                            local_recs.append((hilbert_key(zz, bx + c, by + r), None))
                            n_sea += 1
                        else:
                            local_recs.append((hilbert_key(zz, bx + c, by + r), encode_webp(tile, a.quality)))
                            n_land += 1
            mid_im = cur

        with lock:
            records.extend(local_recs)
            mid_tiles[(tx >> 3, ty >> 3)] = mid_im
            stats["done"] += 1
            stats["land_blocks"] += 1
            stats["land_tiles"] += n_land
            stats["sea_tiles"] += n_sea
            d_n = stats["done"]
            if d_n % 250 == 0 or d_n == len(blocks):
                el = time.perf_counter() - t0
                eta = el / d_n * (len(blocks) - d_n)
                print(
                    f"  [{d_n:4d}/{len(blocks)}] land_tiles={stats['land_tiles']:,} sea_dedup={stats['sea_tiles']:,} "
                    f"| {el:.0f}s elapsed | ETA {eta:.0f}s",
                    flush=True,
                )

    with concurrent.futures.ThreadPoolExecutor(max_workers=a.workers) as ex:
        list(ex.map(lambda b: handle_block(*b), blocks))

    # Downsample upper overview levels (z_mid - 1 down to z_min) cleanly in memory (~1 second!)
    cur_map = mid_tiles
    for zz in range(z_mid - 1, a.z_min - 1, -1):
        nxt_map: dict[tuple[int, int], Image.Image] = {}
        parents = set((tx >> 1, ty >> 1) for tx, ty in cur_map.keys())
        for px, py in parents:
            canvas = Image.new("RGB", (512, 512), (10, 14, 18))
            has_any = False
            for r in range(2):
                for c in range(2):
                    ch = cur_map.get((px * 2 + c, py * 2 + r))
                    if ch is not None:
                        canvas.paste(ch, (c * 256, r * 256))
                        has_any = True
            if not has_any:
                continue
            small = canvas.resize((256, 256), Image.LANCZOS)
            nxt_map[(px, py)] = small
            records.append((hilbert_key(zz, px, py), encode_webp(small, a.quality)))
        cur_map = nxt_map

    # Sort ALL tiles by 64-bit Hilbert key so directory is binary-searchable & data blob has Hilbert locality!
    records.sort(key=lambda r: r[0])
    # Dedup any identical keys (safety)
    dedup_recs: list[tuple[int, bytes | None]] = []
    last_k = -1
    for rk, rv in records:
        if rk != last_k:
            dedup_recs.append((rk, rv))
            last_k = rk
    records = dedup_recs
    n_tiles = len(records)

    dir_offset = HEADER_SIZE
    data_offset = dir_offset + n_tiles * 16
    a.out_file.parent.mkdir(parents=True, exist_ok=True)
    tmp_out = a.out_file.with_suffix(".cftil.tmp")

    with open(tmp_out, "wb") as fh:
        fh.write(b"\x00" * data_offset)
        # Write single shared sea tile right at data_offset
        sea_off = fh.tell()
        fh.write(sea_webp)
        sea_off_len = (sea_off << 20) | len(sea_webp)

        dir_arr = np.empty((n_tiles, 2), dtype="<u8")
        for i, (rk, rv) in enumerate(records):
            dir_arr[i, 0] = rk
            if rv is None:
                dir_arr[i, 1] = sea_off_len
            else:
                off = fh.tell()
                fh.write(rv)
                dir_arr[i, 1] = (off << 20) | len(rv)

        fh.seek(0)
        hdr = struct.pack("<8sIIIIQQQ", MAGIC, VERSION, a.z_min, zmax, n_tiles, dir_offset, data_offset, sea_off_len)
        fh.write(hdr)
        fh.seek(dir_offset)
        dir_arr.tofile(fh)

    tmp_out.rename(a.out_file)
    mb = a.out_file.stat().st_size / 1e6
    print(
        f"Wrote {a.out_file} ({mb:.1f} MB, {n_tiles:,} tiles [{stats['land_tiles']:,} land + {stats['sea_tiles']:,} dedup sea]) "
        f"in {time.perf_counter()-t0:.1f}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
