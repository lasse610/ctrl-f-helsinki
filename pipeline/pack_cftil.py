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
import math
import struct
import threading
import time
from pathlib import Path

import numpy as np
from PIL import Image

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


def _composite_overlap(old_webp: bytes, new_webp: bytes, quality: int) -> bytes:
    """Composite overlapping primary tile (`new_webp`) over secondary (`old_webp`), replacing any
    WMS black/white nodata border strips (plus 4 px WebP halo) cleanly with `old_webp` pixels."""
    new_arr = np.asarray(Image.open(io.BytesIO(new_webp)).convert("RGB"))
    blk = new_arr.max(axis=2) < 12
    wht = new_arr.min(axis=2) > 244
    has_wht_stripe = bool((wht.mean(axis=1) > 0.15).any())
    if float(blk.mean()) < 0.008 and not has_wht_stripe:
        return new_webp
    # Stray white+black WMS edge stripe (like Helsinki's northern raster cutoff inside Vantaa): keep clean secondary!
    if has_wht_stripe and float(blk.mean()) > 0.03:
        return old_webp
    old_arr = np.asarray(Image.open(io.BytesIO(old_webp)).convert("RGB"))
    # Dilate nodata mask by 4 px to erase WebP compression ringing right along the black border seam
    m = (blk | wht) if has_wht_stripe else blk
    for _ in range(4):
        p = np.pad(m, 1, mode="edge")
        m = (
            p[:-2, :-2] | p[:-2, 1:-1] | p[:-2, 2:]
            | p[1:-1, :-2] | p[1:-1, 1:-1] | p[1:-1, 2:]
            | p[2:, :-2] | p[2:, 1:-1] | p[2:, 2:]
        )
    if m.all():
        return old_webp
    comp = np.where(m[:, :, None], old_arr, new_arr)
    return encode_webp(Image.fromarray(comp), quality)


def merge_archives(primary_path: Path, extra_paths: list[Path], out_path: Path, quality: int = 65) -> None:
    """Merge multiple .cftil archives with nodata-aware pixel compositing and rebuild clean z11..z15 overviews."""
    t0 = time.perf_counter()
    key_map: dict[int, bytes | None] = {}
    z_min, z_max, ver = 11, 19, VERSION
    sea_webp = encode_webp(Image.new("RGB", (256, 256), (34, 48, 46)), quality)

    # Load extras first, then primary LAST so primary (Helsinki 2026_5cm!) wins on valid pixels while
    # any WMS black/white border nodata on primary is seamlessly filled from secondary (Vantaa 2023_5cm)!
    for p in list(extra_paths) + [primary_path]:
        mm = np.memmap(p, dtype=np.uint8, mode="r")
        magic, ver, zmin, zmax, nt, doff, _, s_ol = struct.unpack_from("<8sIIIIQQQ", mm, 0)
        assert magic == MAGIC
        z_min, z_max = min(z_min, int(zmin)), max(z_max, int(zmax))
        dir_arr = np.ndarray((nt, 2), dtype="<u8", buffer=mm, offset=int(doff))
        ov_pairs: list[tuple[int, bytes, bytes]] = []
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
                    ov_pairs.append((k_i, prev, blob))
                else:
                    key_map[k_i] = blob
        del mm
        if ov_pairs:
            with concurrent.futures.ThreadPoolExecutor(max_workers=10) as ex:
                results = list(ex.map(lambda t: (t[0], _composite_overlap(t[1], t[2], quality)), ov_pairs))
            for k_i, comp_b in results:
                key_map[k_i] = comp_b
            print(f"  Loaded {p.name} ({nt:,} tiles, composited {len(ov_pairs):,} overlaps) -> merged keys={len(key_map):,}", flush=True)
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
    a = ap.parse_args()

    if a.merge:
        merge_archives(a.merge[0], a.merge[1:], a.out_file, quality=a.quality)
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
