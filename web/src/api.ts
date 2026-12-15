/** HTTP client and compact binary wire decoders matching `server/src/wire.rs`. */

import { lonLatToMerc } from './geo.js';
import type {
  CountSession,
  CountSample,
  DecodedSearch,
  LonLat,
  MatchItem,
  SearchMeta,
  ViewportObject,
} from './types.js';

const textDecoder = new TextDecoder();

/** Decode quantized `u8` polygon `[nv:u8, (qx:u8, qy:u8)*nv]` inside `bbox_wgs`. */
function decodeQuantPoly(
  bytes: Uint8Array,
  offset: number,
  bbox: readonly [number, number, number, number],
): { poly: LonLat[]; next: number } {
  const nv = bytes[offset++];
  const poly: LonLat[] = [];
  const [x0, y0, x1, y1] = bbox;
  const dx = (x1 - x0) / 255;
  const dy = (y1 - y0) / 255;
  for (let v = 0; v < nv; v++) {
    const qx = bytes[offset++];
    const qy = bytes[offset++];
    poly.push([x0 + qx * dx, y0 + qy * dy]);
  }
  return { poly, next: offset };
}

export interface SearchQuery {
  text: string;
  posIds: readonly number[];
  negIds: readonly number[];
  rare: boolean;
}

export function buildSearchParams(q: SearchQuery): URLSearchParams {
  const params = new URLSearchParams();
  if (q.text) params.set('text', q.text);
  for (const id of q.posIds) params.append('p', String(id));
  for (const id of q.negIds) params.append('n', String(id));
  params.set('qe', '1');
  if (q.rare) params.set('rare', '1');
  return params;
}

/** Fetch and decode binary `/search_bin` (`specs/FORMATS.md` Section 5.1). */
export async function fetchSearch(
  q: SearchQuery,
  signal?: AbortSignal,
): Promise<DecodedSearch> {
  const params = buildSearchParams(q);
  const res = await fetch('/search_bin?' + params.toString(), { signal });
  if (!res.ok) throw new Error(`search failed (${res.status})`);
  const buf = await res.arrayBuffer();
  const dv = new DataView(buf);
  const bytes = new Uint8Array(buf);

  const metaLen = dv.getUint32(0, true);
  const nHeat = dv.getUint32(4, true);
  let off = 12;
  const meta = JSON.parse(textDecoder.decode(bytes.subarray(off, off + metaLen))) as SearchMeta;
  off += metaLen;

  const heatF32 = new Float32Array(nHeat * 3);
  if (nHeat > 0) {
    const l0 = dv.getFloat32(off, true);
    const a0 = dv.getFloat32(off + 4, true);
    const l1 = dv.getFloat32(off + 8, true);
    const a1 = dv.getFloat32(off + 12, true);
    const s0 = dv.getFloat32(off + 16, true);
    const s1 = dv.getFloat32(off + 20, true);
    off += 24;
    const dl = (l1 - l0) / 65535;
    const da = (a1 - a0) / 65535;
    const ds = (s1 - s0) / 255;
    for (let i = 0; i < nHeat; i++) {
      const lon = l0 + dv.getUint16(off, true) * dl;
      const lat = a0 + dv.getUint16(off + 2, true) * da;
      const sc = s0 + bytes[off + 4] * ds;
      off += 5;
      const [mx, my] = lonLatToMerc(lon, lat);
      heatF32[i * 3] = mx;
      heatF32[i * 3 + 1] = my;
      heatF32[i * 3 + 2] = sc;
    }
  }

  for (const c of meta.candidates) {
    const { poly, next } = decodeQuantPoly(bytes, off, c.bbox_wgs);
    c.poly = poly;
    off = next;
  }

  return { meta, heatF32, heatCount: nHeat };
}

/** Fetch and decode binary `/viewport_polys.bin` (`specs/FORMATS.md` Section 5.2). */
export async function fetchViewportPolys(
  lon0: number,
  lat0: number,
  lon1: number,
  lat1: number,
  signal?: AbortSignal,
): Promise<ViewportObject[]> {
  const url =
    `/viewport_polys.bin?lon0=${lon0.toFixed(6)}&lat0=${lat0.toFixed(6)}` +
    `&lon1=${lon1.toFixed(6)}&lat1=${lat1.toFixed(6)}`;
  const res = await fetch(url, { signal });
  if (!res.ok) return [];
  const buf = await res.arrayBuffer();
  const dv = new DataView(buf);
  const bytes = new Uint8Array(buf);
  const objects: ViewportObject[] = [];

  let off = 0;
  while (off + 33 <= bytes.length) {
    const id = dv.getUint32(off, true);
    const lon = dv.getFloat32(off + 4, true);
    const lat = dv.getFloat32(off + 8, true);
    const area = dv.getFloat32(off + 12, true);
    const bbox_wgs: [number, number, number, number] = [
      dv.getFloat32(off + 16, true),
      dv.getFloat32(off + 20, true),
      dv.getFloat32(off + 24, true),
      dv.getFloat32(off + 28, true),
    ];
    off += 32;
    const { poly, next } = decodeQuantPoly(bytes, off, bbox_wgs);
    off = next;
    objects.push({ id, lon, lat, area, bbox_wgs, poly });
  }
  return objects;
}

export async function fetchViewMatches(
  sid: string,
  lon0: number,
  lat0: number,
  lon1: number,
  lat1: number,
  threshold: number,
  signal?: AbortSignal,
): Promise<MatchItem[]> {
  const url =
    `/view_matches_bin?sid=${encodeURIComponent(sid)}` +
    `&lon0=${lon0.toFixed(6)}&lat0=${lat0.toFixed(6)}` +
    `&lon1=${lon1.toFixed(6)}&lat1=${lat1.toFixed(6)}` +
    `&th=${threshold.toFixed(3)}`;
  const res = await fetch(url, { signal });
  if (!res.ok) return [];
  const buf = await res.arrayBuffer();
  const dv = new DataView(buf);
  const bytes = new Uint8Array(buf);
  const items: MatchItem[] = [];

  let off = 0;
  while (off + 41 <= bytes.length) {
    const id = dv.getUint32(off, true);
    const lon = dv.getFloat32(off + 4, true);
    const lat = dv.getFloat32(off + 8, true);
    const area = dv.getFloat32(off + 12, true);
    const score = dv.getFloat32(off + 16, true);
    const probRaw = dv.getFloat32(off + 20, true);
    const bbox_wgs: [number, number, number, number] = [
      dv.getFloat32(off + 24, true),
      dv.getFloat32(off + 28, true),
      dv.getFloat32(off + 32, true),
      dv.getFloat32(off + 36, true),
    ];
    off += 40;
    const { poly, next } = decodeQuantPoly(bytes, off, bbox_wgs);
    off = next;
    items.push({
      id,
      lon,
      lat,
      area,
      score,
      prob: Number.isNaN(probRaw) ? null : probRaw,
      bbox_wgs,
      poly,
    });
  }
  return items;
}

export async function fetchPickObject(lon: number, lat: number): Promise<MatchItem | null> {
  const res = await fetch(`/pick?lon=${lon.toFixed(6)}&lat=${lat.toFixed(6)}`);
  if (!res.ok) return null;
  return (await res.json()) as MatchItem;
}

export async function fetchCountInit(sid: string, q: SearchQuery): Promise<CountSession | null> {
  const params = buildSearchParams(q);
  if (sid) params.set('sid', sid);
  const res = await fetch('/count_init?' + params.toString());
  if (!res.ok) return null;
  return (await res.json()) as CountSession;
}

export async function fetchCountDraw(
  countSid: string,
  alloc: Record<string, number>,
): Promise<{ drawn: CountSample[]; remaining: Record<string, number> } | null> {
  const url =
    `/count_draw?sid=${encodeURIComponent(countSid)}` +
    `&alloc=${encodeURIComponent(JSON.stringify(alloc))}`;
  const res = await fetch(url);
  if (!res.ok) return null;
  return (await res.json()) as { drawn: CountSample[]; remaining: Record<string, number> };
}

/** Client-side object-URL cache for batched 128px WebP thumbnails (`/thumbs_batch`). */
const thumbCache = new Map<number, string>();
const thumbPending = new Map<number, Promise<string>>();

export function getThumbUrl(id: number): string {
  return thumbCache.get(id) ?? `/obj_crop?id=${id}`;
}

export async function prefetchThumbs(ids: readonly number[]): Promise<void> {
  const missing = [...new Set(ids)].filter(
    (id) => !thumbCache.has(id) && !thumbPending.has(id),
  );
  if (missing.length === 0) return;

  for (let i = 0; i < missing.length; i += 80) {
    const chunk = missing.slice(i, i + 80);
    const resolvers = new Map<number, (url: string) => void>();
    for (const id of chunk) {
      thumbPending.set(
        id,
        new Promise<string>((resolve) => {
          resolvers.set(id, resolve);
        }),
      );
    }

    try {
      const res = await fetch('/thumbs_batch?ids=' + chunk.join(','));
      if (!res.ok) continue;
      const buf = await res.arrayBuffer();
      const dv = new DataView(buf);
      const bytes = new Uint8Array(buf);
      let off = 0;
      while (off + 8 <= bytes.length) {
        const id = dv.getUint32(off, true);
        const len = dv.getUint32(off + 4, true);
        off += 8;
        if (off + len > bytes.length) break;
        const url = URL.createObjectURL(
          new Blob([bytes.subarray(off, off + len)], { type: 'image/webp' }),
        );
        off += len;
        thumbCache.set(id, url);
        resolvers.get(id)?.(url);
        resolvers.delete(id);
        thumbPending.delete(id);
      }
    } catch {
      // Fall back to direct `/obj_crop?id=...` if a batch fails.
    } finally {
      for (const [id, resolve] of resolvers) {
        thumbPending.delete(id);
        resolve(`/obj_crop?id=${id}`);
      }
    }
  }
}

export function applyThumb(img: HTMLImageElement, id: number): void {
  const cached = thumbCache.get(id);
  if (cached) {
    img.src = cached;
    return;
  }
  const pending = thumbPending.get(id);
  if (pending) {
    void pending.then((url) => {
      if (img.isConnected) img.src = url;
    });
    return;
  }
  img.src = `/obj_crop?id=${id}`;
}
