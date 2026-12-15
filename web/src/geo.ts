/** Canonical Web Mercator projection, polygon geometry, and Helsinki landmarks. */

import type { Camera, LonLat, PlaceLabel, StarterQuery } from './types.js';

export const MIN_ZOOM = 10.6;
export const MAX_ZOOM = 20.0;
export const MOBILE_MAX_WIDTH = 640;
export const VIEW_MATCH_MIN_ZOOM = 14.5;
export const HOVER_POLY_MIN_ZOOM = 17.6;

export function isMobileViewport(): boolean {
  return window.innerWidth <= MOBILE_MAX_WIDTH;
}

/** Convert WGS84 `(lon, lat)` to normalized Web Mercator `[0..1, 0..1]`. */
export function lonLatToMerc(lon: number, lat: number): [number, number] {
  const s = Math.sin((lat * Math.PI) / 180);
  return [(lon + 180) / 360, 0.5 - Math.log((1 + s) / (1 - s)) / (4 * Math.PI)];
}

export function lonToWorld(lon: number, z: number): number {
  return ((lon + 180) / 360) * 256 * Math.pow(2, z);
}

export function latToWorld(lat: number, z: number): number {
  const s = Math.sin((lat * Math.PI) / 180);
  return (0.5 - Math.log((1 + s) / (1 - s)) / (4 * Math.PI)) * 256 * Math.pow(2, z);
}

export function worldToLon(wx: number, z: number): number {
  return (wx / (256 * Math.pow(2, z))) * 360 - 180;
}

export function worldToLat(wy: number, z: number): number {
  const n = Math.PI - (2 * Math.PI * wy) / (256 * Math.pow(2, z));
  return (180 / Math.PI) * Math.atan(0.5 * (Math.exp(n) - Math.exp(-n)));
}

export function llToScreen(cam: Camera, lon: number, lat: number): [number, number] {
  return [
    cam.width / 2 + (lonToWorld(lon, cam.zoom) - lonToWorld(cam.lon, cam.zoom)),
    cam.height / 2 + (latToWorld(lat, cam.zoom) - latToWorld(cam.lat, cam.zoom)),
  ];
}

export function screenToLL(cam: Camera, sx: number, sy: number): LonLat {
  return [
    worldToLon(lonToWorld(cam.lon, cam.zoom) + (sx - cam.width / 2), cam.zoom),
    worldToLat(latToWorld(cam.lat, cam.zoom) + (sy - cam.height / 2), cam.zoom),
  ];
}

export function metersPerPixel(cam: Camera): number {
  return (156543.03392 * Math.cos((cam.lat * Math.PI) / 180)) / Math.pow(2, cam.zoom);
}

export function metersToPx(cam: Camera, meters: number): number {
  return meters / metersPerPixel(cam);
}

export function mercViewportOffset(cam: Camera): { worldPx: number; ox: number; oy: number } {
  const worldPx = 256 * Math.pow(2, cam.zoom);
  const [mx, my] = lonLatToMerc(cam.lon, cam.lat);
  return { worldPx, ox: cam.width / 2 - mx * worldPx, oy: cam.height / 2 - my * worldPx };
}

export function pointInPoly(lon: number, lat: number, poly: readonly LonLat[]): boolean {
  let inside = false;
  for (let i = 0, j = poly.length - 1; i < poly.length; j = i++) {
    const [xi, yi] = poly[i];
    const [xj, yj] = poly[j];
    if ((yi > lat) !== (yj > lat) && lon < ((xj - xi) * (lat - yi)) / (yj - yi + 1e-12) + xi) {
      inside = !inside;
    }
  }
  return inside;
}

export function isViewportInsideBorder(cam: Camera, border: readonly LonLat[] | null): boolean {
  if (!border || border.length < 3) return false;
  const [l0, a1] = screenToLL(cam, 0, 0);
  const [l1, a0] = screenToLL(cam, cam.width, cam.height);
  if (
    !pointInPoly(l0, a0, border) ||
    !pointInPoly(l1, a0, border) ||
    !pointInPoly(l0, a1, border) ||
    !pointInPoly(l1, a1, border)
  ) {
    return false;
  }
  // Concave-polygon guard: reject if any border edge's bbox overlaps the viewport
  // so notches like the Vantaa northern border still get exterior masking.
  for (let i = 0, j = border.length - 1; i < border.length; j = i++) {
    const [x0, y0] = border[j];
    const [x1, y1] = border[i];
    if (
      Math.max(x0, x1) >= l0 &&
      Math.min(x0, x1) <= l1 &&
      Math.max(y0, y1) >= a0 &&
      Math.min(y0, y1) <= a1
    ) {
      return false;
    }
  }
  return true;
}

/** Corner-cutting Chaikin smoothing for large building/structure outlines (>= 120 m²). */
export function chaikinSmooth(pts: readonly [number, number][], passes = 1): [number, number][] {
  let cur: [number, number][] = pts.slice();
  for (let p = 0; p < passes; p++) {
    const nxt: [number, number][] = [];
    for (let i = 0; i < cur.length; i++) {
      const a = cur[i];
      const b = cur[(i + 1) % cur.length];
      nxt.push([0.75 * a[0] + 0.25 * b[0], 0.75 * a[1] + 0.25 * b[1]]);
      nxt.push([0.25 * a[0] + 0.75 * b[0], 0.25 * a[1] + 0.75 * b[1]]);
    }
    cur = nxt;
  }
  return cur;
}

export function targetZoomForArea(areaM2: number): number {
  return areaM2 > 2000 ? 16.4 : areaM2 > 250 ? 17.5 : 18.8;
}

export const PLACES: readonly PlaceLabel[] = [
  { name: 'Downtown', lon: 24.941, lat: 60.1695, minZ: 10.5, maxZ: 15.5, big: true },
  { name: 'Suomenlinna', lon: 24.985, lat: 60.145, minZ: 11, maxZ: 15.5 },
  { name: 'Lauttasaari', lon: 24.878, lat: 60.158, minZ: 11, maxZ: 15.5 },
  { name: 'Meilahti', lon: 24.8965, lat: 60.1932, minZ: 11.5, maxZ: 15.5 },
  { name: 'Töölö', lon: 24.922, lat: 60.181, minZ: 12.2, maxZ: 15.8 },
  { name: 'Pasila', lon: 24.933, lat: 60.199, minZ: 11.5, maxZ: 15.5 },
  { name: 'Kallio', lon: 24.950, lat: 60.184, minZ: 12.2, maxZ: 15.8 },
  { name: 'Kalasatama', lon: 24.9795, lat: 60.187, minZ: 11.5, maxZ: 15.8 },
  { name: 'Laajasalo', lon: 25.052, lat: 60.166, minZ: 11, maxZ: 15.5 },
  { name: 'Herttoniemi', lon: 25.0422, lat: 60.1947, minZ: 11, maxZ: 15.8, big: true },
  { name: 'Pakila', lon: 24.940, lat: 60.245, minZ: 11, maxZ: 15.5 },
  { name: 'Malmi Airfield', lon: 25.043, lat: 60.254, minZ: 11, maxZ: 15.8 },
  { name: 'Puistola', lon: 25.050, lat: 60.273, minZ: 11, maxZ: 15.5 },
  { name: 'Kontula', lon: 25.084, lat: 60.236, minZ: 11, maxZ: 15.5 },
  { name: 'Vuosaari', lon: 25.145, lat: 60.208, minZ: 11, maxZ: 15.8, big: true },
  { name: 'Vuosaari Port', lon: 25.195, lat: 60.217, minZ: 11.2, maxZ: 15.8 },
  { name: 'Otaniemi · Aalto', lon: 24.828, lat: 60.185, minZ: 11, maxZ: 15.8 },
  { name: 'Myyrmäki', lon: 24.854, lat: 60.261, minZ: 11, maxZ: 15.8 },
  { name: 'Helsinki Airport', lon: 24.963, lat: 60.317, minZ: 10.5, maxZ: 15.8, big: true },
  { name: 'Tikkurila', lon: 25.041, lat: 60.293, minZ: 10.8, maxZ: 15.8, big: true },
  { name: 'Hakunila', lon: 25.107, lat: 60.278, minZ: 11.2, maxZ: 15.5 },
  { name: 'Korso', lon: 25.078, lat: 60.351, minZ: 11, maxZ: 15.8 },
];

export const STARTERS: readonly StarterQuery[] = [
  { label: 'red car', q: 'red car', fly: [24.8073, 60.3699, 17.8] },
  { label: 'airplane', q: 'airplane', fly: [24.9575, 60.3145, 16.4] },
  { label: 'boat near pier', q: 'boat near pier', fly: [24.8325, 60.1717, 17.6] },
  { label: 'tennis court -red clay', q: 'tennis court -red clay' },
  { label: 'rare objects', rare: true },
];
