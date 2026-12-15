/**
 * Pure 2D vector overlay renderer and screen-space hit-testing:
 * metro border, neighborhood labels, search matches, spatial-join anchors, and hover outlines.
 */

import {
  chaikinSmooth,
  HOVER_POLY_MIN_ZOOM,
  llToScreen,
  metersPerPixel,
  metersToPx,
  PLACES,
  pointInPoly,
} from './geo.js';
import type { Camera, JoinMeta, LonLat, MatchItem, ViewportObject } from './types.js';

export interface OverlayScene {
  cam: Camera;
  border: readonly LonLat[] | null;
  matches: readonly MatchItem[];
  anchors: readonly MatchItem[];
  joinMeta: JoinMeta | null;
  activeMatchId: number;
  hoveredMatchId: number;
  popTargetId: number;
  hoveredVpObj: ViewportObject | null;
  posIds: readonly number[];
  negIds: readonly number[];
}

export function drawOverlay(ctx: CanvasRenderingContext2D, scene: OverlayScene): void {
  const { cam } = scene;
  ctx.clearRect(0, 0, cam.width, cam.height);

  drawMetroBorder(ctx, cam, scene.border);
  drawPlaceLabels(ctx, cam);

  if (scene.hoveredVpObj && scene.hoveredVpObj.id !== scene.hoveredMatchId) {
    strokeObjectMarker(ctx, cam, scene.hoveredVpObj, '#22d3ee', 1.8, 0.1);
  }

  if (scene.joinMeta && scene.anchors.length > 0 && cam.zoom >= 13.5) {
    for (const a of scene.anchors) {
      const [sx, sy] = llToScreen(cam, a.lon, a.lat);
      if (sx < -40 || sx > cam.width + 40 || sy < -40 || sy > cam.height + 40) continue;
      strokeObjectMarker(ctx, cam, a, '#22d3ee', 1.6, 0.07);
    }
  }

  for (const m of scene.matches) {
    const [sx, sy] = llToScreen(cam, m.lon, m.lat);
    if (sx < -60 || sx > cam.width + 60 || sy < -60 || sy > cam.height + 60) continue;

    const isSelected = m.id === scene.activeMatchId || m.id === scene.popTargetId;
    const isHovered = m.id === scene.hoveredMatchId;
    const isPos = scene.posIds.includes(m.id);
    const isNeg = scene.negIds.includes(m.id);

    const color = isNeg
      ? '#fb567c'
      : isSelected || isHovered
        ? '#ffffff'
        : isPos
          ? '#fbbf24'
          : '#3ee88b';
    const lineWidth = isSelected ? 2.6 : isHovered ? 2.3 : 1.7;
    strokeObjectMarker(ctx, cam, m, color, lineWidth, isSelected || isHovered ? 0.16 : 0.08);

    if (isSelected && scene.joinMeta && scene.joinMeta.dist_m > 0) {
      const rPx = metersToPx(cam, scene.joinMeta.dist_m);
      if (rPx > 8 && rPx < Math.max(cam.width, cam.height)) {
        ctx.save();
        ctx.beginPath();
        ctx.arc(sx, sy, rPx, 0, Math.PI * 2);
        ctx.strokeStyle = 'rgba(34, 211, 238, 0.45)';
        ctx.lineWidth = 1.4;
        ctx.setLineDash([6, 4]);
        ctx.stroke();
        ctx.restore();
      }
    }
  }
}

export function updateScaleBar(
  cam: Camera,
  lineEl: HTMLElement,
  textEl: HTMLElement,
): void {
  const mpp = metersPerPixel(cam);
  const niceMeters = [1, 2, 5, 10, 20, 50, 100, 200, 500, 1000, 2000, 5000, 10000];
  let chosen = niceMeters[0];
  for (const m of niceMeters) {
    if (m / mpp <= 96) chosen = m;
  }
  lineEl.style.width = `${Math.max(28, Math.round(chosen / mpp))}px`;
  textEl.textContent = chosen >= 1000 ? `${chosen / 1000} km` : `${chosen} m`;
}

export function hitTestMatch(
  cam: Camera,
  matches: readonly MatchItem[],
  sx: number,
  sy: number,
): MatchItem | null {
  // First check exact polygon/bbox containment so adjacent parked objects never steal clicks.
  let contained: MatchItem | null = null;
  for (const m of matches) {
    const [x0, y0, x1, y1] = m.bbox_wgs;
    const [sx0, sy0] = llToScreen(cam, x0, y1);
    const [sx1, sy1] = llToScreen(cam, x1, y0);
    if (sx >= sx0 - 2 && sx <= sx1 + 2 && sy >= sy0 - 2 && sy <= sy1 + 2) {
      if (m.poly.length >= 3) {
        const pts = m.poly.map(([lo, la]) => llToScreen(cam, lo, la));
        if (!pointInPoly(sx, sy, pts)) continue;
      }
      if (!contained || m.area < contained.area) contained = m;
    }
  }
  if (contained) return contained;

  // Fall back to tight dot-hit radius for zoomed-out markers.
  let best: MatchItem | null = null;
  let bestDist = 10;
  for (const m of matches) {
    const [mx, my] = llToScreen(cam, m.lon, m.lat);
    const d = Math.hypot(mx - sx, my - sy);
    if (d < bestDist) {
      bestDist = d;
      best = m;
    }
  }
  return best;
}

export function hitTestViewportPoly(
  cam: Camera,
  vpPolys: readonly ViewportObject[],
  lon: number,
  lat: number,
): ViewportObject | null {
  if (cam.zoom < HOVER_POLY_MIN_ZOOM || vpPolys.length === 0) return null;
  let best: ViewportObject | null = null;
  for (const obj of vpPolys) {
    const [x0, y0, x1, y1] = obj.bbox_wgs;
    if (lon < x0 || lon > x1 || lat < y0 || lat > y1) continue;
    if (obj.poly.length >= 3 && !pointInPoly(lon, lat, obj.poly)) continue;
    if (!best || obj.area < best.area) best = obj;
  }
  return best;
}

function drawMetroBorder(
  ctx: CanvasRenderingContext2D,
  cam: Camera,
  border: readonly LonLat[] | null,
): void {
  if (!border || border.length < 3) return;
  ctx.save();
  ctx.beginPath();
  for (let i = 0; i < border.length; i++) {
    const [sx, sy] = llToScreen(cam, border[i][0], border[i][1]);
    if (i === 0) ctx.moveTo(sx, sy);
    else ctx.lineTo(sx, sy);
  }
  ctx.closePath();
  ctx.strokeStyle = 'rgba(62, 232, 139, 0.28)';
  ctx.lineWidth = 1.5;
  ctx.setLineDash([5, 5]);
  ctx.stroke();
  ctx.restore();
}

function drawPlaceLabels(ctx: CanvasRenderingContext2D, cam: Camera): void {
  if (cam.zoom > 16.0) return;
  ctx.save();
  ctx.textAlign = 'center';
  ctx.textBaseline = 'middle';
  for (const p of PLACES) {
    if (cam.zoom < p.minZ || cam.zoom > p.maxZ) continue;
    const [sx, sy] = llToScreen(cam, p.lon, p.lat);
    if (sx < -60 || sx > cam.width + 60 || sy < -30 || sy > cam.height + 30) continue;
    const fade = Math.min(1, (cam.zoom - p.minZ) * 1.4, (p.maxZ - cam.zoom) * 1.4);
    ctx.font = p.big
      ? '600 12px -apple-system, BlinkMacSystemFont, Inter, sans-serif'
      : '500 11px -apple-system, BlinkMacSystemFont, Inter, sans-serif';
    ctx.fillStyle = `rgba(6, 9, 14, ${(0.82 * fade).toFixed(2)})`;
    ctx.fillText(p.name, sx + 1, sy + 1);
    ctx.fillStyle = `rgba(232, 239, 250, ${((p.big ? 0.88 : 0.68) * fade).toFixed(2)})`;
    ctx.fillText(p.name, sx, sy);
  }
  ctx.restore();
}

function traceObjectPath(
  ctx: CanvasRenderingContext2D,
  cam: Camera,
  obj: MatchItem | ViewportObject,
): { kind: 'dot'; sx: number; sy: number } | { kind: 'poly' } {
  const [x0, y0, x1, y1] = obj.bbox_wgs;
  const [sx0, sy0] = llToScreen(cam, x0, y1);
  const [sx1, sy1] = llToScreen(cam, x1, y0);
  const bw = Math.max(4, sx1 - sx0);
  const bh = Math.max(4, sy1 - sy0);

  if (Math.max(bw, bh) < 9) {
    const [sx, sy] = llToScreen(cam, obj.lon, obj.lat);
    return { kind: 'dot', sx, sy };
  }

  ctx.beginPath();
  if (obj.poly && obj.poly.length >= 3) {
    const pts = obj.poly.map(([lo, la]) => llToScreen(cam, lo, la));
    const smoothed = obj.area >= 120 ? chaikinSmooth(pts, 1) : pts;
    for (let k = 0; k < smoothed.length; k++) {
      if (k === 0) ctx.moveTo(smoothed[k][0], smoothed[k][1]);
      else ctx.lineTo(smoothed[k][0], smoothed[k][1]);
    }
    ctx.closePath();
    return { kind: 'poly' };
  }
  ctx.rect(sx0, sy0, bw, bh);
  return { kind: 'poly' };
}

function strokeObjectMarker(
  ctx: CanvasRenderingContext2D,
  cam: Camera,
  obj: MatchItem | ViewportObject,
  color: string,
  lineWidth: number,
  fillAlpha: number,
): void {
  const traced = traceObjectPath(ctx, cam, obj);
  if (traced.kind === 'dot') {
    ctx.beginPath();
    ctx.arc(traced.sx, traced.sy, Math.max(3.2, lineWidth + 1.5), 0, Math.PI * 2);
    ctx.fillStyle = color;
    ctx.fill();
    ctx.strokeStyle = 'rgba(6, 9, 14, 0.88)';
    ctx.lineWidth = 1.4;
    ctx.stroke();
    return;
  }

  ctx.save();
  if (fillAlpha > 0) {
    ctx.fillStyle = color;
    ctx.globalAlpha = fillAlpha;
    ctx.fill();
    ctx.globalAlpha = 1;
  }
  ctx.strokeStyle = 'rgba(6, 9, 14, 0.78)';
  ctx.lineWidth = lineWidth + 2.2;
  ctx.lineJoin = 'round';
  ctx.stroke();
  ctx.strokeStyle = color;
  ctx.lineWidth = lineWidth;
  ctx.stroke();
  ctx.restore();
}
