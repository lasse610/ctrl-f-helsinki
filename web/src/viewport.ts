/**
 * Viewport outline & hover-polygon cache: overscanned fetching, throttled pan streaming,
 * flyTo prefetch, and memoized threshold filtering.
 */

import { fetchViewMatches, fetchViewportPolys } from './api.js';
import { HOVER_POLY_MIN_ZOOM, screenToLL, VIEW_MATCH_MIN_ZOOM } from './geo.js';
import type { Camera, MatchItem, ViewportObject } from './types.js';

interface GeoBox {
  l0: number;
  a0: number;
  l1: number;
  a1: number;
}

interface MatchCoverage extends GeoBox {
  sid: string;
  th: number;
}

const MAX_MATCH_CACHE = 4000;
const STREAM_THROTTLE_MS = 160;
const HOVER_IDLE_DEBOUNCE_MS = 40;

function paddedBox(c: Camera, pad: number): GeoBox {
  const [l0, a1] = screenToLL(c, 0, 0);
  const [l1, a0] = screenToLL(c, c.width, c.height);
  const dl = l1 - l0;
  const da = a1 - a0;
  return { l0: l0 - dl * pad, a0: a0 - da * pad, l1: l1 + dl * pad, a1: a1 + da * pad };
}

function boxContains(outer: GeoBox, inner: GeoBox): boolean {
  return (
    inner.l0 >= outer.l0 &&
    inner.a0 >= outer.a0 &&
    inner.l1 <= outer.l1 &&
    inner.a1 <= outer.a1
  );
}

export class ViewportStore {
  private sid = '';
  private isProb = false;
  private threshold = 0.5;
  private globalCandidates: MatchItem[] = [];

  private readonly matchCache = new Map<number, MatchItem>();
  private cachedViewItems: MatchItem[] = [];
  private matchBox: MatchCoverage | null = null;
  private matchInFlight = false;
  private matchDirty = false;
  private lastMatchFetchAt = 0;
  private matchAbort: AbortController | null = null;

  private visGlobalRef: MatchItem[] | null = null;
  private visViewRef: MatchItem[] | null = null;
  private visTh = Number.NaN;
  private visIsProb = false;
  private visOut: MatchItem[] = [];

  private hoverItems: ViewportObject[] = [];
  private hoverBox: GeoBox | null = null;
  private hoverAbort: AbortController | null = null;
  private hoverTimer: number | null = null;

  constructor(
    private readonly getCamera: () => Camera,
    private readonly onUpdate: (hoverCleared: boolean) => void,
  ) {}

  visibleMatches(): readonly MatchItem[] {
    if (
      this.visGlobalRef === this.globalCandidates &&
      this.visViewRef === this.cachedViewItems &&
      this.visTh === this.threshold &&
      this.visIsProb === this.isProb
    ) {
      return this.visOut;
    }
    const byId = new Map<number, MatchItem>();
    for (const c of this.globalCandidates) {
      if (this.itemScore(c) >= this.threshold) byId.set(c.id, c);
    }
    for (const c of this.cachedViewItems) {
      if (this.itemScore(c) >= this.threshold && !byId.has(c.id)) byId.set(c.id, c);
    }
    this.visGlobalRef = this.globalCandidates;
    this.visViewRef = this.cachedViewItems;
    this.visTh = this.threshold;
    this.visIsProb = this.isProb;
    this.visOut = [...byId.values()];
    return this.visOut;
  }

  hoverPolys(): readonly ViewportObject[] {
    return this.hoverItems;
  }

  setSearch(sid: string, candidates: MatchItem[], isProb: boolean, threshold: number): void {
    this.resetMatchState();
    this.sid = sid;
    this.globalCandidates = candidates;
    this.isProb = isProb;
    this.threshold = threshold;
  }

  setThreshold(threshold: number): void {
    this.threshold = threshold;
  }

  clearSearch(): void {
    this.resetMatchState();
    this.sid = '';
    this.globalCandidates = [];
  }

  /** Stream new outlines while actively panning whenever the screen nears the overscan edge. */
  onMove(cam: Camera, isFlying: boolean): void {
    if (!this.sid || cam.zoom < VIEW_MATCH_MIN_ZOOM || isFlying) return;
    if (this.isMatchCovered(cam, 0.08)) return;
    if (this.matchInFlight) {
      this.matchDirty = true;
      return;
    }
    if (performance.now() - this.lastMatchFetchAt < STREAM_THROTTLE_MS) return;
    void this.fetchMatches(cam);
  }

  /** Ensure outlines and hover polygons cover the settled viewport with zero post-drag delay. */
  onIdle(cam: Camera): void {
    if (this.hoverTimer !== null) window.clearTimeout(this.hoverTimer);
    this.hoverTimer = window.setTimeout(() => void this.refreshHoverPolys(), HOVER_IDLE_DEBOUNCE_MS);

    if (!this.sid || cam.zoom < VIEW_MATCH_MIN_ZOOM) return;
    if (!this.isMatchCovered(cam, 0)) {
      if (this.matchInFlight) this.matchDirty = true;
      else void this.fetchMatches(cam);
    }
  }

  /** Prefetch outlines for a `flyTo` destination camera in parallel with the flight animation. */
  prefetch(destCam: Camera): void {
    if (!this.sid || destCam.zoom < VIEW_MATCH_MIN_ZOOM) return;
    void this.fetchMatches(destCam);
  }

  private itemScore(item: MatchItem): number {
    return this.isProb && item.prob !== null ? item.prob : item.score;
  }

  private resetMatchState(): void {
    this.matchAbort?.abort();
    this.matchCache.clear();
    this.cachedViewItems = [];
    this.matchBox = null;
    this.matchInFlight = false;
    this.matchDirty = false;
  }

  private isMatchCovered(c: Camera, edgeMargin: number): boolean {
    const box = this.matchBox;
    if (!box || box.sid !== this.sid || box.th > this.threshold + 1e-4) return false;
    return boxContains(box, paddedBox(c, edgeMargin));
  }

  private mergeMatches(items: readonly MatchItem[]): void {
    for (const it of items) {
      this.matchCache.set(it.id, it);
    }
    if (this.matchCache.size > MAX_MATCH_CACHE) {
      const cam = this.getCamera();
      const sorted = [...this.matchCache.values()].sort((a, b) => {
        const da = (a.lon - cam.lon) ** 2 + (a.lat - cam.lat) ** 2;
        const db = (b.lon - cam.lon) ** 2 + (b.lat - cam.lat) ** 2;
        return da - db;
      });
      this.matchCache.clear();
      for (let i = 0; i < MAX_MATCH_CACHE; i++) {
        this.matchCache.set(sorted[i].id, sorted[i]);
      }
    }
    this.cachedViewItems = [...this.matchCache.values()];
  }

  private async fetchMatches(targetCam: Camera): Promise<void> {
    if (!this.sid || targetCam.zoom < VIEW_MATCH_MIN_ZOOM) return;
    if (this.isMatchCovered(targetCam, 0)) return;

    const reqSid = this.sid;
    const reqTh = this.threshold;
    const pad = targetCam.zoom >= 17.4 ? 0.35 : 0.45;
    const box = paddedBox(targetCam, pad);

    this.matchInFlight = true;
    this.matchDirty = false;
    this.lastMatchFetchAt = performance.now();
    const ac = new AbortController();
    this.matchAbort = ac;

    try {
      const items = await fetchViewMatches(
        reqSid,
        box.l0,
        box.a0,
        box.l1,
        box.a1,
        reqTh,
        ac.signal,
      );
      if (reqSid !== this.sid) return;
      this.mergeMatches(items);
      this.matchBox = { sid: reqSid, th: reqTh, ...box };
      this.onUpdate(false);
    } catch {
      // Aborted or transient network error.
    } finally {
      if (this.matchAbort === ac) {
        this.matchInFlight = false;
        const cur = this.getCamera();
        if (this.matchDirty && this.sid && cur.zoom >= VIEW_MATCH_MIN_ZOOM && !this.isMatchCovered(cur, 0)) {
          this.matchDirty = false;
          void this.fetchMatches(cur);
        }
      }
    }
  }

  private async refreshHoverPolys(): Promise<void> {
    const cam = this.getCamera();
    if (cam.zoom < HOVER_POLY_MIN_ZOOM) {
      if (this.hoverItems.length > 0) {
        this.hoverItems = [];
        this.hoverBox = null;
        this.onUpdate(true);
      }
      return;
    }
    if (this.hoverBox && boxContains(this.hoverBox, paddedBox(cam, 0))) return;

    const box = paddedBox(cam, 0.35);
    this.hoverAbort?.abort();
    this.hoverAbort = new AbortController();
    try {
      this.hoverItems = await fetchViewportPolys(
        box.l0,
        box.a0,
        box.l1,
        box.a1,
        this.hoverAbort.signal,
      );
      this.hoverBox = box;
      this.onUpdate(false);
    } catch {
      // Aborted or transient network error.
    }
  }
}
