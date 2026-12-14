/**
 * Tile cache, binary pack decoders (`/tile_pyramid`, `/tile_shaft`, `/tile_block2`),
 * abortable viewport queue, and dark Esri basemap clipped outside the Helsinki metro border.
 */
import { isViewportInsideBorder, llToScreen, lonLatToMerc } from './geo.js';
const TILE_EPOCH = 'v2'; // Bump whenever `.cftil` tiles are patched so immutable CDN/browser caches refresh.
const MAX_TILE_CACHE = 4500;
const MAX_CONCURRENT_BLOCKS = 6;
const BLOCK_SPAN = 2; // 2×2 Hilbert tile block (/tile_block2)
export class TileManager {
    compositor;
    bgCanvas;
    bgCtx;
    selfHostedMaxZ;
    border;
    onTileReady;
    cache = new Map();
    inFlight = new Set();
    blockQueue = [];
    activeBlockControllers = new Map();
    activeBlocks = 0;
    baseCache = new Map();
    lastBaseSig = '';
    baseDirty = false;
    shaftRequested = false;
    constructor(compositor, bgCanvas, bgCtx, selfHostedMaxZ, border, onTileReady) {
        this.compositor = compositor;
        this.bgCanvas = bgCanvas;
        this.bgCtx = bgCtx;
        this.selfHostedMaxZ = selfHostedMaxZ;
        this.border = border;
        this.onTileReady = onTileReady;
    }
    invalidateBasemap() {
        this.lastBaseSig = '';
    }
    /** Preload the full `z=10..14` Helsinki overview pyramid in one binary fetch. */
    preloadOverview() {
        if (this.selfHostedMaxZ < 10)
            return;
        void fetch(`/tile_pyramid/2026/10/14?v=${TILE_EPOCH}`)
            .then((r) => (r.ok ? r.arrayBuffer() : null))
            .then((buf) => (buf ? this.unpackTilePack(buf, 'py') : undefined))
            .catch(() => { });
    }
    /** Preload a `z=15..19` zoom shaft at a target coordinate (quantized for edge caching). */
    preloadShaft(lon, lat, maxZ = 19) {
        if (this.selfHostedMaxZ < 15)
            return;
        const qlon = (Math.round(lon * 2000) / 2000).toFixed(4);
        const qlat = (Math.round(lat * 2000) / 2000).toFixed(4);
        const z1 = Math.min(this.selfHostedMaxZ, maxZ);
        void fetch(`/tile_shaft?year=2026&z0=15&z1=${z1}&lon=${qlon}&lat=${qlat}&v=${TILE_EPOCH}`)
            .then((r) => (r.ok ? r.arrayBuffer() : null))
            .then((buf) => (buf ? this.unpackTilePack(buf, 'sh') : undefined))
            .catch(() => { });
    }
    /** Cancel queued and in-flight tile blocks (used before a `flyTo` jump). */
    abortPendingBlocks() {
        this.blockQueue.length = 0;
        for (const [key, ctrl] of this.activeBlockControllers) {
            ctrl.abort();
            this.inFlight.delete(key);
        }
        this.activeBlockControllers.clear();
    }
    /** Draw both the dark basemap (only if visible outside border) and the WebGL2 aerial tiles. */
    draw(cam, now) {
        this.drawBasemap(cam);
        return this.drawAerial(cam, now);
    }
    /**
     * Draw the dark Esri basemap strictly OUTSIDE `this.border` (layered over `aerialcv`),
     * simultaneously providing dark geographic context and cleanly clipping off WMS nodata
     * white tile borders along the municipal boundary.
     */
    drawBasemap(cam) {
        if (!this.border || this.border.length < 3 || isViewportInsideBorder(cam, this.border)) {
            if (this.lastBaseSig !== 'hidden') {
                this.bgCtx.clearRect(0, 0, cam.width, cam.height);
                this.lastBaseSig = 'hidden';
            }
            return;
        }
        const sig = `${cam.lon.toFixed(6)},${cam.lat.toFixed(6)},${cam.zoom.toFixed(4)},${cam.width}x${cam.height}`;
        if (sig === this.lastBaseSig && !this.baseDirty)
            return;
        this.lastBaseSig = sig;
        this.baseDirty = false;
        // Esri World_Dark_Gray_Base provides clean dark tiles up to z=16 (z=17+ shows "not yet available").
        const tz = Math.max(9, Math.min(16, Math.floor(cam.zoom)));
        const scale = Math.pow(2, cam.zoom - tz);
        const tilePx = 256 * scale;
        const n = 1 << tz;
        const [mx, my] = lonLatToMerc(cam.lon, cam.lat);
        const cx = mx * n;
        const cy = my * n;
        const x0 = Math.floor(cx - cam.width / (2 * tilePx)) - 1;
        const x1 = Math.ceil(cx + cam.width / (2 * tilePx)) + 1;
        const y0 = Math.floor(cy - cam.height / (2 * tilePx)) - 1;
        const y1 = Math.ceil(cy + cam.height / (2 * tilePx)) + 1;
        this.bgCtx.clearRect(0, 0, cam.width, cam.height);
        this.bgCtx.save();
        this.bgCtx.beginPath();
        this.bgCtx.rect(0, 0, cam.width, cam.height);
        for (let i = 0; i < this.border.length; i++) {
            const [sx, sy] = llToScreen(cam, this.border[i][0], this.border[i][1]);
            if (i === 0)
                this.bgCtx.moveTo(sx, sy);
            else
                this.bgCtx.lineTo(sx, sy);
        }
        this.bgCtx.closePath();
        this.bgCtx.clip('evenodd');
        this.bgCtx.fillStyle = '#090c11';
        this.bgCtx.fillRect(0, 0, cam.width, cam.height);
        for (let tx = x0; tx <= x1; tx++) {
            for (let ty = y0; ty <= y1; ty++) {
                if (ty < 0 || ty >= n)
                    continue;
                const wx = ((tx % n) + n) % n;
                const sx = cam.width / 2 + (tx - cx) * tilePx;
                const sy = cam.height / 2 + (ty - cy) * tilePx;
                const t = this.getBaseTile(tz, wx, ty);
                if (t.ok)
                    this.bgCtx.drawImage(t.img, sx, sy, tilePx + 0.5, tilePx + 0.5);
            }
        }
        this.bgCtx.restore();
    }
    getBaseTile(z, x, y) {
        const key = `${z}/${x}/${y}`;
        const existing = this.baseCache.get(key);
        if (existing)
            return existing;
        const img = new Image();
        img.crossOrigin = 'anonymous';
        const entry = { img, ok: false };
        img.onload = () => {
            entry.ok = true;
            this.baseDirty = true;
            this.onTileReady();
        };
        img.src = `https://server.arcgisonline.com/ArcGIS/rest/services/Canvas/World_Dark_Gray_Base/MapServer/tile/${z}/${y}/${x}`;
        if (this.baseCache.size > 400) {
            const oldest = this.baseCache.keys().next().value;
            if (oldest)
                this.baseCache.delete(oldest);
        }
        this.baseCache.set(key, entry);
        return entry;
    }
    drawAerial(cam, now) {
        if (this.selfHostedMaxZ === 0)
            return false;
        this.compositor.beginFrame();
        const tz = Math.max(10, Math.min(this.selfHostedMaxZ, Math.round(cam.zoom + 0.15)));
        const scale = Math.pow(2, cam.zoom - tz);
        const tilePx = 256 * scale;
        const n = 1 << tz;
        const [mx, my] = lonLatToMerc(cam.lon, cam.lat);
        const cx = mx * n;
        const cy = my * n;
        const x0 = Math.floor(cx - cam.width / (2 * tilePx));
        const x1 = Math.ceil(cx + cam.width / (2 * tilePx));
        const y0 = Math.floor(cy - cam.height / (2 * tilePx));
        const y1 = Math.ceil(cy + cam.height / (2 * tilePx));
        // Fetch one zoom shaft on first deep zoom so the initial dive into 5 cm/px is instant.
        if (!this.shaftRequested && tz >= 15) {
            this.shaftRequested = true;
            this.preloadShaft(cam.lon, cam.lat, 19);
        }
        const fadeDurationMs = 130;
        let animatingFade = false;
        const drawFallbackChain = (tx, ty) => {
            for (let dz = 1; dz <= 6 && tz - dz >= 10; dz++) {
                const pz = tz - dz;
                const px = tx >> dz;
                const py = ty >> dz;
                const parent = this.cache.get(tileKey(pz, px, py));
                if (parent?.ok) {
                    const pScale = 1 << dz;
                    const psx = cam.width / 2 + (px * pScale - cx) * tilePx;
                    const psy = cam.height / 2 + (py * pScale - cy) * tilePx;
                    this.compositor.drawTile(parent, psx, psy, tilePx * pScale, 1, cam.width, cam.height);
                    return;
                }
            }
        };
        const drawTileOrFallback = (tx, ty, priority) => {
            if (ty < 0 || ty >= n || tx < 0 || tx >= n)
                return;
            const sx = cam.width / 2 + (tx - cx) * tilePx;
            const sy = cam.height / 2 + (ty - cy) * tilePx;
            const entry = this.cache.get(tileKey(tz, tx, ty));
            if (entry?.ok) {
                const age = now - entry.readyAt;
                const alpha = age < fadeDurationMs ? Math.min(1, age / fadeDurationMs) : 1;
                if (alpha < 1) {
                    drawFallbackChain(tx, ty);
                    animatingFade = true;
                }
                this.compositor.drawTile(entry, sx, sy, tilePx, alpha, cam.width, cam.height);
                return;
            }
            if (!entry?.miss) {
                // Request a coarse z-2 cover block first so deep jumps sharpen immediately.
                if (tz >= 16) {
                    const cz = tz - 2;
                    const ctx = tx >> 2;
                    const cty = ty >> 2;
                    if (!this.cache.has(tileKey(cz, ctx, cty))) {
                        this.queueBlock(cz, ctx >> 1, cty >> 1, 0, 2);
                    }
                }
                const dx = tx + 0.5 - cx;
                const dy = ty + 0.5 - cy;
                this.queueBlock(tz, tx >> 1, ty >> 1, dx * dx + dy * dy, priority);
            }
            drawFallbackChain(tx, ty);
        };
        // Pass 1: center-outward visible viewport tiles.
        const visible = [];
        for (let tx = x0; tx <= x1; tx++) {
            for (let ty = y0; ty <= y1; ty++) {
                const dx = tx + 0.5 - cx;
                const dy = ty + 0.5 - cy;
                visible.push({ tx, ty, d2: dx * dx + dy * dy });
            }
        }
        visible.sort((a, b) => a.d2 - b.d2);
        for (const v of visible)
            drawTileOrFallback(v.tx, v.ty, 1);
        // Pass 2: 1-tile perimeter prefetch ring for smooth panning.
        for (let tx = x0 - 1; tx <= x1 + 1; tx++) {
            this.queueTileIfMissing(tz, tx, y0 - 1, cx, cy, n);
            this.queueTileIfMissing(tz, tx, y1 + 1, cx, cy, n);
        }
        for (let ty = y0; ty <= y1; ty++) {
            this.queueTileIfMissing(tz, x0 - 1, ty, cx, cy, n);
            this.queueTileIfMissing(tz, x1 + 1, ty, cx, cy, n);
        }
        this.bgCanvas.style.opacity = '1';
        return animatingFade;
    }
    queueTileIfMissing(z, tx, ty, cx, cy, n) {
        if (tx < 0 || tx >= n || ty < 0 || ty >= n)
            return;
        if (this.cache.has(tileKey(z, tx, ty)))
            return;
        const dx = tx + 0.5 - cx;
        const dy = ty + 0.5 - cy;
        this.queueBlock(z, tx >> 1, ty >> 1, dx * dx + dy * dy, 0);
    }
    queueBlock(z, bx, by, dist2, priority) {
        const key = `b2:${z}/${bx}/${by}`;
        if (this.inFlight.has(key))
            return;
        this.inFlight.add(key);
        if (this.blockQueue.length > 28) {
            const dropped = this.blockQueue.pop();
            if (dropped)
                this.inFlight.delete(dropped.key);
        }
        this.blockQueue.push({ key, z, bx, by, dist2, priority });
        this.blockQueue.sort((a, b) => b.priority - a.priority || a.dist2 - b.dist2);
        this.pumpBlocks();
    }
    pumpBlocks() {
        while (this.activeBlocks < MAX_CONCURRENT_BLOCKS && this.blockQueue.length > 0) {
            const job = this.blockQueue.shift();
            this.activeBlocks++;
            const ctrl = new AbortController();
            this.activeBlockControllers.set(job.key, ctrl);
            void fetch(`/tile_block2/2026/${job.z}/${job.bx}/${job.by}?v=${TILE_EPOCH}`, { signal: ctrl.signal })
                .then((r) => (r.ok ? r.arrayBuffer() : null))
                .then((buf) => {
                if (!buf)
                    return;
                return this.unpackTileBlock(buf, job.z, job.bx, job.by);
            })
                .catch(() => { })
                .finally(() => {
                this.activeBlockControllers.delete(job.key);
                this.activeBlocks--;
                this.inFlight.delete(job.key);
                this.pumpBlocks();
            });
        }
    }
    /** Unpack `/tile_block2` (`[tx:u32, ty:u32, len:u32, webp_bytes]*`). */
    async unpackTileBlock(buf, z, bx, by) {
        const dv = new DataView(buf);
        const bytes = new Uint8Array(buf);
        const found = new Set();
        const tasks = [];
        let off = 0;
        while (off + 12 <= bytes.length) {
            const tx = dv.getUint32(off, true);
            const ty = dv.getUint32(off + 4, true);
            const len = dv.getUint32(off + 8, true);
            off += 12;
            if (off + len > bytes.length)
                break;
            const key = tileKey(z, tx, ty);
            found.add(key);
            if (!this.cache.has(key)) {
                const blob = new Blob([bytes.subarray(off, off + len)], { type: 'image/webp' });
                tasks.push(this.decodeAndStore(key, blob));
            }
            off += len;
        }
        // Mark tiles missing from the 4×4 Hilbert block as misses so we never re-fetch them.
        const x0 = bx * BLOCK_SPAN;
        const y0 = by * BLOCK_SPAN;
        for (let dx = 0; dx < BLOCK_SPAN; dx++) {
            for (let dy = 0; dy < BLOCK_SPAN; dy++) {
                const key = tileKey(z, x0 + dx, y0 + dy);
                if (!found.has(key) && !this.cache.has(key)) {
                    this.putCache(key, { img: null, tex: null, ok: false, miss: true, readyAt: 0 });
                }
            }
        }
        if (tasks.length > 0) {
            await Promise.all(tasks);
            this.onTileReady();
        }
    }
    /** Unpack `/tile_pyramid` or `/tile_shaft` (`[z:u32, tx:u32, ty:u32, len:u32, webp_bytes]*`). */
    async unpackTilePack(buf, _tag) {
        const dv = new DataView(buf);
        const bytes = new Uint8Array(buf);
        const tasks = [];
        let off = 0;
        while (off + 16 <= bytes.length) {
            const z = dv.getUint32(off, true);
            const tx = dv.getUint32(off + 4, true);
            const ty = dv.getUint32(off + 8, true);
            const len = dv.getUint32(off + 12, true);
            off += 16;
            if (off + len > bytes.length)
                break;
            const key = tileKey(z, tx, ty);
            if (!this.cache.has(key)) {
                const blob = new Blob([bytes.subarray(off, off + len)], { type: 'image/webp' });
                tasks.push(this.decodeAndStore(key, blob));
            }
            off += len;
        }
        if (tasks.length > 0) {
            await Promise.all(tasks);
            this.onTileReady();
        }
    }
    async decodeAndStore(key, blob) {
        try {
            const img = await createImageBitmap(blob);
            this.putCache(key, {
                img,
                tex: null,
                ok: true,
                miss: false,
                readyAt: performance.now(),
            });
        }
        catch {
            this.putCache(key, { img: null, tex: null, ok: false, miss: true, readyAt: 0 });
        }
    }
    putCache(key, entry) {
        this.cache.set(key, entry);
        if (this.cache.size <= MAX_TILE_CACHE)
            return;
        // Evict oldest high-zoom tiles first; always retain z <= 14 overview tiles.
        for (const [k, old] of this.cache) {
            if (this.cache.size <= MAX_TILE_CACHE)
                break;
            const z = parseInt(k.slice(0, k.indexOf('/')), 10);
            if (z <= 14)
                continue;
            this.compositor.releaseTile(old);
            this.cache.delete(k);
        }
    }
}
function tileKey(z, x, y) {
    return `${z}/${x}/${y}`;
}
