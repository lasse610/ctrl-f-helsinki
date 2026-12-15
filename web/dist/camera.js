/**
 * Map camera controller: smooth `flyTo`, wheel zoom glide, mouse drag/dblclick,
 * and touch pan + pinch-to-zoom.
 */
import { latToWorld, llToScreen, lonToWorld, MAX_ZOOM, MIN_ZOOM, screenToLL, worldToLat, worldToLon, } from './geo.js';
export class CameraController {
    cam;
    canvas;
    hooks;
    flyRaf = 0;
    zoomGlideRaf = 0;
    zoomTarget;
    zoomAnchorX = 0;
    zoomAnchorY = 0;
    dragging = false;
    moved = false;
    dragStartX = 0;
    dragStartY = 0;
    dragLastX = 0;
    dragLastY = 0;
    pinchDist = 0;
    pinchCx = 0;
    pinchCy = 0;
    touchStartX = 0;
    touchStartY = 0;
    touchLastX = 0;
    touchLastY = 0;
    touchMoved = false;
    wasPinching = false;
    lastTouchAt = -1e9;
    constructor(cam, canvas, hooks) {
        this.cam = cam;
        this.canvas = canvas;
        this.hooks = hooks;
        this.zoomTarget = cam.zoom;
        this.bindPointerEvents();
        this.bindTouchEvents();
    }
    isFlying() {
        return this.flyRaf !== 0;
    }
    stopAnimations() {
        if (this.flyRaf) {
            cancelAnimationFrame(this.flyRaf);
            this.flyRaf = 0;
        }
        if (this.zoomGlideRaf) {
            cancelAnimationFrame(this.zoomGlideRaf);
            this.zoomGlideRaf = 0;
        }
    }
    setZoomAround(nextZoom, sx, sy) {
        const [lonBefore, latBefore] = screenToLL(this.cam, sx, sy);
        this.cam.zoom = Math.max(MIN_ZOOM, Math.min(MAX_ZOOM, nextZoom));
        const [nx, ny] = llToScreen(this.cam, lonBefore, latBefore);
        this.cam.lon = worldToLon(lonToWorld(this.cam.lon, this.cam.zoom) + (nx - sx), this.cam.zoom);
        this.cam.lat = worldToLat(latToWorld(this.cam.lat, this.cam.zoom) + (ny - sy), this.cam.zoom);
    }
    glideZoom(deltaZ, sx, sy) {
        if (this.flyRaf) {
            cancelAnimationFrame(this.flyRaf);
            this.flyRaf = 0;
        }
        this.zoomAnchorX = sx;
        this.zoomAnchorY = sy;
        const base = this.zoomGlideRaf ? this.zoomTarget : this.cam.zoom;
        this.zoomTarget = Math.max(MIN_ZOOM, Math.min(MAX_ZOOM, base + deltaZ));
        if (this.zoomGlideRaf)
            return;
        const step = () => {
            const diff = this.zoomTarget - this.cam.zoom;
            if (Math.abs(diff) < 0.004) {
                this.setZoomAround(this.zoomTarget, this.zoomAnchorX, this.zoomAnchorY);
                this.zoomGlideRaf = 0;
                this.hooks.onMove();
                this.hooks.onIdle();
                return;
            }
            this.setZoomAround(this.cam.zoom + diff * 0.28, this.zoomAnchorX, this.zoomAnchorY);
            this.hooks.onMove();
            this.zoomGlideRaf = requestAnimationFrame(step);
        };
        this.zoomGlideRaf = requestAnimationFrame(step);
    }
    flyTo(lon, lat, targetZoom, durationMs = 460) {
        this.stopAnimations();
        const endZ = targetZoom !== undefined ? Math.max(MIN_ZOOM, Math.min(MAX_ZOOM, targetZoom)) : this.cam.zoom;
        const endLon = worldToLon(lonToWorld(lon, endZ) + this.hooks.getDrawerOffsetPx(), endZ);
        this.hooks.onBeforeFlyTo(endLon, lat, endZ);
        const startLon = this.cam.lon;
        const startLat = this.cam.lat;
        const startZ = this.cam.zoom;
        const t0 = performance.now();
        const step = (now) => {
            const t = Math.min(1, (now - t0) / durationMs);
            const ease = 1 - Math.pow(1 - t, 3);
            this.cam.lon = startLon + (endLon - startLon) * ease;
            this.cam.lat = startLat + (lat - startLat) * ease;
            this.cam.zoom = startZ + (endZ - startZ) * ease;
            this.hooks.onMove();
            if (t < 1) {
                this.flyRaf = requestAnimationFrame(step);
            }
            else {
                this.flyRaf = 0;
                this.hooks.onIdle();
            }
        };
        this.flyRaf = requestAnimationFrame(step);
    }
    panBy(dx, dy) {
        this.cam.lon = worldToLon(lonToWorld(this.cam.lon, this.cam.zoom) - dx, this.cam.zoom);
        this.cam.lat = worldToLat(latToWorld(this.cam.lat, this.cam.zoom) - dy, this.cam.zoom);
    }
    bindPointerEvents() {
        this.canvas.addEventListener('mousedown', (e) => {
            if (e.button !== 0 || performance.now() - this.lastTouchAt < 600)
                return;
            this.stopAnimations();
            this.dragging = true;
            this.moved = false;
            this.dragStartX = this.dragLastX = e.clientX;
            this.dragStartY = this.dragLastY = e.clientY;
            this.canvas.classList.add('drag');
            this.hooks.onDragStart();
        });
        window.addEventListener('mousemove', (e) => {
            if (performance.now() - this.lastTouchAt < 600)
                return;
            if (this.dragging) {
                const dx = e.clientX - this.dragLastX;
                const dy = e.clientY - this.dragLastY;
                this.dragLastX = e.clientX;
                this.dragLastY = e.clientY;
                if (Math.hypot(e.clientX - this.dragStartX, e.clientY - this.dragStartY) > 4) {
                    this.moved = true;
                }
                this.panBy(dx, dy);
                this.hooks.onMove();
                return;
            }
            this.hooks.onHover(e.clientX, e.clientY, e.target === this.canvas);
        });
        window.addEventListener('mouseup', (e) => {
            if (performance.now() - this.lastTouchAt < 600 || !this.dragging)
                return;
            this.dragging = false;
            this.canvas.classList.remove('drag');
            if (this.moved)
                this.hooks.onIdle();
            else
                this.hooks.onClick(e.clientX, e.clientY);
        });
        this.canvas.addEventListener('dblclick', (e) => {
            e.preventDefault();
            this.glideZoom(1.4, e.clientX, e.clientY);
        });
        this.canvas.addEventListener('wheel', (e) => {
            e.preventDefault();
            const scale = e.ctrlKey ? -0.015 : -0.0024;
            this.glideZoom(Math.max(-1.2, Math.min(1.2, e.deltaY * scale)), e.clientX, e.clientY);
        }, { passive: false });
    }
    bindTouchEvents() {
        this.canvas.addEventListener('touchstart', (e) => {
            this.lastTouchAt = performance.now();
            this.stopAnimations();
            this.hooks.onDragStart();
            if (e.touches.length === 1) {
                this.touchStartX = this.touchLastX = e.touches[0].clientX;
                this.touchStartY = this.touchLastY = e.touches[0].clientY;
                this.touchMoved = false;
                this.wasPinching = false;
                this.pinchDist = 0;
            }
            else if (e.touches.length >= 2) {
                this.pinchDist = Math.hypot(e.touches[0].clientX - e.touches[1].clientX, e.touches[0].clientY - e.touches[1].clientY);
                this.pinchCx = (e.touches[0].clientX + e.touches[1].clientX) / 2;
                this.pinchCy = (e.touches[0].clientY + e.touches[1].clientY) / 2;
                this.wasPinching = true;
                this.touchMoved = true;
            }
        }, { passive: true });
        this.canvas.addEventListener('touchmove', (e) => {
            this.lastTouchAt = performance.now();
            e.preventDefault();
            if (e.touches.length === 1) {
                const x = e.touches[0].clientX;
                const y = e.touches[0].clientY;
                const dx = x - this.touchLastX;
                const dy = y - this.touchLastY;
                this.touchLastX = x;
                this.touchLastY = y;
                if (Math.hypot(x - this.touchStartX, y - this.touchStartY) > 6) {
                    this.touchMoved = true;
                }
                this.panBy(dx, dy);
                this.hooks.onMove();
            }
            else if (e.touches.length >= 2) {
                const dist = Math.hypot(e.touches[0].clientX - e.touches[1].clientX, e.touches[0].clientY - e.touches[1].clientY);
                const cx = (e.touches[0].clientX + e.touches[1].clientX) / 2;
                const cy = (e.touches[0].clientY + e.touches[1].clientY) / 2;
                if (this.pinchDist > 4 && dist > 4) {
                    this.panBy(cx - this.pinchCx, cy - this.pinchCy);
                    this.setZoomAround(this.cam.zoom + Math.log2(dist / this.pinchDist), cx, cy);
                    this.hooks.onMove();
                }
                this.pinchDist = dist;
                this.pinchCx = cx;
                this.pinchCy = cy;
                this.wasPinching = true;
                this.touchMoved = true;
            }
        }, { passive: false });
        const onTouchEnd = (e) => {
            this.lastTouchAt = performance.now();
            if (e.touches.length === 1) {
                // Re-anchor remaining finger so lifting 1 of 2 fingers never teleports the map.
                this.touchLastX = e.touches[0].clientX;
                this.touchLastY = e.touches[0].clientY;
                this.pinchDist = 0;
                return;
            }
            if (e.touches.length >= 2) {
                this.pinchDist = Math.hypot(e.touches[0].clientX - e.touches[1].clientX, e.touches[0].clientY - e.touches[1].clientY);
                this.pinchCx = (e.touches[0].clientX + e.touches[1].clientX) / 2;
                this.pinchCy = (e.touches[0].clientY + e.touches[1].clientY) / 2;
                return;
            }
            this.pinchDist = 0;
            if (!this.touchMoved && !this.wasPinching) {
                this.hooks.onClick(this.touchStartX, this.touchStartY);
            }
            else {
                this.hooks.onIdle();
            }
            this.wasPinching = false;
        };
        this.canvas.addEventListener('touchend', onTouchEnd);
        this.canvas.addEventListener('touchcancel', onTouchEnd);
    }
}
