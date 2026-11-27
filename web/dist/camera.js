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
    touchLastX = 0;
    touchLastY = 0;
    constructor(cam, canvas, hooks) {
        this.cam = cam;
        this.canvas = canvas;
        this.hooks = hooks;
        this.zoomTarget = cam.zoom;
        this.bindPointerEvents();
        this.bindTouchEvents();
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
        this.hooks.onBeforeFlyTo(lon, lat, endZ);
        const endLon = worldToLon(lonToWorld(lon, endZ) + this.hooks.getDrawerOffsetPx(), endZ);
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
            if (e.button !== 0)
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
            if (!this.dragging)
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
            this.stopAnimations();
            if (e.touches.length === 1) {
                this.touchLastX = e.touches[0].clientX;
                this.touchLastY = e.touches[0].clientY;
            }
            else if (e.touches.length === 2) {
                this.pinchDist = Math.hypot(e.touches[0].clientX - e.touches[1].clientX, e.touches[0].clientY - e.touches[1].clientY);
            }
        }, { passive: true });
        this.canvas.addEventListener('touchmove', (e) => {
            e.preventDefault();
            if (e.touches.length === 1) {
                const dx = e.touches[0].clientX - this.touchLastX;
                const dy = e.touches[0].clientY - this.touchLastY;
                this.touchLastX = e.touches[0].clientX;
                this.touchLastY = e.touches[0].clientY;
                this.panBy(dx, dy);
                this.hooks.onMove();
            }
            else if (e.touches.length === 2) {
                const dist = Math.hypot(e.touches[0].clientX - e.touches[1].clientX, e.touches[0].clientY - e.touches[1].clientY);
                if (this.pinchDist > 0) {
                    const cx = (e.touches[0].clientX + e.touches[1].clientX) / 2;
                    const cy = (e.touches[0].clientY + e.touches[1].clientY) / 2;
                    this.setZoomAround(this.cam.zoom + Math.log2(dist / this.pinchDist), cx, cy);
                    this.hooks.onMove();
                }
                this.pinchDist = dist;
            }
        }, { passive: false });
        this.canvas.addEventListener('touchend', () => {
            this.pinchDist = 0;
            this.hooks.onIdle();
        });
    }
}
