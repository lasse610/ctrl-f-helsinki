/**
 * Ctrl+F Helsinki — Top-level application wiring.
 *
 * Strict module DAG:
 *   types.ts → geo.ts → api.ts / gl.ts / tiles.ts / overlay.ts / camera.ts / modals.ts → main.ts
 */
import { applyThumb, fetchPickObject, fetchSearch, fetchViewMatches, fetchViewportPolys, prefetchThumbs, } from './api.js';
import { CameraController } from './camera.js';
import { llToScreen, mercViewportOffset, screenToLL, STARTERS, targetZoomForArea } from './geo.js';
import { AerialCompositor, HeatRenderer } from './gl.js';
import { AuditModal } from './modals.js';
import { drawOverlay, hitTestMatch, hitTestViewportPoly, updateScaleBar, } from './overlay.js';
import { TileManager } from './tiles.js';
const CONF = window.CTRLF_CONF;
const [B0, A0, B1, A1] = CONF.bounds;
function el(id) {
    return document.getElementById(id);
}
// ── DOM References ────────────────────────────────────────────────────────────
const mapWrap = el('mapwrap');
const bgCanvas = el('bgcv');
const bgCtx = bgCanvas.getContext('2d');
const aerialCanvas = el('aerialcv');
const glCanvas = el('glcv');
const overlayCanvas = el('mapcv');
const overlayCtx = overlayCanvas.getContext('2d');
const cmdBar = el('cmdbar');
const txtInput = el('txt');
const matchNav = el('matchnav');
const matchPos = el('matchpos');
const clearBtn = el('cmdclear');
const quickRow = el('quickrow');
const statusRow = el('statusrow');
const stJoin = el('stJoin');
const stJoinL = el('stJoinL');
const stJoinRel = el('stJoinRel');
const stJoinR = el('stJoinR');
const stInView = el('stInView');
const stDrawerBtn = el('stDrawer');
const stCountBtn = el('stCount');
const exStrip = el('exstrip');
const drawer = el('drawer');
const drawerTitle = el('dtitle');
const drawerBody = el('dbody');
const shownCnt = el('shownCnt');
const thSlider = el('th');
const thLabel = el('thv');
const hoverPill = el('hoverpill');
const toastEl = el('toast');
const mapPop = el('mappop');
const mpImg = el('mpImg');
const mpLbl = el('mpLbl');
const scaleLine = el('scaleline');
const scaleTxt = el('scaletxt');
// ── Application State ─────────────────────────────────────────────────────────
const cam = {
    lon: (B0 + B1) / 2,
    lat: (A0 + A1) / 2,
    zoom: 11.4,
    width: window.innerWidth,
    height: window.innerHeight,
};
let activeSid = '';
let lastText = '';
let posIds = [];
let negIds = [];
let rareMode = false;
let isProb = false;
let threshold = 0.5;
let suggestedTh = 0.5;
let serverTotalMatches = 0;
let candidates = [];
let viewCandidates = [];
let anchors = [];
let joinMeta = null;
let heatF32 = new Float32Array(0);
let heatCount = 0;
let activeMatchIdx = -1;
let hoveredMatch = null;
let hoveredVpObj = null;
let popTarget = null;
let vpPolys = [];
let vpSig = '';
let viewMatchSig = '';
let lastStatusSig = '';
let searchAbort = null;
let vpAbort = null;
let viewMatchAbort = null;
let vpTimer = null;
let viewMatchTimer = null;
let toastTimer = null;
// ── Render Loop & Subsystems ──────────────────────────────────────────────────
let rafPending = false;
function scheduleDraw() {
    if (rafPending)
        return;
    rafPending = true;
    requestAnimationFrame(renderFrame);
}
const aerialCompositor = new AerialCompositor(aerialCanvas);
const heatRenderer = new HeatRenderer(glCanvas);
const tileManager = new TileManager(aerialCompositor, bgCanvas, bgCtx, CONF.selfHostedMaxZ || 0, CONF.border, scheduleDraw);
const camera = new CameraController(cam, overlayCanvas, {
    onMove: scheduleDraw,
    onIdle: scheduleViewportFetches,
    onDragStart: closeMapPop,
    onHover: handleMapHover,
    onClick: (sx, sy) => void handleMapClick(sx, sy),
    onBeforeFlyTo: (lon, lat, endZ) => {
        tileManager.abortPendingBlocks();
        if (endZ >= 15)
            tileManager.preloadShaft(lon, lat, Math.ceil(endZ) + 1);
    },
    getDrawerOffsetPx: () => (drawer.classList.contains('open') ? 160 : 0),
});
const auditModal = new AuditModal({
    getQuery: currentQuery,
    getSid: () => activeSid,
    hasActiveSearch,
    onApplyFeedback: async (pos, neg) => {
        for (const id of pos) {
            if (!posIds.includes(id))
                posIds.push(id);
            negIds = negIds.filter((x) => x !== id);
        }
        for (const id of neg) {
            if (!negIds.includes(id))
                negIds.push(id);
            posIds = posIds.filter((x) => x !== id);
        }
        renderExampleStrip();
        await runSearch({ autoFly: false });
    },
    onToast: showToast,
});
function currentQuery() {
    return { text: lastText, posIds, negIds, rare: rareMode };
}
function hasActiveSearch() {
    return Boolean(lastText || posIds.length > 0 || rareMode);
}
function itemScore(item) {
    return isProb && item.prob !== null ? item.prob : item.score;
}
function formatScore(val) {
    if (isProb)
        return `${Math.round(val * 100)}%`;
    if (rareMode)
        return `d=${Math.round(val)}`;
    return `${val.toFixed(1)}σ`;
}
function visibleMatches() {
    const byId = new Map();
    for (const c of candidates) {
        if (itemScore(c) >= threshold)
            byId.set(c.id, c);
    }
    for (const c of viewCandidates) {
        if (itemScore(c) >= threshold && !byId.has(c.id))
            byId.set(c.id, c);
    }
    return [...byId.values()];
}
function showToast(msg) {
    toastEl.textContent = msg;
    toastEl.classList.add('show');
    if (toastTimer !== null)
        window.clearTimeout(toastTimer);
    toastTimer = window.setTimeout(() => toastEl.classList.remove('show'), 2100);
}
function renderFrame(now) {
    rafPending = false;
    const fading = tileManager.draw(cam, now);
    heatRenderer.draw(cam, threshold);
    const matches = visibleMatches();
    drawOverlay(overlayCtx, {
        cam,
        border: CONF.border,
        matches,
        anchors,
        joinMeta,
        activeMatchId: activeMatchIdx >= 0 ? matches[activeMatchIdx]?.id ?? -1 : -1,
        hoveredMatchId: hoveredMatch?.id ?? -1,
        popTargetId: popTarget?.id ?? -1,
        hoveredVpObj,
        posIds,
        negIds,
    });
    updateScaleBar(cam, scaleLine, scaleTxt);
    syncTopBar(false);
    if (fading)
        scheduleDraw();
}
function resize() {
    const dpr = window.devicePixelRatio || 1;
    cam.width = mapWrap.clientWidth;
    cam.height = mapWrap.clientHeight;
    const pw = Math.round(cam.width * dpr);
    const ph = Math.round(cam.height * dpr);
    bgCanvas.width = pw;
    bgCanvas.height = ph;
    bgCtx.setTransform(dpr, 0, 0, dpr, 0, 0);
    overlayCanvas.width = pw;
    overlayCanvas.height = ph;
    overlayCtx.setTransform(dpr, 0, 0, dpr, 0, 0);
    aerialCompositor.resize(pw, ph, dpr);
    heatRenderer.resize(pw, ph);
    tileManager.invalidateBasemap();
    scheduleDraw();
}
// ── Viewport Polygons & Viewport Matches ──────────────────────────────────────
function scheduleViewportFetches() {
    if (vpTimer !== null)
        window.clearTimeout(vpTimer);
    vpTimer = window.setTimeout(() => void refreshViewportPolys(), 130);
    if (viewMatchTimer !== null)
        window.clearTimeout(viewMatchTimer);
    viewMatchTimer = window.setTimeout(() => void refreshViewMatches(), 160);
}
async function refreshViewportPolys() {
    if (cam.zoom < 17.6) {
        if (vpPolys.length > 0) {
            vpPolys = [];
            hoveredVpObj = null;
            scheduleDraw();
        }
        return;
    }
    const [l0, a1] = screenToLL(cam, 0, 0);
    const [l1, a0] = screenToLL(cam, cam.width, cam.height);
    const sig = `${l0.toFixed(4)},${a0.toFixed(4)},${l1.toFixed(4)},${a1.toFixed(4)}`;
    if (sig === vpSig)
        return;
    vpSig = sig;
    vpAbort?.abort();
    vpAbort = new AbortController();
    try {
        vpPolys = await fetchViewportPolys(l0, a0, l1, a1, vpAbort.signal);
        scheduleDraw();
    }
    catch {
        // Aborted or transient network error.
    }
}
async function refreshViewMatches() {
    if (!activeSid || cam.zoom < 14.5) {
        if (viewCandidates.length > 0) {
            viewCandidates = [];
            scheduleDraw();
        }
        return;
    }
    const [l0, a1] = screenToLL(cam, 0, 0);
    const [l1, a0] = screenToLL(cam, cam.width, cam.height);
    const sig = `${activeSid}|${threshold.toFixed(2)}|${l0.toFixed(4)},${a0.toFixed(4)},${l1.toFixed(4)},${a1.toFixed(4)}`;
    if (sig === viewMatchSig)
        return;
    viewMatchSig = sig;
    viewMatchAbort?.abort();
    viewMatchAbort = new AbortController();
    try {
        viewCandidates = await fetchViewMatches(activeSid, l0, a0, l1, a1, threshold, viewMatchAbort.signal);
        syncTopBar();
        scheduleDraw();
    }
    catch {
        // Aborted or transient network error.
    }
}
async function runSearch(opts = {}) {
    if (!hasActiveSearch()) {
        clearSearch();
        return;
    }
    searchAbort?.abort();
    searchAbort = new AbortController();
    cmdBar.classList.add('busy');
    try {
        const { meta, heatF32: nextHeat, heatCount: nextCount } = await fetchSearch(currentQuery(), searchAbort.signal);
        activeSid = meta.sid;
        isProb = meta.is_prob;
        suggestedTh = meta.suggested_th;
        serverTotalMatches = meta.total_matches;
        candidates = meta.candidates;
        viewCandidates = [];
        viewMatchSig = '';
        anchors = meta.anchors ?? [];
        joinMeta = meta.join ?? null;
        heatF32 = nextHeat;
        heatCount = nextCount;
        activeMatchIdx = -1;
        auditModal.resetSession();
        if (isProb) {
            thSlider.min = '0.05';
            thSlider.max = '0.99';
            thSlider.step = '0.01';
            threshold = Math.max(0.05, Math.min(0.99, meta.suggested_th));
            thSlider.value = threshold.toFixed(2);
        }
        else {
            const lo = Number(Math.min(meta.min_score, meta.suggested_th * 0.5).toFixed(1));
            const hi = Math.max(lo + 0.5, Number(meta.max_score.toFixed(1)));
            thSlider.min = String(lo);
            thSlider.max = String(hi);
            thSlider.step = '0.1';
            threshold = Math.max(lo, Math.min(hi, meta.suggested_th));
            thSlider.value = threshold.toFixed(1);
        }
        thLabel.textContent = formatScore(threshold);
        heatRenderer.upload(heatF32, heatCount);
        void prefetchThumbs(candidates.slice(0, 80).map((c) => c.id));
        syncTopBar(true);
        renderDrawer();
        scheduleDraw();
        if (opts.flyTarget) {
            camera.flyTo(opts.flyTarget[0], opts.flyTarget[1], opts.flyTarget[2], 620);
        }
        else if (opts.autoFly !== false &&
            candidates.length > 0 &&
            (cam.zoom < 13.5 || countInView() === 0)) {
            const top = candidates[0];
            camera.flyTo(top.lon, top.lat, targetZoomForArea(top.area), 620);
        }
        else {
            void refreshViewMatches();
            scheduleViewportFetches();
        }
    }
    catch (err) {
        if (err.name !== 'AbortError') {
            showToast('Search failed — please retry');
        }
    }
    finally {
        cmdBar.classList.remove('busy');
    }
}
function clearSearch() {
    searchAbort?.abort();
    activeSid = '';
    lastText = '';
    posIds = [];
    negIds = [];
    rareMode = false;
    candidates = [];
    viewCandidates = [];
    anchors = [];
    joinMeta = null;
    heatF32 = new Float32Array(0);
    heatCount = 0;
    serverTotalMatches = 0;
    activeMatchIdx = -1;
    hoveredMatch = null;
    txtInput.value = '';
    heatRenderer.clear();
    closeMapPop();
    setDrawerOpen(false);
    auditModal.resetSession();
    renderExampleStrip();
    syncTopBar(true);
    scheduleDraw();
}
// ── Top Bar, Status Pill, Drawer & Popover ────────────────────────────────────
function countInView() {
    let matchesInView = 0;
    for (const m of visibleMatches()) {
        const [sx, sy] = llToScreen(cam, m.lon, m.lat);
        if (sx >= 0 && sx <= cam.width && sy >= 0 && sy <= cam.height)
            matchesInView++;
    }
    if (heatCount === 0)
        return matchesInView;
    const { worldPx, ox, oy } = mercViewportOffset(cam);
    let heatInView = 0;
    for (let i = 0; i < heatCount; i++) {
        if (heatF32[i * 3 + 2] < threshold)
            continue;
        const sx = heatF32[i * 3] * worldPx + ox;
        const sy = heatF32[i * 3 + 1] * worldPx + oy;
        if (sx >= 0 && sx <= cam.width && sy >= 0 && sy <= cam.height)
            heatInView++;
    }
    return Math.max(heatInView, matchesInView);
}
function countTotalMatches(matches) {
    let heatAbove = 0;
    for (let i = 0; i < heatCount; i++) {
        if (heatF32[i * 3 + 2] >= threshold)
            heatAbove++;
    }
    const atDefault = Math.abs(threshold - suggestedTh) < 1e-3;
    return Math.max(heatAbove, matches.length, atDefault ? serverTotalMatches : 0);
}
/** Dirty-checked status bar update using `.textContent` only (zero XSS, zero 60 FPS DOM churn). */
function syncTopBar(force = false) {
    const active = hasActiveSearch();
    const matches = active ? visibleMatches() : [];
    const inView = active ? countInView() : 0;
    const total = active ? Math.max(inView, countTotalMatches(matches)) : 0;
    const drawerOpen = drawer.classList.contains('open');
    const joinSig = joinMeta ? `${joinMeta.lhs}|${joinMeta.rel}|${joinMeta.dist_m}|${joinMeta.rhs}` : '';
    const sig = `${active}|${matches.length}|${total}|${activeMatchIdx}|${inView}|${drawerOpen}|${joinSig}`;
    if (!force && sig === lastStatusSig)
        return;
    lastStatusSig = sig;
    quickRow.classList.toggle('hide', active);
    clearBtn.classList.toggle('on', active || txtInput.value.length > 0);
    matchNav.classList.toggle('on', active && matches.length > 0);
    statusRow.classList.toggle('on', active);
    if (!active)
        return;
    matchPos.textContent =
        activeMatchIdx >= 0 ? `${activeMatchIdx + 1}/${matches.length}` : total.toLocaleString();
    if (joinMeta) {
        stJoin.style.display = 'inline-flex';
        stJoinL.textContent = joinMeta.lhs;
        stJoinRel.textContent =
            joinMeta.rel === 'inside' ? 'inside' : `${joinMeta.rel} ${Math.round(joinMeta.dist_m)} m`;
        stJoinR.textContent = joinMeta.rhs;
    }
    else {
        stJoin.style.display = 'none';
    }
    stInView.textContent = inView.toLocaleString();
    stDrawerBtn.classList.toggle('on', drawerOpen);
}
function renderExampleStrip() {
    exStrip.innerHTML = '';
    const items = [
        ...posIds.map((id) => ({ id, neg: false })),
        ...negIds.map((id) => ({ id, neg: true })),
    ];
    exStrip.classList.toggle('has', items.length > 0);
    if (items.length === 0)
        return;
    void prefetchThumbs(items.map((x) => x.id));
    for (const item of items) {
        const chip = document.createElement('div');
        chip.className = 'exchip' + (item.neg ? ' neg' : '');
        chip.title = item.neg ? 'Remove negative example' : 'Remove positive example';
        const img = document.createElement('img');
        img.alt = '';
        applyThumb(img, item.id);
        const x = document.createElement('span');
        x.className = 'x';
        x.textContent = '×';
        chip.append(img, x);
        chip.onclick = () => {
            if (item.neg)
                negIds = negIds.filter((id) => id !== item.id);
            else
                posIds = posIds.filter((id) => id !== item.id);
            renderExampleStrip();
            void runSearch({ autoFly: false });
        };
        exStrip.appendChild(chip);
    }
}
function setDrawerOpen(open) {
    drawer.classList.toggle('open', open);
    if (open)
        renderDrawer();
    syncTopBar(true);
}
function renderDrawer() {
    const matches = visibleMatches();
    const total = Math.max(countInView(), countTotalMatches(matches));
    drawerTitle.textContent = rareMode ? 'Rare Objects' : lastText || 'Visual Search';
    shownCnt.textContent =
        total > matches.length
            ? `${total.toLocaleString()} matches`
            : `${matches.length.toLocaleString()} shown`;
    thLabel.textContent = formatScore(threshold);
    if (!drawer.classList.contains('open'))
        return;
    drawerBody.innerHTML = '';
    const grid = document.createElement('div');
    grid.className = 'grid';
    const top = matches.slice(0, 80);
    void prefetchThumbs(top.map((m) => m.id));
    for (let idx = 0; idx < top.length; idx++) {
        const m = top[idx];
        const card = document.createElement('div');
        card.className = 'card' + (idx === activeMatchIdx ? ' cur' : '');
        const img = document.createElement('img');
        img.alt = '';
        img.loading = 'lazy';
        applyThumb(img, m.id);
        const acts = document.createElement('div');
        acts.className = 'acts';
        const btnPos = document.createElement('button');
        btnPos.className = 'act p';
        btnPos.textContent = '+';
        btnPos.title = 'More like this';
        btnPos.onclick = (e) => {
            e.stopPropagation();
            addFeedback(m.id, true);
        };
        const btnNeg = document.createElement('button');
        btnNeg.className = 'act n';
        btnNeg.textContent = '−';
        btnNeg.title = 'Exclude false positive';
        btnNeg.onclick = (e) => {
            e.stopPropagation();
            addFeedback(m.id, false);
        };
        acts.append(btnPos, btnNeg);
        const meta = document.createElement('div');
        meta.className = 'meta';
        const scSpan = document.createElement('span');
        scSpan.textContent = formatScore(itemScore(m));
        const arSpan = document.createElement('span');
        arSpan.textContent = `${Math.round(m.area)} m²`;
        meta.append(scSpan, arSpan);
        card.append(img, acts, meta);
        card.onclick = () => {
            activeMatchIdx = idx;
            camera.flyTo(m.lon, m.lat, targetZoomForArea(m.area), 500);
            renderDrawer();
            syncTopBar(true);
        };
        grid.appendChild(card);
    }
    drawerBody.appendChild(grid);
}
function stepMatch(delta) {
    const matches = visibleMatches();
    if (matches.length === 0)
        return;
    activeMatchIdx = (activeMatchIdx + delta + matches.length) % matches.length;
    const target = matches[activeMatchIdx];
    camera.flyTo(target.lon, target.lat, targetZoomForArea(target.area), 480);
    if (drawer.classList.contains('open'))
        renderDrawer();
    syncTopBar(true);
}
function addFeedback(id, positive) {
    rareMode = false;
    if (positive) {
        if (!posIds.includes(id))
            posIds.push(id);
        negIds = negIds.filter((x) => x !== id);
        showToast('Added + Yes example');
    }
    else {
        if (!negIds.includes(id))
            negIds.push(id);
        posIds = posIds.filter((x) => x !== id);
        showToast('Excluded − No example');
    }
    renderExampleStrip();
    void runSearch({ autoFly: false });
}
function openMapPop(target, sx, sy) {
    popTarget = target;
    applyThumb(mpImg, target.id);
    const scorePart = 'score' in target ? ` · ${formatScore(itemScore(target))}` : '';
    mpLbl.textContent = `${Math.round(target.area)} m²${scorePart}`;
    mapPop.style.left = `${Math.max(140, Math.min(cam.width - 140, sx))}px`;
    mapPop.style.top = `${Math.max(76, sy - 14)}px`;
    mapPop.style.display = 'flex';
    scheduleDraw();
}
function closeMapPop() {
    if (!popTarget)
        return;
    popTarget = null;
    mapPop.style.display = 'none';
    scheduleDraw();
}
function handleMapHover(sx, sy, onCanvas) {
    if (!onCanvas) {
        hoverPill.style.display = 'none';
        return;
    }
    const mHit = hitTestMatch(cam, visibleMatches(), sx, sy);
    const [lon, lat] = screenToLL(cam, sx, sy);
    const vpHit = mHit ? null : hitTestViewportPoly(cam, vpPolys, lon, lat);
    if (mHit?.id !== hoveredMatch?.id || vpHit?.id !== hoveredVpObj?.id) {
        hoveredMatch = mHit;
        hoveredVpObj = vpHit;
        overlayCanvas.classList.toggle('snap', Boolean(mHit || vpHit));
        scheduleDraw();
    }
    const hovered = mHit ?? vpHit;
    if (hovered) {
        hoverPill.textContent = mHit
            ? `${formatScore(itemScore(mHit))} · ${Math.round(mHit.area)} m²`
            : `${Math.round(hovered.area)} m² · click to search`;
        hoverPill.style.left = `${sx + 14}px`;
        hoverPill.style.top = `${sy - 12}px`;
        hoverPill.style.display = 'block';
    }
    else {
        hoverPill.style.display = 'none';
    }
}
async function handleMapClick(sx, sy) {
    const mHit = hitTestMatch(cam, visibleMatches(), sx, sy);
    if (mHit) {
        openMapPop(mHit, sx, sy);
        return;
    }
    const [lon, lat] = screenToLL(cam, sx, sy);
    const vpHit = hitTestViewportPoly(cam, vpPolys, lon, lat);
    if (vpHit) {
        openMapPop(vpHit, sx, sy);
        return;
    }
    if (cam.zoom >= 15.8) {
        const picked = await fetchPickObject(lon, lat);
        if (picked)
            openMapPop(picked, sx, sy);
    }
}
// ── UI Event Bindings ─────────────────────────────────────────────────────────
function initStarterPills() {
    quickRow.innerHTML = '';
    for (const s of STARTERS) {
        const btn = document.createElement('button');
        btn.className = 'qpill';
        btn.textContent = s.label;
        btn.onclick = () => {
            posIds = [];
            negIds = [];
            rareMode = Boolean(s.rare);
            lastText = s.q ?? '';
            txtInput.value = s.rare ? 'rare objects' : lastText;
            renderExampleStrip();
            void runSearch({ flyTarget: s.fly });
        };
        quickRow.appendChild(btn);
    }
}
txtInput.addEventListener('input', () => {
    clearBtn.classList.toggle('on', hasActiveSearch() || txtInput.value.length > 0);
});
txtInput.addEventListener('keydown', (e) => {
    if (e.key !== 'Enter')
        return;
    e.preventDefault();
    const typed = txtInput.value.trim();
    if (!typed) {
        clearSearch();
        return;
    }
    if (typed === lastText && hasActiveSearch() && !rareMode) {
        stepMatch(e.shiftKey ? -1 : 1);
        return;
    }
    rareMode = false;
    lastText = typed;
    void runSearch({ autoFly: true });
});
el('prevMatch').onclick = () => stepMatch(-1);
el('nextMatch').onclick = () => stepMatch(1);
clearBtn.onclick = () => clearSearch();
stDrawerBtn.onclick = () => setDrawerOpen(!drawer.classList.contains('open'));
stCountBtn.onclick = () => auditModal.open('cnt');
el('btnCloseDrawer').onclick = () => setDrawerOpen(false);
el('openRefine').onclick = () => auditModal.open('ref');
el('openCount').onclick = () => auditModal.open('cnt');
thSlider.addEventListener('input', () => {
    threshold = parseFloat(thSlider.value);
    thLabel.textContent = formatScore(threshold);
    renderDrawer();
    syncTopBar(true);
    scheduleDraw();
    scheduleViewportFetches();
});
el('zin').onclick = () => camera.glideZoom(1.0, cam.width / 2, cam.height / 2);
el('zout').onclick = () => camera.glideZoom(-1.0, cam.width / 2, cam.height / 2);
for (const btn of document.querySelectorAll('#lookpill button')) {
    btn.onclick = () => {
        aerialCompositor.setLook(btn.dataset.lk);
        for (const b of document.querySelectorAll('#lookpill button')) {
            b.classList.toggle('on', b === btn);
        }
    };
}
el('mpPos').onclick = (e) => {
    e.stopPropagation();
    if (!popTarget)
        return;
    const id = popTarget.id;
    closeMapPop();
    addFeedback(id, true);
};
el('mpNeg').onclick = (e) => {
    e.stopPropagation();
    if (!popTarget)
        return;
    const id = popTarget.id;
    closeMapPop();
    addFeedback(id, false);
};
el('mpNew').onclick = (e) => {
    e.stopPropagation();
    if (!popTarget)
        return;
    const id = popTarget.id;
    rareMode = false;
    posIds = [id];
    negIds = [];
    lastText = '';
    txtInput.value = '';
    closeMapPop();
    renderExampleStrip();
    void runSearch({ autoFly: false });
};
el('mpClose').onclick = (e) => {
    e.stopPropagation();
    closeMapPop();
};
window.addEventListener('keydown', (e) => {
    if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === 'f') {
        e.preventDefault();
        txtInput.focus();
        txtInput.select();
        return;
    }
    if (e.key === 'Escape') {
        if (auditModal.isOpen())
            auditModal.close();
        else if (popTarget)
            closeMapPop();
        else if (hasActiveSearch())
            clearSearch();
        return;
    }
    if (e.key === 'Tab' && hasActiveSearch() && !auditModal.isOpen()) {
        e.preventDefault();
        setDrawerOpen(!drawer.classList.contains('open'));
        return;
    }
    if (e.key === '/' && document.activeElement !== txtInput) {
        e.preventDefault();
        txtInput.focus();
    }
});
window.addEventListener('resize', resize);
// ── Boot ──────────────────────────────────────────────────────────────────────
aerialCompositor.setLook('crisp');
initStarterPills();
resize();
tileManager.preloadOverview();
const initialQuery = new URLSearchParams(window.location.search).get('q');
if (initialQuery) {
    lastText = initialQuery.trim();
    txtInput.value = lastText;
    void runSearch({ autoFly: true });
}
