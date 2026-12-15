/**
 * Ctrl+F Helsinki — Top-level application wiring.
 *
 * Strict module DAG:
 *   types.ts → geo.ts → api.ts / gl.ts / tiles.ts / overlay.ts / camera.ts / modals.ts / viewport.ts → main.ts
 */
import { applyThumb, fetchPickObject, fetchSearch, prefetchThumbs, } from './api.js';
import { CameraController } from './camera.js';
import { isMobileViewport, llToScreen, mercViewportOffset, screenToLL, STARTERS, targetZoomForArea, } from './geo.js';
import { AerialCompositor, HeatRenderer } from './gl.js';
import { CountModal } from './modals.js';
import { drawOverlay, hitTestMatch, hitTestViewportPoly, updateScaleBar, } from './overlay.js';
import { TileManager } from './tiles.js';
import { ViewportStore } from './viewport.js';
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
const cmdWrap = el('cmdwrap');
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
const stMsWrap = el('stMsWrap');
const stMs = el('stMs');
const stDrawerBtn = el('stDrawer');
const stCountBtn = el('stCount');
const exStrip = el('exstrip');
const helpModal = el('helpModal');
const helpSub = el('helpSub');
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
let lastSearchMs = 0;
let introTimer = null;
let introActive = false;
let candidates = [];
let anchors = [];
let joinMeta = null;
let heatF32 = new Float32Array(0);
let heatCount = 0;
let activeMatchIdx = -1;
let hoveredMatch = null;
let hoveredVpObj = null;
let popTarget = null;
let lastStatusSig = '';
let searchAbort = null;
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
const viewport = new ViewportStore(() => cam, (hoverCleared) => {
    if (hoverCleared)
        hoveredVpObj = null;
    syncTopBar();
    scheduleDraw();
});
const camera = new CameraController(cam, overlayCanvas, {
    onMove: () => {
        scheduleDraw();
        viewport.onMove(cam, camera.isFlying());
    },
    onIdle: () => viewport.onIdle(cam),
    onDragStart: () => {
        endIntro();
        closeMapPop();
    },
    onHover: handleMapHover,
    onClick: (sx, sy) => void handleMapClick(sx, sy),
    onBeforeFlyTo: (endLon, lat, endZ) => {
        tileManager.abortPendingBlocks();
        if (endZ >= 15)
            tileManager.preloadShaft(endLon, lat, Math.ceil(endZ) + 1);
        viewport.prefetch({ lon: endLon, lat, zoom: endZ, width: cam.width, height: cam.height });
    },
    getDrawerOffsetPx: () => (!isMobileViewport() && drawer.classList.contains('open') ? 160 : 0),
});
const countModal = new CountModal({
    getQuery: currentQuery,
    getSid: () => activeSid,
    hasActiveSearch,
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
    return viewport.visibleMatches();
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
        lastSearchMs = meta.ms;
        candidates = meta.candidates;
        anchors = meta.anchors ?? [];
        joinMeta = meta.join ?? null;
        heatF32 = nextHeat;
        heatCount = nextCount;
        activeMatchIdx = -1;
        countModal.resetSession();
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
        viewport.setSearch(activeSid, candidates, isProb, threshold);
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
            viewport.onIdle(cam);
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
    viewport.clearSearch();
    anchors = [];
    joinMeta = null;
    heatF32 = new Float32Array(0);
    heatCount = 0;
    serverTotalMatches = 0;
    lastSearchMs = 0;
    activeMatchIdx = -1;
    hoveredMatch = null;
    txtInput.value = '';
    heatRenderer.clear();
    closeMapPop();
    setDrawerOpen(false);
    countModal.resetSession();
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
    const sig = `${active}|${matches.length}|${total}|${activeMatchIdx}|${inView}|${drawerOpen}|${joinSig}|${Math.round(lastSearchMs)}`;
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
    if (lastSearchMs > 0) {
        stMsWrap.style.display = 'inline-flex';
        stMs.textContent = `${Math.round(lastSearchMs)} ms`;
    }
    else {
        stMsWrap.style.display = 'none';
    }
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
            if (isMobileViewport())
                setDrawerOpen(false);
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
    mapPop.style.display = 'flex';
    const halfW = mapPop.offsetWidth / 2;
    const popH = mapPop.offsetHeight;
    const left = Math.max(halfW + 8, Math.min(cam.width - halfW - 8, sx));
    const aboveTop = sy - 14;
    const top = aboveTop - popH < 64
        ? Math.min(cam.height - 16, sy + 18 + popH)
        : Math.min(cam.height - 16, aboveTop);
    mapPop.style.left = `${left}px`;
    mapPop.style.top = `${top}px`;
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
    const vpHit = mHit ? null : hitTestViewportPoly(cam, viewport.hoverPolys(), lon, lat);
    if (mHit?.id !== hoveredMatch?.id || vpHit?.id !== hoveredVpObj?.id) {
        hoveredMatch = mHit;
        hoveredVpObj = vpHit;
        overlayCanvas.classList.toggle('snap', Boolean(mHit || vpHit));
        scheduleDraw();
    }
    const hovered = mHit ?? vpHit;
    if (hovered) {
        hoverPill.textContent = mHit
            ? `${formatScore(itemScore(mHit))} · ${Math.round(mHit.area)} m² · click to refine`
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
    endIntro();
    const mHit = hitTestMatch(cam, visibleMatches(), sx, sy);
    if (mHit) {
        openMapPop(mHit, sx, sy);
        return;
    }
    const [lon, lat] = screenToLL(cam, sx, sy);
    const vpHit = hitTestViewportPoly(cam, viewport.hoverPolys(), lon, lat);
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
            endIntro();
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
function setHelpOpen(open) {
    if (open)
        endIntro();
    helpModal.classList.toggle('open', open);
}
const DEFAULT_PLACEHOLDER = 'Find anything in Helsinki…';
const INTRO_EXAMPLES = ['red car', 'boat near pier', 'tennis court -red clay'];
function endIntro() {
    if (!introActive)
        return;
    introActive = false;
    if (introTimer !== null) {
        window.clearTimeout(introTimer);
        introTimer = null;
    }
    txtInput.placeholder = DEFAULT_PLACEHOLDER;
    cmdWrap.classList.remove('hero-init', 'hero');
    try {
        window.localStorage.setItem('ctrlf_intro_seen', '1');
    }
    catch {
        // ignore storage errors
    }
}
function startFirstVisitIntro(force) {
    const reduced = window.matchMedia?.('(prefers-reduced-motion: reduce)').matches;
    if (reduced)
        return;
    let seen = false;
    try {
        seen = window.localStorage.getItem('ctrlf_intro_seen') === '1';
    }
    catch {
        seen = false;
    }
    if (seen && !force)
        return;
    introActive = true;
    cmdWrap.classList.add('hero-init', 'hero');
    requestAnimationFrame(() => {
        requestAnimationFrame(() => cmdWrap.classList.remove('hero-init'));
    });
    let exIdx = 0;
    let chIdx = 0;
    let erasing = false;
    const tick = () => {
        if (!introActive)
            return;
        const word = INTRO_EXAMPLES[exIdx];
        if (!erasing) {
            chIdx++;
            txtInput.placeholder = `${word.slice(0, chIdx)}|`;
            if (chIdx < word.length) {
                introTimer = window.setTimeout(tick, 52);
            }
            else {
                txtInput.placeholder = word;
                erasing = true;
                introTimer = window.setTimeout(tick, 880);
            }
        }
        else {
            chIdx--;
            if (chIdx > 0) {
                txtInput.placeholder = `${word.slice(0, chIdx)}|`;
                introTimer = window.setTimeout(tick, 24);
            }
            else {
                txtInput.placeholder = '';
                erasing = false;
                exIdx++;
                if (exIdx >= INTRO_EXAMPLES.length) {
                    introTimer = window.setTimeout(endIntro, 180);
                }
                else {
                    introTimer = window.setTimeout(tick, 200);
                }
            }
        }
    };
    introTimer = window.setTimeout(tick, 550);
}
txtInput.addEventListener('input', () => {
    endIntro();
    clearBtn.classList.toggle('on', hasActiveSearch() || txtInput.value.length > 0);
});
overlayCanvas.addEventListener('wheel', () => endIntro(), { passive: true });
overlayCanvas.addEventListener('touchstart', () => endIntro(), { passive: true });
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
    if (isMobileViewport())
        txtInput.blur();
    rareMode = false;
    lastText = typed;
    void runSearch({ autoFly: true });
});
el('prevMatch').onclick = () => stepMatch(-1);
el('nextMatch').onclick = () => stepMatch(1);
clearBtn.onclick = () => clearSearch();
stDrawerBtn.onclick = () => setDrawerOpen(!drawer.classList.contains('open'));
stCountBtn.onclick = () => {
    if (isMobileViewport())
        setDrawerOpen(false);
    countModal.open();
};
el('btnHelp').onclick = () => setHelpOpen(true);
el('helpClose').onclick = () => setHelpOpen(false);
helpModal.onclick = (e) => {
    if (e.target === helpModal)
        setHelpOpen(false);
};
for (const btn of document.querySelectorAll('#helpModal .hq')) {
    btn.onclick = () => {
        const q = btn.dataset.q ?? '';
        const flyRaw = btn.dataset.fly;
        const fly = flyRaw
            ? flyRaw.split(',').map(Number)
            : undefined;
        setHelpOpen(false);
        posIds = [];
        negIds = [];
        rareMode = false;
        lastText = q;
        txtInput.value = q;
        renderExampleStrip();
        void runSearch({ flyTarget: fly, autoFly: !fly });
    };
}
el('btnCloseDrawer').onclick = () => setDrawerOpen(false);
el('openCount').onclick = () => {
    if (isMobileViewport())
        setDrawerOpen(false);
    countModal.open();
};
thSlider.addEventListener('input', () => {
    threshold = parseFloat(thSlider.value);
    viewport.setThreshold(threshold);
    thLabel.textContent = formatScore(threshold);
    renderDrawer();
    syncTopBar(true);
    scheduleDraw();
    viewport.onIdle(cam);
});
el('zin').onclick = () => camera.glideZoom(1.0, cam.width / 2, cam.height / 2);
el('zout').onclick = () => camera.glideZoom(-1.0, cam.width / 2, cam.height / 2);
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
        if (helpModal.classList.contains('open'))
            setHelpOpen(false);
        else if (countModal.isOpen())
            countModal.close();
        else if (popTarget)
            closeMapPop();
        else if (drawer.classList.contains('open'))
            setDrawerOpen(false);
        else if (hasActiveSearch())
            clearSearch();
        return;
    }
    if (e.key === '?' && document.activeElement !== txtInput) {
        e.preventDefault();
        setHelpOpen(!helpModal.classList.contains('open'));
        return;
    }
    if (e.key === 'Tab' && hasActiveSearch() && !countModal.isOpen()) {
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
helpSub.textContent = `${CONF.nObjects.toLocaleString()} objects · 564 km² · 5 cm/px`;
initStarterPills();
syncTopBar(true);
resize();
tileManager.preloadOverview();
const params = new URLSearchParams(window.location.search);
const initialQuery = params.get('q');
if (initialQuery) {
    lastText = initialQuery.trim();
    txtInput.value = lastText;
    void runSearch({ autoFly: true });
}
else {
    startFirstVisitIntro(params.get('intro') === '1');
}
