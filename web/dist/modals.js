/**
 * Refine Search (interactive binary relevance training) and
 * Audited Count (Neyman-stratified city-wide object count estimator) modal + 2× loupe.
 */
import { applyThumb, fetchCountDraw, fetchCountInit, fetchRefineTiles, getThumbUrl, prefetchThumbs, } from './api.js';
/** Lanczos approximation of `ln(Gamma(z))` for overflow-free binomial tail probabilities at any `n`. */
function lnGamma(z) {
    const cof = [
        76.18009172947146, -86.50532032941677, 24.01409824083091,
        -1.231739572450155, 0.001208650973866179, -0.000005395239384953,
    ];
    let x = z;
    let tmp = x + 5.5;
    tmp -= (x + 0.5) * Math.log(tmp);
    let ser = 1.000000000190015;
    for (let j = 0; j < cof.length; j++) {
        x += 1;
        ser += cof[j] / x;
    }
    return -tmp + Math.log((2.5066282746310005 * ser) / z);
}
/** Exact binomial CDF `P(X <= k | n, p)` computed in log-space (zero overflow up to `n >= 10,000`). */
function binomCdf(k, n, p) {
    if (p <= 0)
        return 1;
    if (p >= 1)
        return k >= n ? 1 : 0;
    const lnFactN = lnGamma(n + 1);
    const lnP = Math.log(p);
    const lnQ = Math.log(1 - p);
    let sum = 0;
    for (let i = 0; i <= k; i++) {
        const lnTerm = lnFactN - lnGamma(i + 1) - lnGamma(n - i + 1) + i * lnP + (n - i) * lnQ;
        sum += Math.exp(lnTerm);
    }
    return Math.min(1, sum);
}
/** Exact two-sided `(1 - alpha)` Clopper–Pearson interval `[L, U]` for `k` hits in `n` trials. */
function clopperPearson(k, n, alpha = 0.05) {
    if (n <= 0)
        return [0, 1];
    const half = alpha / 2;
    let lo = 0;
    if (k === n) {
        lo = Math.pow(half, 1 / n);
    }
    else if (k > 0) {
        let a = 0;
        let b = k / n;
        for (let it = 0; it < 40; it++) {
            const m = 0.5 * (a + b);
            // P(X >= k | m) = 1 - P(X <= k - 1 | m)
            const tailHi = 1 - binomCdf(k - 1, n, m);
            if (tailHi > half)
                b = m;
            else
                a = m;
        }
        lo = 0.5 * (a + b);
    }
    let hi = 1;
    if (k === 0) {
        hi = 1 - Math.pow(half, 1 / n);
    }
    else if (k < n) {
        let a = k / n;
        let b = 1;
        for (let it = 0; it < 40; it++) {
            const m = 0.5 * (a + b);
            const tailLo = binomCdf(k, n, m);
            if (tailLo > half)
                a = m;
            else
                b = m;
        }
        hi = 0.5 * (a + b);
    }
    return [lo, hi];
}
function el(id) {
    return document.getElementById(id);
}
export class AuditModal {
    cb;
    modalEl = el('modal');
    tabCnt = el('tabCnt');
    tabRef = el('tabRef');
    paneCnt = el('paneCnt');
    paneRef = el('paneRef');
    loupeEl = el('loupe');
    loupeImg = el('loupeImg');
    refTiles = [];
    refSeen = new Set();
    cntSession = null;
    cntPrevCount = 0;
    cntFilter = null;
    constructor(cb) {
        this.cb = cb;
        this.tabCnt.onclick = () => this.open('cnt');
        this.tabRef.onclick = () => this.open('ref');
        el('mclose').onclick = () => this.close();
        this.modalEl.onclick = (e) => {
            if (e.target === this.modalEl)
                this.close();
        };
        el('refAllYes').onclick = () => {
            for (const t of this.refTiles)
                t.state = 1;
            this.renderRefine();
        };
        el('refApply').onclick = () => void this.applyRefine(false);
        el('refApplyMore').onclick = () => void this.applyRefine(true);
        el('cntMore').onclick = () => void this.drawMoreCount();
        el('cntCopy').onclick = () => this.copyCountSummary();
    }
    isOpen() {
        return this.modalEl.classList.contains('open');
    }
    close() {
        this.modalEl.classList.remove('open');
        this.hideLoupe();
    }
    resetSession() {
        this.cntSession = null;
        this.cntPrevCount = 0;
        this.cntFilter = null;
    }
    open(tab) {
        if (!this.cb.hasActiveSearch()) {
            this.cb.onToast('Run a search first');
            return;
        }
        this.modalEl.classList.add('open');
        this.tabCnt.classList.toggle('on', tab === 'cnt');
        this.tabRef.classList.toggle('on', tab === 'ref');
        this.paneCnt.classList.toggle('on', tab === 'cnt');
        this.paneRef.classList.toggle('on', tab === 'ref');
        if (tab === 'ref') {
            void this.loadRefineBatch();
        }
        else if (!this.cntSession) {
            void this.startCountSession();
        }
        else {
            this.renderCount();
        }
    }
    showLoupe(id, e) {
        this.loupeImg.src = getThumbUrl(id);
        this.loupeEl.style.display = 'block';
        this.moveLoupe(e);
    }
    moveLoupe(e) {
        const x = e.clientX + 20 + 280 > window.innerWidth ? e.clientX - 300 : e.clientX + 20;
        const y = Math.max(12, Math.min(window.innerHeight - 292, e.clientY - 140));
        this.loupeEl.style.left = `${x}px`;
        this.loupeEl.style.top = `${y}px`;
    }
    hideLoupe() {
        this.loupeEl.style.display = 'none';
    }
    async loadRefineBatch() {
        const grid = el('refGrid');
        grid.innerHTML = '<div class="muted" style="padding:20px">Sampling diverse candidates…</div>';
        const tiles = await fetchRefineTiles(this.cb.getSid(), this.cb.getQuery(), [...this.refSeen]);
        this.refTiles = tiles;
        await prefetchThumbs(tiles.map((t) => t.id));
        this.renderRefine();
    }
    renderRefine() {
        const grid = el('refGrid');
        grid.innerHTML = '';
        let yes = 0;
        let no = 0;
        for (const tile of this.refTiles) {
            if (tile.state === 1)
                yes++;
            else
                no++;
            const card = document.createElement('div');
            card.className = 'tcard' + (tile.state === 1 ? ' yes' : '');
            const img = document.createElement('img');
            img.alt = '';
            applyThumb(img, tile.id);
            const mag = document.createElement('div');
            mag.className = 'mag';
            mag.textContent = '🔍';
            mag.onmouseenter = (e) => this.showLoupe(tile.id, e);
            mag.onmousemove = (e) => this.moveLoupe(e);
            mag.onmouseleave = () => this.hideLoupe();
            const pill = document.createElement('div');
            pill.className = 'pill';
            pill.textContent = tile.state === 1 ? '✓' : '—';
            const meta = document.createElement('div');
            meta.className = 'tmeta';
            const sSpan = document.createElement('span');
            sSpan.textContent =
                tile.prob !== null ? `${Math.round(tile.prob * 100)}%` : `${tile.score.toFixed(1)}σ`;
            const aSpan = document.createElement('span');
            aSpan.textContent = `${Math.round(tile.area)} m²`;
            meta.append(sSpan, aSpan);
            card.append(img, mag, pill, meta);
            card.onclick = () => {
                tile.state = tile.state === 1 ? 0 : 1;
                this.renderRefine();
            };
            grid.appendChild(card);
        }
        el('refReady').textContent = `${yes} YES · ${no} NO`;
    }
    async applyRefine(keepTraining) {
        const pos = [];
        const neg = [];
        for (const t of this.refTiles) {
            this.refSeen.add(t.id);
            if (t.state === 1)
                pos.push(t.id);
            else
                neg.push(t.id);
        }
        this.resetSession();
        await this.cb.onApplyFeedback(pos, neg);
        if (keepTraining) {
            await this.loadRefineBatch();
        }
        else {
            this.close();
            this.cb.onToast(`Refined with +${pos.length} / −${neg.length}`);
        }
    }
    async startCountSession() {
        el('cntNewGrid').innerHTML =
            '<div class="muted" style="padding:20px">Drawing Neyman-stratified sample…</div>';
        el('cntOldWrap').style.display = 'none';
        const sess = await fetchCountInit(this.cb.getSid(), this.cb.getQuery());
        if (!sess) {
            this.cb.onToast('Could not initialize count session');
            return;
        }
        this.cntSession = sess;
        this.cntPrevCount = 0;
        this.cntFilter = null;
        await prefetchThumbs(sess.drawn.map((d) => d.id));
        this.renderCount();
    }
    computeEstimate() {
        const sess = this.cntSession;
        if (!sess)
            return { total: 0, lo: 0, hi: 0, halfWidth: 0, poolTotal: 0, rows: [] };
        let total = 0;
        let errLo2 = 0;
        let errHi2 = 0;
        let poolTotal = 0;
        const rows = [];
        for (const st of sess.strata) {
            const samples = sess.drawn.filter((d) => d.stratum === st.name);
            const n = samples.length;
            const k = samples.reduce((acc, d) => acc + d.hit, 0);
            const p = n > 0 ? k / n : 0;
            const est = st.N * p;
            // Exact Clopper–Pearson 95% interval with finite-population correction, combined across
            // independent strata via MOVER (Zou & Donner square-and-add for asymmetric bounds).
            const [cpLo, cpHi] = clopperPearson(k, n, 0.05);
            const fpc = st.N > 1 ? Math.sqrt(Math.max(0, 1 - n / st.N)) : 0;
            const pLo = Math.max(0, p - (p - cpLo) * fpc);
            const pHi = Math.min(1, p + (cpHi - p) * fpc);
            const lo = st.N * pLo;
            const hi = st.N * pHi;
            const dLo = est - lo;
            const dHi = hi - est;
            total += est;
            errLo2 += dLo * dLo;
            errHi2 += dHi * dHi;
            poolTotal += st.N;
            rows.push({
                name: st.name,
                label: st.label,
                N: st.N,
                remaining: st.remaining,
                n,
                k,
                p,
                est,
                lo,
                hi,
                halfWidth: 0.5 * (hi - lo),
            });
        }
        const lo = Math.max(0, total - Math.sqrt(errLo2));
        const hi = Math.min(poolTotal, total + Math.sqrt(errHi2));
        return { total, lo, hi, halfWidth: 0.5 * (hi - lo), poolTotal, rows };
    }
    renderCount() {
        const sess = this.cntSession;
        if (!sess)
            return;
        const est = this.computeEstimate();
        const totalVal = Math.round(est.total);
        const lo = Math.round(est.lo);
        const hi = Math.round(est.hi);
        const halfVal = Math.round(est.halfWidth);
        const relPct = totalVal > 0 ? Math.round((100 * halfVal) / totalVal) : 0;
        const poolN = sess.pool_total ?? est.poolTotal;
        const poolDesc = sess.pool_kind === 'stage1'
            ? `${poolN.toLocaleString()} Stage-1 proposals`
            : `${poolN.toLocaleString()} deduplicated candidates`;
        el('cbig').textContent =
            totalVal === 0 && hi > 0
                ? `0 [0–${hi.toLocaleString()}]`
                : `${totalVal.toLocaleString()} [${lo.toLocaleString()}–${hi.toLocaleString()}]`;
        const cstatus = el('cstatus');
        cstatus.textContent =
            totalVal === 0
                ? 'Tap true matches below'
                : relPct <= 15
                    ? `±${relPct}% · Ready`
                    : `±${relPct}%`;
        const tailNote = sess.is_prob === false
            ? 'lower bound; excludes lower-z tail & unmasked objects'
            : 'lower bound; excludes <12% tail & unmasked objects';
        el('cci').textContent =
            `95% exact CI [${lo.toLocaleString()}, ${hi.toLocaleString()}] · ${sess.drawn.length} audited of ${poolDesc} (${tailNote})`;
        // Build stratum breakdown table safely via DOM APIs.
        const tbl = el('ctbl');
        tbl.innerHTML =
            '<tr><th>Stratum</th><th>Pool</th><th>Audited</th><th>Precision</th><th>Est.</th><th>95% CI</th></tr>';
        for (const r of est.rows) {
            const tr = document.createElement('tr');
            tr.className = 'srow' + (this.cntFilter === r.name ? ' sel' : '');
            const cells = [
                r.label,
                r.N.toLocaleString(),
                `${r.k}/${r.n}`,
                r.n ? `${Math.round(r.p * 100)}%` : '—',
                Math.round(r.est).toLocaleString(),
                `[${Math.round(r.lo).toLocaleString()}, ${Math.round(r.hi).toLocaleString()}]`,
            ];
            for (let i = 0; i < cells.length; i++) {
                const td = document.createElement('td');
                td.textContent = cells[i];
                if (i === 4) {
                    td.style.color = 'var(--accent)';
                    td.style.fontWeight = '650';
                }
                tr.appendChild(td);
            }
            tr.onclick = () => {
                this.cntFilter = this.cntFilter === r.name ? null : r.name;
                this.renderCount();
            };
            tbl.appendChild(tr);
        }
        const newItems = sess.drawn
            .slice(this.cntPrevCount)
            .filter((d) => !this.cntFilter || d.stratum === this.cntFilter);
        const oldItems = sess.drawn
            .slice(0, this.cntPrevCount)
            .filter((d) => !this.cntFilter || d.stratum === this.cntFilter);
        this.renderCountGrid(el('cntNewGrid'), newItems);
        const oldWrap = el('cntOldWrap');
        oldWrap.style.display = oldItems.length > 0 ? 'block' : 'none';
        if (oldItems.length > 0)
            this.renderCountGrid(el('cntOldGrid'), oldItems);
    }
    renderCountGrid(container, items) {
        container.innerHTML = '';
        for (const d of items) {
            const card = document.createElement('div');
            card.className = 'tcard' + (d.hit === 1 ? ' yes' : '');
            const img = document.createElement('img');
            img.alt = '';
            applyThumb(img, d.id);
            const mag = document.createElement('div');
            mag.className = 'mag';
            mag.textContent = '🔍';
            mag.onmouseenter = (e) => this.showLoupe(d.id, e);
            mag.onmousemove = (e) => this.moveLoupe(e);
            mag.onmouseleave = () => this.hideLoupe();
            const pill = document.createElement('div');
            pill.className = 'pill';
            pill.textContent = d.hit === 1 ? '✓' : d.stratum;
            const meta = document.createElement('div');
            meta.className = 'tmeta';
            const sSpan = document.createElement('span');
            sSpan.textContent =
                d.prob !== null ? `${Math.round(d.prob * 100)}%` : `${d.score.toFixed(1)}σ`;
            const aSpan = document.createElement('span');
            aSpan.textContent = `${Math.round(d.area)} m²`;
            meta.append(sSpan, aSpan);
            card.append(img, mag, pill, meta);
            card.onclick = () => {
                d.hit = d.hit === 1 ? 0 : 1;
                this.renderCount();
            };
            container.appendChild(card);
        }
    }
    async drawMoreCount() {
        const sess = this.cntSession;
        if (!sess)
            return;
        const est = this.computeEstimate();
        const alloc = {};
        let left = 16;
        // Target the widest strata first using each stratum's actual exact CI half-width.
        const eligible = est.rows.filter((r) => r.remaining > 0);
        const sumWeight = eligible.reduce((acc, r) => acc + Math.max(r.halfWidth, r.N * 0.005), 0) || 1;
        for (const r of eligible) {
            const share = Math.max(1, Math.round((16 * Math.max(r.halfWidth, r.N * 0.005)) / sumWeight));
            const take = Math.min(r.remaining, share, left);
            if (take > 0) {
                alloc[r.name] = take;
                left -= take;
            }
        }
        if (Object.keys(alloc).length === 0) {
            this.cb.onToast('All strata exhausted');
            return;
        }
        const res = await fetchCountDraw(sess.sid, alloc);
        if (!res) {
            this.cb.onToast('Count session expired — reopen to restart');
            return;
        }
        this.cntPrevCount = sess.drawn.length;
        sess.drawn.push(...res.drawn);
        for (const st of sess.strata) {
            if (st.name in res.remaining)
                st.remaining = res.remaining[st.name];
        }
        await prefetchThumbs(res.drawn.map((d) => d.id));
        this.renderCount();
    }
    copyCountSummary() {
        const sess = this.cntSession;
        if (!sess)
            return;
        const est = this.computeEstimate();
        const total = Math.round(est.total);
        const lo = Math.round(est.lo);
        const hi = Math.round(est.hi);
        const poolN = sess.pool_total ?? est.poolTotal;
        const summary = `Ctrl+F Helsinki · "${sess.query || 'visual query'}": ` +
            `${total.toLocaleString()} (95% exact CI [${lo.toLocaleString()}, ${hi.toLocaleString()}], ` +
            `${sess.drawn.length} audited among ${poolN.toLocaleString()} candidates ≥12%; lower bound over 564.1 km²)`;
        void navigator.clipboard?.writeText(summary).catch(() => { });
        this.close();
        this.cb.onToast('Copied audited count to clipboard');
    }
}
