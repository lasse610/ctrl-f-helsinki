/**
 * Audited Count (Neyman-stratified city-wide object count estimator) modal + 2× loupe.
 */
import { applyThumb, fetchCountDraw, fetchCountInit, getThumbUrl, prefetchThumbs, } from './api.js';
import { isMobileViewport } from './geo.js';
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
/** Interleave samples round-robin across strata so every mini-batch covers all confidence bands. */
function interleaveByStratum(items, strataNames) {
    const buckets = new Map();
    for (const name of strataNames)
        buckets.set(name, []);
    for (const item of items) {
        const b = buckets.get(item.stratum);
        if (b)
            b.push(item);
        else
            buckets.set(item.stratum, [item]);
    }
    const out = [];
    let added = true;
    while (added) {
        added = false;
        for (const b of buckets.values()) {
            const next = b.shift();
            if (next) {
                out.push(next);
                added = true;
            }
        }
    }
    return out;
}
export class CountModal {
    cb;
    modalEl = el('modal');
    loupeEl = el('loupe');
    loupeImg = el('loupeImg');
    cntSession = null;
    committed = [];
    pending = [];
    queue = [];
    roundNum = 1;
    advancing = false;
    sessionGen = 0;
    prefetchPromise = null;
    constructor(cb) {
        this.cb = cb;
        el('mclose').onclick = () => this.close();
        this.modalEl.onclick = (e) => {
            if (e.target === this.modalEl)
                this.close();
        };
        el('cntNext').onclick = () => void this.commitRoundAndAdvance();
        el('cntCopy').onclick = () => this.copyCountSummary();
        window.addEventListener('keydown', (e) => {
            if (!this.isOpen() || e.key !== 'Enter')
                return;
            if (this.pending.length === 0 || this.advancing)
                return;
            e.preventDefault();
            void this.commitRoundAndAdvance();
        });
    }
    batchSize() {
        return isMobileViewport() ? 4 : 8;
    }
    isOpen() {
        return this.modalEl.classList.contains('open');
    }
    close() {
        this.modalEl.classList.remove('open');
        this.hideLoupe();
    }
    resetSession() {
        this.sessionGen++;
        this.cntSession = null;
        this.committed = [];
        this.pending = [];
        this.queue = [];
        this.roundNum = 1;
        this.advancing = false;
        this.prefetchPromise = null;
    }
    open() {
        if (!this.cb.hasActiveSearch()) {
            this.cb.onToast('Run a search first');
            return;
        }
        const q = this.cb.getQuery();
        const label = q.rare ? 'rare objects' : q.text.trim();
        el('mtitle').textContent = label ? `Count "${label}" in Helsinki` : 'Count in Helsinki';
        this.modalEl.classList.add('open');
        if (!this.cntSession) {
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
    async startCountSession() {
        const gen = ++this.sessionGen;
        el('cbig').textContent = '—';
        el('cbig').classList.add('idle');
        el('cstatus').textContent = 'Sampling Helsinki…';
        el('cci').textContent = 'Picking random objects across confidence bands…';
        el('cntGrid').innerHTML =
            '<div class="muted" style="padding:20px">Loading sample photos…</div>';
        el('cntCopy').disabled = true;
        el('cntNext').disabled = true;
        el('cntDetails').open = false;
        const sess = await fetchCountInit(this.cb.getSid(), this.cb.getQuery());
        if (gen !== this.sessionGen)
            return;
        if (!sess) {
            this.cb.onToast('Could not start count — please retry');
            return;
        }
        this.cntSession = sess;
        this.committed = [];
        this.roundNum = 1;
        this.advancing = false;
        this.prefetchPromise = null;
        this.queue = interleaveByStratum(sess.drawn, sess.strata.map((s) => s.name));
        this.pending = this.queue.splice(0, this.batchSize());
        await prefetchThumbs(this.pending.map((d) => d.id));
        if (gen !== this.sessionGen)
            return;
        // Pre-warm upcoming round thumbnails silently in the background.
        void prefetchThumbs(this.queue.slice(0, this.batchSize() * 2).map((d) => d.id));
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
            const samples = this.committed.filter((d) => d.stratum === st.name);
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
    renderHeaderAndButtons() {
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
        const q = this.cb.getQuery();
        const label = q.rare ? 'rare object' : q.text.trim();
        const cbig = el('cbig');
        const cstatus = el('cstatus');
        const cci = el('cci');
        if (this.committed.length === 0) {
            cbig.textContent = '—';
            cbig.classList.add('idle');
            cstatus.textContent = label ? `Tap every real "${label}"` : 'Tap every real match';
            cci.textContent = `Round 1 · sampled from ${poolN.toLocaleString()} candidates across Helsinki`;
        }
        else {
            cbig.classList.remove('idle');
            cbig.textContent = totalVal > 0 ? `~${totalVal.toLocaleString()}` : '0';
            cstatus.textContent = `95% range: ${lo.toLocaleString()}–${hi.toLocaleString()}`;
            const marginPart = totalVal > 0
                ? relPct <= 15
                    ? ` · ±${relPct}% · tight estimate`
                    : ` · ±${relPct}% margin`
                : '';
            const roundPart = this.pending.length > 0 ? `Round ${this.roundNum} · ` : 'All checked · ';
            cci.textContent = `${roundPart}${this.committed.length} checked${marginPart}`;
        }
        const tailNote = sess.is_prob === false
            ? 'Lower bound: excludes the lowest-score tail and unsegmented objects.'
            : 'Lower bound: excludes candidates below 12% confidence and unsegmented objects.';
        el('cntNote').textContent =
            `Exact Clopper–Pearson 95% CI (MOVER) over ${poolN.toLocaleString()} candidates. ${tailNote}`;
        // Update breakdown table (committed samples only).
        const tbl = el('ctbl');
        tbl.innerHTML =
            '<tr><th>Band</th><th>Pool</th><th>Hits</th><th>Rate</th><th>Est.</th><th>95% CI</th></tr>';
        for (const r of est.rows) {
            const tr = document.createElement('tr');
            const cells = [
                r.label,
                r.N.toLocaleString(),
                `${r.k}/${r.n}`,
                r.n ? `${Math.round(r.p * 100)}%` : '—',
                r.n ? Math.round(r.est).toLocaleString() : '—',
                r.n ? `${Math.round(r.lo).toLocaleString()}–${Math.round(r.hi).toLocaleString()}` : '—',
            ];
            for (let i = 0; i < cells.length; i++) {
                const td = document.createElement('td');
                td.textContent = cells[i];
                if (i === 4 && r.n > 0) {
                    td.style.color = 'var(--accent)';
                    td.style.fontWeight = '650';
                }
                tr.appendChild(td);
            }
            tbl.appendChild(tr);
        }
        // Update footer buttons.
        const copyBtn = el('cntCopy');
        const nextBtn = el('cntNext');
        copyBtn.disabled = this.committed.length === 0;
        if (this.pending.length === 0) {
            nextBtn.style.display = 'none';
            copyBtn.classList.add('accent');
        }
        else {
            nextBtn.style.display = '';
            copyBtn.classList.remove('accent');
            nextBtn.disabled = this.advancing;
            const selCount = this.pending.reduce((acc, d) => acc + d.hit, 0);
            nextBtn.textContent =
                selCount > 0 ? `Next · ${selCount} of ${this.pending.length} →` : 'None of these →';
        }
    }
    renderCount() {
        this.renderHeaderAndButtons();
        const grid = el('cntGrid');
        grid.innerHTML = '';
        if (this.pending.length === 0) {
            grid.innerHTML =
                '<div class="cnt-done">All sampled candidates reviewed — tap <b>Copy result</b> below.</div>';
            return;
        }
        for (const d of this.pending) {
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
            pill.textContent = d.hit === 1 ? '✓' : '';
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
                if (this.advancing)
                    return;
                d.hit = d.hit === 1 ? 0 : 1;
                card.classList.toggle('yes', d.hit === 1);
                pill.textContent = d.hit === 1 ? '✓' : '';
                this.renderHeaderAndButtons();
            };
            grid.appendChild(card);
        }
    }
    hasRemainingOnServer() {
        return Boolean(this.cntSession?.strata.some((s) => s.remaining > 0));
    }
    ensurePrefetch() {
        if (this.prefetchPromise)
            return this.prefetchPromise;
        if (!this.cntSession || !this.hasRemainingOnServer())
            return Promise.resolve();
        const gen = this.sessionGen;
        this.prefetchPromise = this.fetchMoreIntoQueue(gen).finally(() => {
            if (gen === this.sessionGen)
                this.prefetchPromise = null;
        });
        return this.prefetchPromise;
    }
    async fetchMoreIntoQueue(gen) {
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
        if (Object.keys(alloc).length === 0)
            return;
        const res = await fetchCountDraw(sess.sid, alloc);
        if (gen !== this.sessionGen || !res)
            return;
        for (const st of sess.strata) {
            if (st.name in res.remaining)
                st.remaining = res.remaining[st.name];
        }
        const interleaved = interleaveByStratum(res.drawn, sess.strata.map((s) => s.name));
        this.queue.push(...interleaved);
        void prefetchThumbs(interleaved.map((d) => d.id));
    }
    async commitRoundAndAdvance() {
        if (this.advancing || !this.cntSession || this.pending.length === 0)
            return;
        const gen = this.sessionGen;
        this.advancing = true;
        this.hideLoupe();
        const grid = el('cntGrid');
        grid.classList.add('fading');
        // Commit current round immediately so the live estimate tightens smoothly right away.
        this.committed.push(...this.pending);
        this.pending = [];
        this.roundNum++;
        this.renderHeaderAndButtons();
        // Wait briefly for the fade-out animation while ensuring next round is ready.
        const fadeDelay = new Promise((resolve) => window.setTimeout(resolve, 140));
        const need = this.batchSize();
        if (this.queue.length < need && this.hasRemainingOnServer()) {
            await Promise.all([fadeDelay, this.ensurePrefetch()]);
        }
        else {
            await fadeDelay;
        }
        if (gen !== this.sessionGen)
            return;
        this.pending = this.queue.splice(0, need);
        this.advancing = false;
        this.renderCount();
        // Trigger fade-in on next frame.
        requestAnimationFrame(() => grid.classList.remove('fading'));
        // Keep the upcoming queue warm in the background so future rounds are instant.
        if (this.queue.length <= need && this.hasRemainingOnServer()) {
            void this.ensurePrefetch();
        }
        else if (this.queue.length > 0) {
            void prefetchThumbs(this.queue.slice(0, need).map((d) => d.id));
        }
    }
    copyCountSummary() {
        const sess = this.cntSession;
        if (!sess || this.committed.length === 0)
            return;
        const est = this.computeEstimate();
        const total = Math.round(est.total);
        const lo = Math.round(est.lo);
        const hi = Math.round(est.hi);
        const poolN = sess.pool_total ?? est.poolTotal;
        const summary = `Ctrl+F Helsinki · "${sess.query || 'visual query'}": ` +
            `${total.toLocaleString()} (95% exact CI [${lo.toLocaleString()}, ${hi.toLocaleString()}], ` +
            `${this.committed.length} audited among ${poolN.toLocaleString()} candidates ≥12%; lower bound over 564.1 km²)`;
        void navigator.clipboard?.writeText(summary).catch(() => { });
        this.close();
        this.cb.onToast('Copied count to clipboard');
    }
}
