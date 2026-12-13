/**
 * Refine Search (interactive binary relevance training) and
 * Audited Count (Neyman-stratified city-wide object count estimator) modal + 2× loupe.
 */
import { applyThumb, fetchCountDraw, fetchCountInit, fetchRefineTiles, getThumbUrl, prefetchThumbs, } from './api.js';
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
            return { total: 0, ci: 0, rows: [] };
        let total = 0;
        let totalVar = 0;
        const rows = [];
        for (const st of sess.strata) {
            const samples = sess.drawn.filter((d) => d.stratum === st.name);
            const n = samples.length;
            const k = samples.reduce((acc, d) => acc + d.hit, 0);
            const p = n > 0 ? k / n : 0;
            const est = st.N * p;
            // Finite-population-corrected Laplace-smoothed variance estimate.
            const pSmooth = (k + 0.5) / (n + 1);
            const fpc = st.N > 1 ? Math.max(0, 1 - n / st.N) : 0;
            const variance = n > 0 ? (st.N * st.N * pSmooth * (1 - pSmooth) * fpc) / (n + 1) : 0;
            total += est;
            totalVar += variance;
            rows.push({
                name: st.name,
                label: st.label,
                N: st.N,
                remaining: st.remaining,
                n,
                k,
                p,
                est,
                sd: Math.sqrt(variance),
            });
        }
        return { total, ci: 1.96 * Math.sqrt(totalVar), rows };
    }
    renderCount() {
        const sess = this.cntSession;
        if (!sess)
            return;
        const est = this.computeEstimate();
        const totalVal = Math.round(est.total);
        const ciVal = Math.round(est.ci);
        const lo = Math.max(0, totalVal - ciVal);
        const hi = totalVal + ciVal;
        const relPct = totalVal > 0 ? Math.round((100 * ciVal) / totalVal) : 0;
        el('cbig').textContent = `${totalVal.toLocaleString()} ± ${ciVal.toLocaleString()}`;
        const cstatus = el('cstatus');
        cstatus.textContent =
            totalVal === 0
                ? 'Tap true matches below'
                : relPct <= 15
                    ? `±${relPct}% · Ready`
                    : `±${relPct}%`;
        el('cci').textContent =
            `95% CI [${lo.toLocaleString()}, ${hi.toLocaleString()}] · ${sess.drawn.length} audited across ${est.rows.length} strata`;
        // Build stratum breakdown table safely via DOM APIs.
        const tbl = el('ctbl');
        tbl.innerHTML =
            '<tr><th>Stratum</th><th>Pool</th><th>Audited</th><th>Precision</th><th>Est.</th><th>±95%</th></tr>';
        for (const r of est.rows) {
            const tr = document.createElement('tr');
            tr.className = 'srow' + (this.cntFilter === r.name ? ' sel' : '');
            const cells = [
                r.label,
                r.N.toLocaleString(),
                `${r.k}/${r.n}`,
                r.n ? `${Math.round(r.p * 100)}%` : '—',
                Math.round(r.est).toLocaleString(),
                `±${Math.round(1.96 * r.sd).toLocaleString()}`,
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
        // Neyman allocation: sample proportionally to stratum standard deviation `sd`.
        const eligible = est.rows.filter((r) => r.remaining > 0);
        const sumWeight = eligible.reduce((acc, r) => acc + Math.max(r.sd, r.N * 0.01), 0) || 1;
        for (const r of eligible) {
            const share = Math.max(1, Math.round((16 * Math.max(r.sd, r.N * 0.01)) / sumWeight));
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
        const ci = Math.round(est.ci);
        const summary = `Ctrl+F Helsinki · "${sess.query || 'visual query'}": ` +
            `${total.toLocaleString()} ± ${ci.toLocaleString()} (95% CI, ${sess.drawn.length} audited across 564.1 km²)`;
        void navigator.clipboard?.writeText(summary).catch(() => { });
        this.close();
        this.cb.onToast('Copied audited count to clipboard');
    }
}
