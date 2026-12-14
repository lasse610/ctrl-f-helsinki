//! Core query orchestration, session lifecycle, spatial joins, and spatial deduplication.
//!
//! Architecture (single source of truth):
//!   - Every `/search` compiles and spatially deduplicates ONE canonical `QuerySession(sid)`.
//!   - `/view_matches`, `/sample_refine`, and `/count_init` all read from that exact session,
//!     so zoomed-out pinpoints, zoomed-in silhouettes, Refine cards, and Count strata never drift.
//!   - Stage-2 scorers (`Text+QE`, `ColorAttr`, `Visual`) and parsers live in `scorer.rs`;
//!     semi-supervised `+Yes/-No` foreground refinement lives in `refine.rs`;
//!     Neyman-stratified counting lives in `count.rs`; HTTP wire encoding lives in `wire.rs`.

use crate::cfobj::{CfObj, FULL_DIMS, PCA_DIMS, Stage1Calib, Stage1Filter, Stage1Strata, WHITEN_INV_RIDGE};
use crate::cftxt::Siglip2Text;
use crate::count::{CountDrawResponse, CountInitResponse, CountStore, XorShift64};
use crate::geo::{SpatialGrid, Tm35Affine, point_in_poly_f64, tm35_to_wgs84, wgs84_to_tm35};
use crate::pool::ThreadPool;
use crate::refine::{
    LinearClf, adaptive_logreg_reg, apply_text_clf, collect_background_vecs, combine_linear_with_whitened,
    dot_512, fit_semi_logreg, l2_normalize_512, mine_few_shot_positives, mine_subtractive_positives,
    typical_whitened_fg_norm,
};
use crate::scorer::{
    CANON_COLORS, QueryScorer, SpatialRel, build_color_attr_query, city_z_mmap, finalize_text_stage2,
    l2_normalize, parse_color_query, parse_contrastive, parse_spatial_query, pca_proj_std,
    score_color_attr_ids,
};
use std::collections::{HashMap, HashSet, VecDeque};
use std::fs;
use std::io::Write;
use std::path::Path;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

// Single canonical aerial prompt cuts cold CPU text encoding in half (~0.7s on 2 vCPUs)
// while Whitened-QE immediately pulls the top visual matches into the query prototype.
const AERIAL_TEMPLATES: [&str; 1] = ["overhead aerial photograph of {q}"];
const EXACT_VIEWPORT_LIMIT: usize = 8_000;

#[derive(Clone, Debug)]
pub struct SearchRequest {
    pub text: String,
    pub pos_ids: Vec<usize>,
    pub neg_ids: Vec<usize>,
    pub use_qe: bool,
    pub rare: bool,
    pub min_area: f32,
    pub max_area: f32,
}

#[derive(Clone, Debug)]
pub struct MatchItem {
    pub id: usize,
    pub lon: f64,
    pub lat: f64,
    pub bbox_wgs: [f64; 4],
    pub area: f32,
    pub scale: u8,
    pub score: f32,
    pub prob: Option<f32>,
    pub poly: Vec<[f64; 2]>,
}

#[derive(Clone, Debug)]
pub struct JoinMeta {
    pub rel: &'static str,
    pub dist_m: f32,
    pub lhs: String,
    pub rhs: String,
}

#[derive(Clone, Debug)]
pub struct SearchResponse {
    pub sid: String,
    pub mode: String,
    pub year: u32,
    pub is_prob: bool,
    pub ms: f64,
    pub n_objects: usize,
    pub total_matches: usize,
    pub suggested_th: f32,
    pub min_score: f32,
    pub max_score: f32,
    pub candidates: Vec<MatchItem>,
    pub anchors: Vec<MatchItem>,
    pub join: Option<JoinMeta>,
    pub heat: Vec<[f32; 3]>, // [lon, lat, score]
}

#[derive(Clone, Debug)]
pub struct RefineTile {
    pub id: usize,
    pub area: f32,
    pub score: f32,
    pub prob: Option<f32>,
}

/// Public read-only summary of loaded bundles for client bootstrap (keeps `CfObj` internals private).
#[derive(Clone, Copy, Debug)]
pub struct EngineConfigInfo {
    pub bounds_wgs: [f32; 4],
    pub n_objects: usize,
    pub n_coarse: u32,
    pub year: u32,
}

/// Canonical deduplicated query result shared across map viewport, Refine, and Count.
struct QuerySession {
    sid: String,
    label: String,
    ids: Vec<u32>,
    scores: Vec<f32>,
    s1_strata: Option<Stage1Strata>,
    scorer: QueryScorer,
    min_area: f32,
    max_area: f32,
    is_prob: bool,
    mode: String,
    suggested_th: f32,
    anchors: Vec<MatchItem>,
    join: Option<JoinMeta>,
}

pub struct QueryEngine {
    db: CfObj,
    year: u32,
    text: Siglip2Text,
    pool: ThreadPool,
    in_border: Vec<bool>,
    txt_cache: Mutex<HashMap<String, [f32; FULL_DIMS]>>,
    q_sessions: Mutex<VecDeque<QuerySession>>,
    counts: CountStore,
    seq: AtomicU64,
}

impl QueryEngine {
    pub fn new(
        db: CfObj,
        year: u32,
        text: Siglip2Text,
        pool: ThreadPool,
        border_wgs: Option<&[[f64; 2]]>,
    ) -> Self {
        // Precompute exact in-border mask once at boot (~15 ms) so zero hits float outside the clipped city map.
        let in_border = match border_wgs {
            Some(poly_wgs) if poly_wgs.len() >= 3 => {
                let poly_tm35: Vec<[f64; 2]> = poly_wgs
                    .iter()
                    .map(|&[lon, lat]| {
                        let (x, y) = wgs84_to_tm35(lon, lat);
                        [x, y]
                    })
                    .collect();
                let mut b_min_x = f64::INFINITY;
                let mut b_max_x = f64::NEG_INFINITY;
                let mut b_min_y = f64::INFINITY;
                let mut b_max_y = f64::NEG_INFINITY;
                for &[x, y] in &poly_tm35 {
                    b_min_x = b_min_x.min(x);
                    b_max_x = b_max_x.max(x);
                    b_min_y = b_min_y.min(y);
                    b_max_y = b_max_y.max(y);
                }
                let meta = db.meta();
                let mut mask = vec![false; db.n()];
                let mask_ptr = mask.as_mut_ptr() as usize;
                pool.parallel_chunks(db.n(), |a, b| {
                    let dst = unsafe { std::slice::from_raw_parts_mut((mask_ptr as *mut bool).add(a), b - a) };
                    for (slot, m) in dst.iter_mut().zip(&meta[a..b]) {
                        let (cx, cy) = m.center();
                        let (x, y) = (cx as f64, cy as f64);
                        *slot = x >= b_min_x
                            && x <= b_max_x
                            && y >= b_min_y
                            && y <= b_max_y
                            && point_in_poly_f64(x, y, &poly_tm35);
                    }
                });
                mask
            }
            _ => Vec::new(),
        };
        Self {
            db,
            year,
            text,
            pool,
            in_border,
            txt_cache: Mutex::new(HashMap::new()),
            q_sessions: Mutex::new(VecDeque::new()),
            counts: CountStore::new(),
            seq: AtomicU64::new(1),
        }
    }

    pub fn config_info(&self) -> EngineConfigInfo {
        let n_objects = if self.in_border.is_empty() {
            self.db.n()
        } else {
            self.in_border.iter().filter(|&&ok| ok).count()
        };
        EngineConfigInfo {
            bounds_wgs: self.db.hdr.bounds_wgs,
            n_objects,
            n_coarse: self.db.hdr.n_coarse,
            year: self.year,
        }
    }

    /// Apply a 1-bit-per-object exclusion bitmask (`ceil(N / 8)` bytes) onto `in_border`,
    /// cleanly removing double-indexed border-overlap ghost objects without rebuilding `.cfobj`.
    pub fn apply_exclude_mask(&mut self, path: &Path) -> usize {
        let Ok(bits) = fs::read(path) else { return 0 };
        let n = self.db.n();
        if self.in_border.is_empty() {
            self.in_border = vec![true; n];
        }
        let mut removed = 0usize;
        for id in 0..n {
            let byte = id >> 3;
            if byte >= bits.len() {
                break;
            }
            if ((bits[byte] >> (id & 7)) & 1) != 0 && self.in_border[id] {
                self.in_border[id] = false;
                removed += 1;
            }
        }
        removed
    }

    /// Pre-fault hot Stage-1 codes, active Transformer layers, and the 8 fixed color-anchor prompts.
    pub fn warm_hot_memory(&self) {
        let _ = self.db.warm_hot_sections();
        let _ = self.text.warm_layers();
        let _ = self.embed_text("object");
        for c in CANON_COLORS {
            let _ = self.embed_text(&format!("{c} object"));
        }
    }

    #[inline]
    fn is_in_border(&self, id: usize) -> bool {
        self.in_border.is_empty() || self.in_border[id]
    }

    /// Encode a text phrase via `AERIAL_TEMPLATES` (cached in RAM -> 0 ms on repeat).
    pub fn embed_text(&self, raw: &str) -> [f32; FULL_DIMS] {
        let key = raw.trim().to_lowercase();
        if let Some(&v) = self.txt_cache.lock().unwrap().get(&key) {
            return v;
        }
        let formatted: Vec<String> = AERIAL_TEMPLATES.iter().map(|t| t.replace("{q}", &key)).collect();
        let refs: Vec<&str> = formatted.iter().map(String::as_str).collect();
        let vecs = self.text.encode_batch(&self.pool, &refs);
        let mut avg = [0.0f32; FULL_DIMS];
        for v in &vecs {
            for d in 0..FULL_DIMS {
                avg[d] += v[d];
            }
        }
        l2_normalize(&mut avg);
        let mut cache = self.txt_cache.lock().unwrap();
        if cache.len() >= 2048 {
            cache.clear();
        }
        cache.insert(key, avg);
        avg
    }

    /// Load pre-embedded common queries from a compact binary cache (`[u32 len][utf8][f32; 1024]...`) in <1 ms.
    pub fn load_query_cache(&self, path: &Path) -> usize {
        let Ok(bytes) = fs::read(path) else { return 0 };
        let mut cache = self.txt_cache.lock().unwrap();
        let mut pos = 0usize;
        let mut loaded = 0usize;
        while pos + 4 <= bytes.len() {
            let slen = u32::from_le_bytes(bytes[pos..pos + 4].try_into().unwrap()) as usize;
            pos += 4;
            if pos + slen + FULL_DIMS * 4 > bytes.len() {
                break;
            }
            if let Ok(key) = std::str::from_utf8(&bytes[pos..pos + slen]) {
                pos += slen;
                let mut v = [0.0f32; FULL_DIMS];
                for d in 0..FULL_DIMS {
                    v[d] = f32::from_le_bytes(bytes[pos + d * 4..pos + (d + 1) * 4].try_into().unwrap());
                }
                pos += FULL_DIMS * 4;
                cache.insert(key.to_string(), v);
                loaded += 1;
            } else {
                break;
            }
        }
        loaded
    }

    /// Persist the current query-embedding cache to disk so restarts skip re-encoding common queries.
    pub fn save_query_cache(&self, path: &Path) {
        let cache = self.txt_cache.lock().unwrap();
        let tmp = path.with_extension("qcache.tmp");
        let Ok(mut f) = fs::File::create(&tmp) else { return };
        for (k, v) in cache.iter() {
            let kb = k.as_bytes();
            let _ = f.write_all(&(kb.len() as u32).to_le_bytes());
            let _ = f.write_all(kb);
            for &x in v {
                let _ = f.write_all(&x.to_le_bytes());
            }
        }
        let _ = fs::rename(&tmp, path);
    }

    fn embed_contrastive(&self, expr: &str) -> ([f32; FULL_DIMS], bool) {
        let (pos, negs) = parse_contrastive(expr);
        let vp = self.embed_text(&pos);
        if negs.is_empty() {
            return (vp, false);
        }
        let mut vn = [0.0f32; FULL_DIMS];
        for ng in &negs {
            let v = self.embed_text(ng);
            for d in 0..FULL_DIMS {
                vn[d] += v[d];
            }
        }
        l2_normalize(&mut vn);
        let mut out = [0.0f32; FULL_DIMS];
        for d in 0..FULL_DIMS {
            out[d] = vp[d] - 0.50 * vn[d];
        }
        l2_normalize(&mut out);
        (out, true)
    }

    /// Execute any search (text, color, QE, +Yes/-No, visual, contrastive, spatial join, or rare),
    /// store ONE canonical `QuerySession(sid)`, and return the initial response.
    pub fn search(&self, req: &SearchRequest) -> SearchResponse {
        let t0 = Instant::now();
        let sid = format!("q{}", self.seq.fetch_add(1, Ordering::Relaxed));
        let text_clean = req.text.trim();
        let label = if !text_clean.is_empty() {
            text_clean.to_string()
        } else if !req.pos_ids.is_empty() {
            format!("{} object(s)", req.pos_ids.len())
        } else {
            "rare".to_string()
        };

        let raw = self.score_sparse(&self.db, req);
        let sess = self.build_session(sid, label, raw, req.rare, req.min_area, req.max_area);
        let resp = self.format_session(&sess, t0);
        let mut q = self.q_sessions.lock().unwrap();
        q.push_back(sess);
        while q.len() > 32 {
            q.pop_front();
        }
        resp
    }

    /// Viewport matches for `sid`: when zoomed into `<= 8,000` objects, scores EVERY object in the
    /// viewport directly via contiguous Hilbert cells (zero global top-K dropouts);
    /// when zoomed out (or on spatial-join / rare queries), slices the cached `QuerySession`.
    pub fn view_matches(&self, sid: &str, lon0: f64, lat0: f64, lon1: f64, lat1: f64, th: Option<f32>) -> Vec<MatchItem> {
        let (ax, ay) = wgs84_to_tm35(lon0, lat0);
        let (bx, by) = wgs84_to_tm35(lon1, lat1);
        let (xmin, xmax) = (ax.min(bx) as f32, ax.max(bx) as f32);
        let (ymin, ymax) = (ay.min(by) as f32, ay.max(by) as f32);

        let (scorer, is_prob, cutoff, min_area, max_area) = {
            let q = self.q_sessions.lock().unwrap();
            let Some(sess) = q.iter().find(|s| s.sid == sid) else {
                return Vec::new();
            };
            let cutoff = th.unwrap_or(sess.suggested_th);
            if matches!(sess.scorer, QueryScorer::SessionOnly) {
                return self.slice_session_in_box(sess, xmin, ymin, xmax, ymax, cutoff);
            }
            (sess.scorer.clone(), sess.is_prob, cutoff, sess.min_area, sess.max_area)
        };

        if let Some(raw_vp) = self.db.viewport_objects_exact(xmin, ymin, xmax, ymax, EXACT_VIEWPORT_LIMIT) {
            let meta = self.db.meta();
            let vp_ids: Vec<u32> = raw_vp
                .into_iter()
                .filter(|&id| {
                    let idx = id as usize;
                    if !self.is_in_border(idx) {
                        return false;
                    }
                    let a = meta[idx].area_m2;
                    a >= min_area && a <= max_area
                })
                .collect();
            if vp_ids.is_empty() {
                return Vec::new();
            }
            let vp_sc = scorer.score_ids(&self.db, &self.pool, &vp_ids);
            let mut hits: Vec<(u32, f32)> = vp_ids
                .into_iter()
                .zip(vp_sc)
                .filter(|&(_, s)| s >= cutoff)
                .collect();
            hits.sort_by(|a, b| b.1.total_cmp(&a.1));
            let ord_ids: Vec<u32> = hits.iter().map(|&(id, _)| id).collect();
            let ord_sc: Vec<f32> = hits.iter().map(|&(_, s)| s).collect();
            let (kept_ids, kept_sc) = dedup_spatial(&self.db, &ord_ids, &ord_sc, 1_200, is_prob, 0.0);
            return kept_ids
                .into_iter()
                .zip(kept_sc)
                .map(|(id, sc)| pack_item(&self.db, id as usize, sc, if is_prob { Some(sc) } else { None }))
                .collect();
        }

        // Zoomed out (>8,000 objects in viewport): instant slice from global top-K session.
        let q = self.q_sessions.lock().unwrap();
        let Some(sess) = q.iter().find(|s| s.sid == sid) else {
            return Vec::new();
        };
        self.slice_session_in_box(sess, xmin, ymin, xmax, ymax, cutoff)
    }

    fn slice_session_in_box(
        &self,
        sess: &QuerySession,
        xmin: f32,
        ymin: f32,
        xmax: f32,
        ymax: f32,
        cutoff: f32,
    ) -> Vec<MatchItem> {
        let meta = self.db.meta();
        let mut out = Vec::new();
        for (&id, &sc) in sess.ids.iter().zip(&sess.scores) {
            if sc < cutoff {
                break; // `sess.scores` is sorted descending
            }
            let b = meta[id as usize].bbox_tm35;
            if b[2] >= xmin && b[0] <= xmax && b[3] >= ymin && b[1] <= ymax {
                out.push(pack_item(&self.db, id as usize, sc, if sess.is_prob { Some(sc) } else { None }));
                if out.len() >= 1_000 {
                    break;
                }
            }
        }
        out
    }

    pub fn sample_refine(&self, sid: &str, seen_ids: &[usize]) -> Vec<RefineTile> {
        let q = self.q_sessions.lock().unwrap();
        let Some(sess) = q.iter().find(|s| s.sid == sid) else {
            return Vec::new();
        };
        let meta = self.db.meta();
        let mut seen: HashSet<usize> = seen_ids.iter().copied().collect();
        let mut rng = XorShift64::from_clock();
        let mut chosen: Vec<(usize, f32)> = Vec::new();

        if sess.is_prob {
            for (bi, (lo, hi, want)) in [(0.80f32, 1.01f32, 4usize), (0.45, 0.80, 4), (0.18, 0.45, 4)]
                .into_iter()
                .enumerate()
            {
                let mut pool: Vec<usize> = sess
                    .scores
                    .iter()
                    .enumerate()
                    .filter(|&(_, &s)| s >= lo && s < hi)
                    .map(|(k, _)| k)
                    .collect();
                rng.shuffle(&mut pool);
                let mut got = 0;
                for k in pool {
                    let oi = sess.ids[k] as usize;
                    if seen.insert(oi) {
                        chosen.push((oi, sess.scores[k]));
                        got += 1;
                        if got >= want {
                            break;
                        }
                    }
                }
                if got < want {
                    if let Some(s1) = &sess.s1_strata {
                        let mut rpool = s1.samples[bi].clone();
                        rng.shuffle(&mut rpool);
                        for (id, sv) in rpool {
                            let oi = id as usize;
                            if seen.insert(oi) {
                                chosen.push((oi, sv));
                                got += 1;
                                if got >= want {
                                    break;
                                }
                            }
                        }
                    }
                }
            }
        }
        if chosen.len() < 12 {
            for (a_i, b_i, want) in [(0usize, 40usize, 4usize), (40, 300, 4), (300, 1500, 4)] {
                let hi = b_i.min(sess.ids.len());
                if a_i >= hi {
                    continue;
                }
                let mut pool: Vec<usize> = (a_i..hi).collect();
                rng.shuffle(&mut pool);
                let mut got = 0;
                for k in pool {
                    let oi = sess.ids[k] as usize;
                    if seen.insert(oi) {
                        chosen.push((oi, sess.scores[k]));
                        got += 1;
                        if got >= want || chosen.len() >= 12 {
                            break;
                        }
                    }
                }
                if chosen.len() >= 12 {
                    break;
                }
            }
        }
        chosen.sort_by(|a, b| b.1.total_cmp(&a.1));
        chosen.truncate(12);
        chosen
            .into_iter()
            .map(|(oi, sv)| RefineTile {
                id: oi,
                area: (meta[oi].area_m2 * 10.0).round() * 0.1,
                score: sv,
                prob: if sess.is_prob { Some(sv) } else { None },
            })
            .collect()
    }

    pub fn count_init(&self, sid: &str) -> Option<CountInitResponse> {
        let (label, is_prob, ids, scores, s1_strata) = {
            let q = self.q_sessions.lock().unwrap();
            let s = q.iter().find(|s| s.sid == sid)?;
            (s.label.clone(), s.is_prob, s.ids.clone(), s.scores.clone(), s.s1_strata.clone())
        };
        Some(self.counts.init(label, is_prob, &ids, &scores, s1_strata.as_ref(), self.db.meta()))
    }

    pub fn count_draw(&self, csid: &str, alloc: &HashMap<String, usize>) -> Option<CountDrawResponse> {
        self.counts.draw(csid, alloc, self.db.meta())
    }

    pub fn viewport_objects(&self, lon0: f64, lat0: f64, lon1: f64, lat1: f64, limit: usize) -> Vec<MatchItem> {
        let (ax, ay) = wgs84_to_tm35(lon0, lat0);
        let (bx, by) = wgs84_to_tm35(lon1, lat1);
        let ids = self.db.viewport_objects(
            ax.min(bx) as f32,
            ay.min(by) as f32,
            ax.max(bx) as f32,
            ay.max(by) as f32,
            limit,
        );
        ids.into_iter()
            .filter(|&id| self.is_in_border(id as usize))
            .map(|id| pack_item(&self.db, id as usize, 1.0, None))
            .collect()
    }

    pub fn pick_object(&self, lon: f64, lat: f64) -> MatchItem {
        let (x, y) = wgs84_to_tm35(lon, lat);
        let id = self.db.object_at_tm35(x as f32, y as f32, &self.in_border);
        pack_item(&self.db, id, 1.0, None)
    }

    // --- Internal retrieval dispatch ---

    #[inline]
    fn stage1_want(db: &CfObj, want_each: usize) -> usize {
        if db.n() > 500_000 { 5_000.min(want_each) } else { 2_000.min(want_each) }
    }

    #[inline]
    fn make_filter<'a>(&'a self, req: &SearchRequest, exclude: &'a [u32]) -> Stage1Filter<'a> {
        Stage1Filter {
            in_border: &self.in_border,
            min_area: req.min_area,
            max_area: req.max_area,
            exclude,
        }
    }

    fn score_2stage(
        &self,
        db: &CfObj,
        q_fg: &[f32; FULL_DIMS],
        q_ctx: &[f32; FULL_DIMS],
        want_each: usize,
        filter: &Stage1Filter<'_>,
        calib_prob: bool,
    ) -> TwoStageResult {
        let want = Self::stage1_want(db, want_each);
        let (qf_p, bf) = CfObj::project_query(q_fg, db.mu_fg(), db.proj_fg());
        let (qc_p, bc) = CfObj::project_query(q_ctx, db.mu_ctx(), db.proj_ctx());
        let (fg_calib, ctx_calib) = if calib_prob {
            let ls = db.hdr.logit_scale;
            let lb = db.hdr.logit_bias;
            (Stage1Calib::prob(ls, ls * bf + lb), Stage1Calib::prob(ls, ls * bc + lb))
        } else {
            let sd_f = pca_proj_std(&qf_p, db.eig_fg());
            let sd_c = pca_proj_std(&qc_p, db.eig_ctx());
            (Stage1Calib::zscore(1.0 / sd_f, 0.0), Stage1Calib::zscore(1.0 / sd_c, 0.0))
        };
        let r_fg = db.stage1_sq4_scan(&self.pool, false, &qf_p, want, filter, Some(&fg_calib));
        let r_ctx = db.stage1_sq4_scan(&self.pool, true, &qc_p, want, filter, Some(&ctx_calib));
        let mut cand = r_fg.ids;
        cand.extend_from_slice(&r_ctx.ids);
        cand.sort_unstable();
        cand.dedup();
        let (sf, sc) = db.stage2_rerank_dual(&self.pool, &cand, &qf_p, bf, &qc_p, bc);
        TwoStageResult { cand, sf, sc, fg_s1: r_fg.strata, ctx_s1: r_ctx.strata }
    }

    fn score_color_text(
        &self,
        db: &CfObj,
        color: &'static str,
        noun: &str,
        filter: &Stage1Filter<'_>,
    ) -> SingleTextResult {
        let (params, q_s1_fg) = build_color_attr_query(db, color, noun, |s| self.embed_text(s));
        let want_col = if db.n() > 500_000 { 10_000 } else { 3_000 };
        let q_target = &params.color_queries[params.target_idx].0;
        let r_col = db.stage1_sq4_scan(&self.pool, false, &q_s1_fg, want_col, filter, None);
        let r_raw = db.stage1_sq4_scan(&self.pool, false, q_target, want_col * 2 / 5, filter, None);
        let r_ctx = db.stage1_sq4_scan(&self.pool, true, &params.q_noun_ctx, want_col / 6, filter, None);
        let mut cand = r_col.ids;
        cand.extend_from_slice(&r_raw.ids);
        cand.extend_from_slice(&r_ctx.ids);
        cand.sort_unstable();
        cand.dedup();
        let scores = score_color_attr_ids(db, &self.pool, &cand, &params);
        SingleTextResult {
            ids: cand,
            scores,
            is_prob: true,
            mode: format!("color ({color} {noun})"),
            s1_strata: None,
            scorer: QueryScorer::ColorAttr { params, clf: None },
        }
    }

    fn score_single_text(
        &self,
        db: &CfObj,
        expr: &str,
        use_qe: bool,
        filter: &Stage1Filter<'_>,
    ) -> SingleTextResult {
        if let Some((color, noun)) = parse_color_query(expr) {
            return self.score_color_text(db, color, &noun, filter);
        }
        let want = Self::stage1_want(db, 8_000);
        let (tv, is_contrastive) = self.embed_contrastive(expr);
        let (qf_p, bf) = CfObj::project_query(&tv, db.mu_fg(), db.proj_fg());
        let (qc_p, bc) = CfObj::project_query(&tv, db.mu_ctx(), db.proj_ctx());
        let TwoStageResult { cand, sf: cf, sc: cc, fg_s1, ctx_s1 } =
            self.score_2stage(db, &tv, &tv, 8_000, filter, !is_contrastive);
        if is_contrastive {
            let z = city_z_mmap(db, &self.pool, &cand, &qf_p, &qc_p, 0.35);
            let s1 = fg_s1.filter(|s| s.total() > want);
            let scorer = QueryScorer::Text { qf_p, bf, qc_p, bc, w_ctx: 0.35, is_prob: false, qe: None, clf: None };
            return SingleTextResult { ids: cand, scores: z, is_prob: false, mode: "algebra".into(), s1_strata: s1, scorer };
        }
        let (probs, w_ctx, mode, qe) = finalize_text_stage2(db, &self.pool, &cand, &cf, &cc, use_qe);
        let s1 = (if w_ctx >= 0.50 { ctx_s1 } else { fg_s1 }).filter(|s| s.total() > want);
        let scorer = QueryScorer::Text { qf_p, bf, qc_p, bc, w_ctx, is_prob: true, qe, clf: None };
        SingleTextResult { ids: cand, scores: probs, is_prob: true, mode, s1_strata: s1, scorer }
    }

    fn score_rare(&self, db: &CfObj, req: &SearchRequest) -> SparseRaw {
        let mut ids = Vec::new();
        let mut sc = Vec::new();
        for (i, m) in db.meta().iter().enumerate() {
            let r = m.rarity();
            if r.is_finite() && m.area_m2 >= req.min_area && m.area_m2 <= req.max_area {
                ids.push(i as u32);
                sc.push(r);
            }
        }
        keep_top_n(&mut ids, &mut sc, 4000);
        SparseRaw::simple(ids, sc, false, "rare (Mahalanobis)".into())
    }

    fn score_spatial_join(
        &self,
        db: &CfObj,
        lhs: String,
        rel: SpatialRel,
        rhs: String,
        use_qe: bool,
        base_filter: &Stage1Filter<'_>,
    ) -> SparseRaw {
        let meta = db.meta();
        let a_res = self.score_single_text(db, &lhs, use_qe, base_filter);
        let rhs_filter = Stage1Filter { in_border: &self.in_border, ..Stage1Filter::NONE };
        let b_res = self.score_single_text(db, &rhs, false, &rhs_filter);
        let (cand_a, sc_a, is_prob_a) = (a_res.ids, a_res.scores, a_res.is_prob);
        let (cand_b, sc_b, is_prob_b) = (b_res.ids, b_res.scores, b_res.is_prob);
        let th_b = if is_prob_b { 0.40 } else { 4.2 };
        let mut b_pairs: Vec<(u32, f32)> = cand_b
            .iter()
            .copied()
            .zip(sc_b.iter().copied())
            .filter(|&(_, s)| s >= th_b)
            .collect();
        if b_pairs.len() < 5 {
            b_pairs = cand_b.iter().copied().zip(sc_b.iter().copied()).collect();
            b_pairs.sort_by(|a, b| b.1.total_cmp(&a.1));
            b_pairs.truncate(60);
        }
        let (rel_name, dist_m) = match rel {
            SpatialRel::Near(d) => ("near", d),
            SpatialRel::Far(d) => ("far", d),
            SpatialRel::Inside => ("inside", 0.0),
        };
        let max_r = match rel {
            SpatialRel::Inside => {
                let max_a = b_pairs.iter().map(|&(bi, _)| meta[bi as usize].area_m2).fold(0.0f32, f32::max);
                (max_a.sqrt() * 1.2 + 20.0).min(250.0)
            }
            SpatialRel::Near(d) | SpatialRel::Far(d) => d,
        };
        let mut grid = SpatialGrid::new(max_r.max(40.0));
        for (k, &(bi, _)) in b_pairs.iter().enumerate() {
            let (bx, by) = meta[bi as usize].center();
            grid.insert(bx, by, k);
        }

        let mut out_ids = Vec::new();
        let mut out_sc = Vec::new();
        for (&ai, &as_) in cand_a.iter().zip(&sc_a) {
            let ma = &meta[ai as usize];
            let (ax, ay) = ma.center();
            let keep = match rel {
                SpatialRel::Inside => {
                    let mut hit = false;
                    grid.for_each_in_box(ax - max_r, ay - max_r, ax + max_r, ay + max_r, |k| {
                        let mb = &meta[b_pairs[k].0 as usize];
                        let bb = mb.bbox_tm35;
                        if ma.area_m2 < 0.75 * mb.area_m2
                            && ax >= bb[0] && ax <= bb[2]
                            && ay >= bb[1] && ay <= bb[3]
                        {
                            hit = true;
                        }
                    });
                    hit
                }
                SpatialRel::Near(d) => {
                    let d2 = d * d;
                    let mut hit = false;
                    grid.for_each_in_box(ax - d, ay - d, ax + d, ay + d, |k| {
                        let (bx, by) = meta[b_pairs[k].0 as usize].center();
                        if (ax - bx) * (ax - bx) + (ay - by) * (ay - by) <= d2 {
                            hit = true;
                        }
                    });
                    hit
                }
                SpatialRel::Far(d) => {
                    let d2 = d * d;
                    let mut too_close = false;
                    grid.for_each_in_box(ax - d, ay - d, ax + d, ay + d, |k| {
                        let (bx, by) = meta[b_pairs[k].0 as usize].center();
                        if (ax - bx) * (ax - bx) + (ay - by) * (ay - by) < d2 {
                            too_close = true;
                        }
                    });
                    !too_close
                }
            };
            if keep {
                out_ids.push(ai);
                out_sc.push(as_);
            }
        }
        b_pairs.sort_by(|a, b| b.1.total_cmp(&a.1));
        let b_ids_ord: Vec<u32> = b_pairs.iter().map(|&(i, _)| i).collect();
        let b_sc_ord: Vec<f32> = b_pairs.iter().map(|&(_, s)| s).collect();
        let (b_kept, _) = dedup_spatial(db, &b_ids_ord, &b_sc_ord, 150, is_prob_b, 0.0);
        let anchors = b_kept.into_iter().map(|ai| pack_item(db, ai as usize, 1.0, None)).collect();
        SparseRaw {
            ids: out_ids,
            scores: out_sc,
            s1_strata: None,
            scorer: QueryScorer::SessionOnly,
            is_prob: is_prob_a,
            mode: format!("join: {rel_name} {}m", dist_m as i32),
            anchors,
            join: Some(JoinMeta { rel: rel_name, dist_m, lhs, rhs }),
        }
    }

    fn score_visual(&self, db: &CfObj, req: &SearchRequest) -> SparseRaw {
        let want = Self::stage1_want(db, 2_500);
        let pos_u32: Vec<u32> = req.pos_ids.iter().filter(|&&id| id < db.n()).map(|&id| id as u32).collect();
        let neg_u32: Vec<u32> = req.neg_ids.iter().filter(|&&id| id < db.n()).map(|&id| id as u32).collect();
        let pos_set: HashSet<u32> = pos_u32.iter().copied().collect();
        let neg_set: HashSet<u32> = neg_u32.iter().copied().collect();

        let mut wf = [0.0f32; PCA_DIMS];
        let mut wc = [0.0f32; PCA_DIMS];
        for &pid in &pos_u32 {
            let vf = db.pca_vec_fg(pid as usize);
            let vc = db.pca_vec_ctx(pid as usize);
            for d in 0..PCA_DIMS {
                wf[d] += vf[d];
                wc[d] += vc[d];
            }
        }
        let eig_f = db.eig_fg();
        let eig_c = db.eig_ctx();
        for d in 0..PCA_DIMS {
            wf[d] /= eig_f[d] + WHITEN_INV_RIDGE;
            wc[d] /= eig_c[d] + WHITEN_INV_RIDGE;
        }
        l2_normalize_512(&mut wf);
        l2_normalize_512(&mut wc);

        let v_filter = self.make_filter(req, &neg_u32);
        let sd_f = pca_proj_std(&wf, eig_f);
        let clf_opt = if !pos_u32.is_empty() && !neg_u32.is_empty() {
            let pos_vecs: Vec<[f32; PCA_DIMS]> = pos_u32.iter().map(|&id| db.whitened_fg_unit(id as usize)).collect();
            let neg_vecs: Vec<[f32; PCA_DIMS]> = neg_u32.iter().map(|&id| db.whitened_fg_unit(id as usize)).collect();
            let (bg_vecs, bg_scale) = collect_background_vecs(
                db, &self.pool, &self.in_border, &pos_u32, &pos_set, &neg_set, &pos_vecs, &neg_vecs,
            );
            let reg = adaptive_logreg_reg(pos_vecs.len());
            let (w_sep, b_sep) = fit_semi_logreg(&pos_vecs, &neg_vecs, &bg_vecs, reg, 2.0, 3.0 * bg_scale);
            Some(LinearClf { w: w_sep, b: b_sep, subtractive_only: false, pos_set, neg_set })
        } else {
            None
        };

        let (r_fg, r_ctx, is_prob) = if let Some(c) = &clf_opt {
            let fb_ids: Vec<usize> = req.pos_ids.iter().chain(&req.neg_ids).copied().collect();
            let r_typ = typical_whitened_fg_norm(db, &fb_ids);
            let (wf_scan, b_scan) = combine_linear_with_whitened(
                &wf, 0.60 / sd_f, -1.50, &c.w, 1.0, c.b, r_typ, eig_f,
            );
            let calib = Stage1Calib::prob(1.0, b_scan);
            let fg = db.stage1_sq4_scan(&self.pool, false, &wf_scan, want, &v_filter, Some(&calib));
            let ctx = db.stage1_sq4_scan(&self.pool, true, &wc, want / 4, &v_filter, None);
            (fg, ctx, true)
        } else {
            let calib = Stage1Calib::zscore(1.0 / sd_f, 0.0);
            let fg = db.stage1_sq4_scan(&self.pool, false, &wf, want, &v_filter, Some(&calib));
            let ctx = db.stage1_sq4_scan(&self.pool, true, &wc, want, &v_filter, None);
            (fg, ctx, false)
        };

        let mut cand = r_fg.ids;
        cand.extend_from_slice(&r_ctx.ids);
        cand.extend_from_slice(&pos_u32);
        cand.sort_unstable();
        cand.dedup();

        let scorer = QueryScorer::Visual { wf, wc, clf: clf_opt };
        let sc = scorer.score_ids(db, &self.pool, &cand);
        let s1_strata = r_fg.strata.filter(|s| s.total() > want);
        let mode = if !req.neg_ids.is_empty() { "visual-refined" } else { "visual" };
        SparseRaw::with_strata(cand, sc, s1_strata, scorer, is_prob, mode.into())
    }

    fn score_refined_text(&self, db: &CfObj, text_clean: &str, req: &SearchRequest) -> SparseRaw {
        let want = Self::stage1_want(db, 8_000);
        let pos_u32: Vec<u32> = req.pos_ids.iter().filter(|&&id| id < db.n()).map(|&id| id as u32).collect();
        let neg_u32: Vec<u32> = req.neg_ids.iter().filter(|&&id| id < db.n()).map(|&id| id as u32).collect();
        let pos_set: HashSet<u32> = pos_u32.iter().copied().collect();
        let neg_set: HashSet<u32> = neg_u32.iter().copied().collect();
        let pos_vecs: Vec<[f32; PCA_DIMS]> = pos_u32.iter().map(|&id| db.whitened_fg_unit(id as usize)).collect();
        let neg_vecs: Vec<[f32; PCA_DIMS]> = neg_u32.iter().map(|&id| db.whitened_fg_unit(id as usize)).collect();
        let ref_filter = self.make_filter(req, &neg_u32);

        let init = self.score_single_text(db, text_clean, req.use_qe, &ref_filter);
        let is_prob = init.is_prob;
        let is_color = init.scorer.is_color_attr();
        let (tv, _) = self.embed_contrastive(text_clean);
        let (qf_p, bf) = CfObj::project_query(&tv, db.mu_fg(), db.proj_fg());
        let (qc_p, _bc) = CfObj::project_query(&tv, db.mu_ctx(), db.proj_ctx());
        let eig_f = db.eig_fg();
        let (ls, lb) = (db.hdr.logit_scale, db.hdr.logit_bias);
        let base_scale = if is_prob { ls } else { 1.0 / pca_proj_std(&qf_p, eig_f) };
        let base_bias = if is_prob { ls * bf + lb } else { 0.0 };

        let (cand, sc, s1_strata, scorer) = match (!pos_vecs.is_empty(), !neg_vecs.is_empty()) {
            (true, _) => {
                let train_pos = if is_prob && pos_vecs.len() < 5 && !init.ids.is_empty() {
                    let neg_is_base_hit = if !neg_u32.is_empty() {
                        let ns = init.scorer.score_ids(db, &self.pool, &neg_u32);
                        ns.iter().sum::<f32>() / ns.len().max(1) as f32 >= 0.45
                    } else {
                        false
                    };
                    mine_few_shot_positives(
                        db, &init.ids, &init.scores, &pos_vecs, &neg_vecs, &pos_set, &neg_set, neg_is_base_hit,
                    )
                } else {
                    pos_vecs
                };

                let (bg_vecs, bg_scale) = collect_background_vecs(
                    db, &self.pool, &self.in_border, &pos_u32, &pos_set, &neg_set, &train_pos, &neg_vecs,
                );
                let reg = adaptive_logreg_reg(train_pos.len());
                let (w_neg, w_bg) = if neg_vecs.is_empty() { (0.0, 3.0) } else { (1.5, 2.0 * bg_scale) };
                let (w, b) = fit_semi_logreg(&train_pos, &neg_vecs, &bg_vecs, reg, w_neg, w_bg);
                let fb_ids: Vec<usize> = req.pos_ids.iter().chain(&req.neg_ids).copied().collect();
                let r_typ = typical_whitened_fg_norm(db, &fb_ids);
                let s1_base_w = if is_prob { 0.40 } else { 0.65 };
                let s1_clf_w = if is_prob { 1.0 } else { 0.5 };
                let (q_comb, b_comb) = combine_linear_with_whitened(
                    &qf_p, s1_base_w * base_scale, s1_base_w * base_bias, &w, s1_clf_w, s1_clf_w * b, r_typ, eig_f,
                );
                let calib = if is_prob { Stage1Calib::prob(1.0, b_comb) } else { Stage1Calib::zscore(1.0, b_comb) };
                let r_fg = db.stage1_sq4_scan(&self.pool, false, &q_comb, want, &ref_filter, Some(&calib));
                let r_ctx = db.stage1_sq4_scan(&self.pool, true, &qc_p, want / 4, &ref_filter, None);

                let mut cand = init.ids;
                cand.extend_from_slice(&r_fg.ids);
                cand.extend_from_slice(&r_ctx.ids);
                cand.extend_from_slice(&pos_u32);
                cand.sort_unstable();
                cand.dedup();
                let clf = LinearClf { w, b, subtractive_only: false, pos_set, neg_set };
                let scorer = init.scorer.with_clf(clf, !is_color);
                let sc = scorer.score_ids(db, &self.pool, &cand);
                let s1_out = if is_color { None } else { r_fg.strata.filter(|s| s.total() > want) };
                (cand, sc, s1_out, scorer)
            }
            (false, true) => {
                let (mut cand, mut base_sc, init_s1) = (init.ids, init.scores, init.s1_strata);
                let (auto_pos, auto_pos_ids) = mine_subtractive_positives(db, &cand, &base_sc, &neg_vecs, &neg_set);
                if auto_pos.is_empty() {
                    (cand, base_sc, init_s1, init.scorer)
                } else {
                    let (w, b) = fit_semi_logreg(&auto_pos, &neg_vecs, &[], 0.02, 1.5, 0.0);
                    let m_pos = auto_pos.iter().map(|v| dot_512(&w, v) + b).sum::<f32>() / auto_pos.len() as f32;
                    let fb_ids: Vec<usize> = auto_pos_ids.iter().chain(&req.neg_ids).copied().collect();
                    let r_typ = typical_whitened_fg_norm(db, &fb_ids);
                    let w_mult = if is_prob { 0.85 } else { 0.42 };
                    let (q_comb, b_comb) = combine_linear_with_whitened(
                        &qf_p, base_scale, base_bias, &w, w_mult, w_mult * (b - m_pos.max(0.0)), r_typ, eig_f,
                    );
                    let calib = if is_prob { Stage1Calib::prob(1.0, b_comb) } else { Stage1Calib::zscore(1.0, b_comb) };
                    let r_fg = db.stage1_sq4_scan(&self.pool, false, &q_comb, want, &ref_filter, Some(&calib));
                    let cand_set: HashSet<u32> = cand.iter().copied().collect();
                    let new_only: Vec<u32> = r_fg.ids.into_iter().filter(|id| !cand_set.contains(id)).collect();
                    if !new_only.is_empty() {
                        let ex_sc = init.scorer.score_ids(db, &self.pool, &new_only);
                        cand.extend_from_slice(&new_only);
                        base_sc.extend_from_slice(&ex_sc);
                    }
                    let clf = LinearClf { w, b, subtractive_only: true, pos_set, neg_set };
                    let delta = db.whitened_fg_linear(&self.pool, &cand, &clf.w, clf.b);
                    let sc = apply_text_clf(&cand, &base_sc, &delta, is_prob, &clf);
                    let scorer = init.scorer.with_clf(clf, false);
                    let s1_out = if is_color { None } else { r_fg.strata.filter(|s| s.total() > want) };
                    (cand, sc, s1_out, scorer)
                }
            }
            (false, false) => (Vec::new(), Vec::new(), None, QueryScorer::SessionOnly),
        };
        SparseRaw::with_strata(
            cand, sc, s1_strata, scorer, is_prob, format!("refined ({}+/{}−)", req.pos_ids.len(), req.neg_ids.len()),
        )
    }

    fn score_sparse(&self, db: &CfObj, req: &SearchRequest) -> SparseRaw {
        if req.rare {
            return self.score_rare(db, req);
        }
        let text_clean = req.text.trim();
        let has_txt = !text_clean.is_empty();
        let has_fb = !req.pos_ids.is_empty() || !req.neg_ids.is_empty();
        let base_filter = self.make_filter(req, &[]);

        let mut raw = if has_txt && !has_fb {
            if let Some((lhs, rel, rhs)) = parse_spatial_query(text_clean) {
                self.score_spatial_join(db, lhs, rel, rhs, req.use_qe, &base_filter)
            } else {
                let res = self.score_single_text(db, text_clean, req.use_qe, &base_filter);
                SparseRaw::with_strata(res.ids, res.scores, res.s1_strata, res.scorer, res.is_prob, res.mode)
            }
        } else if !has_txt {
            self.score_visual(db, req)
        } else {
            self.score_refined_text(db, text_clean, req)
        };

        if req.min_area > 0.0 || req.max_area < 1e8 {
            let meta = db.meta();
            let mut f_ids = Vec::new();
            let mut f_sc = Vec::new();
            for (&id, &s) in raw.ids.iter().zip(&raw.scores) {
                let a = meta[id as usize].area_m2;
                if a >= req.min_area && a <= req.max_area {
                    f_ids.push(id);
                    f_sc.push(s);
                }
            }
            raw.ids = f_ids;
            raw.scores = f_sc;
        }
        raw
    }

    fn build_session(
        &self,
        sid: String,
        label: String,
        raw: SparseRaw,
        rare: bool,
        min_area: f32,
        max_area: f32,
    ) -> QuerySession {
        if raw.ids.is_empty() {
            return QuerySession {
                sid,
                label,
                ids: Vec::new(),
                scores: Vec::new(),
                s1_strata: raw.s1_strata,
                scorer: raw.scorer,
                min_area,
                max_area,
                is_prob: raw.is_prob,
                mode: raw.mode,
                suggested_th: if raw.is_prob { 0.50 } else { 4.5 },
                anchors: raw.anchors,
                join: raw.join,
            };
        }
        let mut ord: Vec<usize> = (0..raw.ids.len())
            .filter(|&k| self.is_in_border(raw.ids[k] as usize))
            .collect();
        ord.sort_by(|&a, &b| raw.scores[b].total_cmp(&raw.scores[a]));
        let ord_ids: Vec<u32> = ord.iter().map(|&k| raw.ids[k]).collect();
        let ord_sc: Vec<f32> = ord.iter().map(|&k| raw.scores[k]).collect();
        let anchors: Vec<MatchItem> = raw.anchors.into_iter().filter(|a| self.is_in_border(a.id)).collect();
        let (ids, scores) = dedup_spatial(&self.db, &ord_ids, &ord_sc, 25_000, raw.is_prob, if rare { 40.0 } else { 0.0 });
        let suggested_th = raw.scorer.suggested_th(raw.is_prob, rare, &scores);
        QuerySession {
            sid,
            label,
            ids,
            scores,
            s1_strata: raw.s1_strata,
            scorer: raw.scorer,
            min_area,
            max_area,
            is_prob: raw.is_prob,
            mode: raw.mode,
            suggested_th,
            anchors,
            join: raw.join,
        }
    }

    fn format_session(&self, sess: &QuerySession, t0: Instant) -> SearchResponse {
        let top_k = sess.ids.len().min(250);
        let candidates: Vec<MatchItem> = (0..top_k)
            .map(|k| pack_item(&self.db, sess.ids[k] as usize, sess.scores[k], if sess.is_prob { Some(sess.scores[k]) } else { None }))
            .collect();
        let s2_matches = sess.scores.iter().take_while(|&&s| s >= sess.suggested_th).count();
        let total_matches = if sess.is_prob {
            let s1_ge50 = sess.s1_strata.as_ref().map_or(0, |s| s.counts[0] + s.counts[1]);
            s2_matches.max(s1_ge50)
        } else {
            s2_matches
        };
        let h_cut = if sess.is_prob { 0.30 } else { sess.suggested_th * 0.85 };
        let meta = self.db.meta();
        let affine = Tm35Affine::from_bounds_tm35(self.db.hdr.bounds_tm35);
        let mut heat = Vec::new();
        for (&id, &sc) in sess.ids.iter().zip(&sess.scores).take(25_000) {
            if sc < h_cut {
                break;
            }
            let (cx, cy) = meta[id as usize].center();
            let (lon, lat) = affine.to_wgs84(cx, cy);
            heat.push([lon, lat, sc]);
        }
        SearchResponse {
            sid: sess.sid.clone(),
            mode: sess.mode.clone(),
            year: self.year,
            is_prob: sess.is_prob,
            ms: t0.elapsed().as_secs_f64() * 1000.0,
            n_objects: self.db.n(),
            total_matches,
            suggested_th: sess.suggested_th,
            min_score: if top_k > 0 { sess.scores[top_k - 1] } else { 0.0 },
            max_score: sess.scores.first().copied().unwrap_or(1.0),
            candidates,
            anchors: sess.anchors.clone(),
            join: sess.join.clone(),
            heat,
        }
    }
}

struct SingleTextResult {
    ids: Vec<u32>,
    scores: Vec<f32>,
    is_prob: bool,
    mode: String,
    s1_strata: Option<Stage1Strata>,
    scorer: QueryScorer,
}

struct TwoStageResult {
    cand: Vec<u32>,
    sf: Vec<f32>,
    sc: Vec<f32>,
    fg_s1: Option<Stage1Strata>,
    ctx_s1: Option<Stage1Strata>,
}

struct SparseRaw {
    ids: Vec<u32>,
    scores: Vec<f32>,
    s1_strata: Option<Stage1Strata>,
    scorer: QueryScorer,
    is_prob: bool,
    mode: String,
    anchors: Vec<MatchItem>,
    join: Option<JoinMeta>,
}

impl SparseRaw {
    fn simple(ids: Vec<u32>, scores: Vec<f32>, is_prob: bool, mode: String) -> Self {
        Self { ids, scores, s1_strata: None, scorer: QueryScorer::SessionOnly, is_prob, mode, anchors: Vec::new(), join: None }
    }

    fn with_strata(
        ids: Vec<u32>,
        scores: Vec<f32>,
        s1_strata: Option<Stage1Strata>,
        scorer: QueryScorer,
        is_prob: bool,
        mode: String,
    ) -> Self {
        Self { ids, scores, s1_strata, scorer, is_prob, mode, anchors: Vec::new(), join: None }
    }
}

fn pack_item(db: &CfObj, id: usize, score: f32, prob: Option<f32>) -> MatchItem {
    let m = &db.meta()[id];
    let b = m.bbox_tm35;
    let (lon0, lat0) = tm35_to_wgs84(b[0] as f64, b[1] as f64);
    let (lon1, lat1) = tm35_to_wgs84(b[2] as f64, b[3] as f64);
    let half_px = if m.scale_id() == 0 { 0.05 } else { 0.20 };
    let x0 = b[0] as f64 + half_px;
    let x1 = (b[2] as f64 - half_px).max(x0 + 0.05);
    let y0 = b[1] as f64 + half_px;
    let y1 = (b[3] as f64 - half_px).max(y0 + 0.05);
    let (pl0, pa0) = tm35_to_wgs84(x0, y0);
    let (pl1, pa1) = tm35_to_wgs84(x1, y1);
    let p = db.poly_u8(id);
    let mut poly = Vec::with_capacity(16);
    for &[ux, uy] in p {
        let lon = pl0 + (ux as f64 / 255.0) * (pl1 - pl0);
        let lat = pa1 - (uy as f64 / 255.0) * (pa1 - pa0);
        if poly.last().is_none_or(|&[lx, ly]: &[f64; 2]| (lx - lon).abs() > 1e-7 || (ly - lat).abs() > 1e-7) {
            poly.push([lon, lat]);
        }
    }
    MatchItem {
        id,
        lon: 0.5 * (lon0 + lon1),
        lat: 0.5 * (lat0 + lat1),
        bbox_wgs: [lon0, lat0, lon1, lat1],
        area: (m.area_m2 * 10.0).round() * 0.1,
        scale: m.scale_id(),
        score,
        prob,
        poly,
    }
}

/// Spatial-grid deduplication over score-sorted objects (~1-2 ms).
fn dedup_spatial(db: &CfObj, ord_ids: &[u32], ord_sc: &[f32], max_keep: usize, is_prob: bool, min_dist: f32) -> (Vec<u32>, Vec<f32>) {
    let n = ord_ids.len().min(max_keep.saturating_mul(3));
    if n == 0 {
        return (Vec::new(), Vec::new());
    }
    let meta = db.meta();
    let cell_sz = if min_dist > 0.0 { min_dist } else { 25.0 };
    let pad = if min_dist > 0.0 { min_dist } else { 0.0 };
    let delta_tol = if is_prob { 0.14 } else { 0.70 };
    let mut grid = SpatialGrid::new(cell_sz);
    let mut kept_ids = Vec::with_capacity(max_keep.min(n));
    let mut kept_sc = Vec::with_capacity(max_keep.min(n));
    let mut kept_box: Vec<[f32; 4]> = Vec::with_capacity(max_keep.min(n));
    let mut kept_area: Vec<f32> = Vec::with_capacity(max_keep.min(n));
    let mut kept_cxy: Vec<(f32, f32)> = Vec::with_capacity(max_keep.min(n));
    let mut alive: Vec<bool> = Vec::with_capacity(max_keep.min(n));

    for idx_r in 0..n {
        let s = ord_sc[idx_r];
        if !s.is_finite() || (is_prob && s < 0.12 && kept_ids.len() >= 250) {
            break;
        }
        let oi = ord_ids[idx_r];
        let m = &meta[oi as usize];
        let b = m.bbox_tm35;
        let (cx, cy) = m.center();
        let a1 = ((b[2] - b[0]) * (b[3] - b[1])).max(1.0);
        let mut skip = false;
        let mut to_kill = Vec::new();

        grid.for_each_in_box(b[0] - pad, b[1] - pad, b[2] + pad, b[3] + pad, |sl| {
            if skip || !alive[sl] {
                return;
            }
            if min_dist > 0.0 {
                let (kx, ky) = kept_cxy[sl];
                if (cx - kx) * (cx - kx) + (cy - ky) * (cy - ky) < min_dist * min_dist {
                    skip = true;
                    return;
                }
            }
            let pb = kept_box[sl];
            let iw = b[2].min(pb[2]) - b[0].max(pb[0]);
            if iw <= 0.0 {
                return;
            }
            let ih = b[3].min(pb[3]) - b[1].max(pb[1]);
            if ih <= 0.0 {
                return;
            }
            let inter = iw * ih;
            let pa = kept_area[sl];
            if inter / (a1 + pa - inter + 1e-6) >= 0.40 {
                skip = true;
                return;
            }
            if a1 < 0.38 * pa && (inter / a1) >= 0.70 {
                skip = true;
                return;
            }
            if pa < 0.38 * a1 && (inter / pa) >= 0.70 && s >= kept_sc[sl] - delta_tol {
                to_kill.push(sl);
            }
        });
        if skip {
            continue;
        }
        for sl in to_kill {
            alive[sl] = false;
        }

        let slot = kept_ids.len();
        kept_ids.push(oi);
        kept_sc.push(s);
        kept_box.push(b);
        kept_area.push(a1);
        kept_cxy.push((cx, cy));
        alive.push(true);
        let gx0 = (b[0] / cell_sz).floor() as i32;
        let gx1 = (b[2] / cell_sz).floor() as i32;
        let gy0 = (b[1] / cell_sz).floor() as i32;
        let gy1 = (b[3] / cell_sz).floor() as i32;
        for gx in gx0..=gx1 {
            for gy in gy0..=gy1 {
                grid.insert((gx as f32 + 0.5) * cell_sz, (gy as f32 + 0.5) * cell_sz, slot);
            }
        }
        if kept_ids.len() >= max_keep {
            break;
        }
    }

    let mut out_i = Vec::with_capacity(kept_ids.len());
    let mut out_s = Vec::with_capacity(kept_sc.len());
    for k in 0..kept_ids.len() {
        if alive[k] {
            out_i.push(kept_ids[k]);
            out_s.push(kept_sc[k]);
        }
    }
    (out_i, out_s)
}

fn keep_top_n(ids: &mut Vec<u32>, sc: &mut Vec<f32>, top_n: usize) {
    if ids.len() <= top_n {
        return;
    }
    let mut ord: Vec<usize> = (0..ids.len()).collect();
    ord.select_nth_unstable_by(top_n - 1, |&a, &b| sc[b].total_cmp(&sc[a]));
    let ni: Vec<u32> = ord[..top_n].iter().map(|&k| ids[k]).collect();
    let ns: Vec<f32> = ord[..top_n].iter().map(|&k| sc[k]).collect();
    *ids = ni;
    *sc = ns;
}
