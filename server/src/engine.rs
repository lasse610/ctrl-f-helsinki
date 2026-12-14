//! Core spatial-semantic search, ranking, and spatial-join engine.
//!
//! Architecture (single source of truth):
//!   - Every `/search` compiles and spatially deduplicates ONE canonical `QuerySession(sid)`.
//!   - `/view_matches`, `/sample_refine`, and `/count_init` all read from that exact session,
//!     so zoomed-out pinpoints, zoomed-in silhouettes, Refine cards, and Count strata never drift.
//!   - Vector retrieval, adaptive `fg/ctx` fusion, Whitened-QE, monotonic `+Yes/-No` refinement,
//!     and `SpatialGrid` joins live here behind a small interface; Neyman-stratified counting
//!     lives in `count.rs` and HTTP wire encoding lives in `wire.rs`.

use crate::cfobj::{CfObj, FULL_DIMS, PCA_DIMS, Stage1Calib, Stage1Filter, Stage1Strata, WHITEN_RIDGE};
use crate::cftxt::Siglip2Text;
use crate::count::{CountDrawResponse, CountInitResponse, CountStore, XorShift64};
use crate::geo::{SpatialGrid, Tm35Affine, point_in_poly_f64, tm35_to_wgs84, wgs84_to_tm35};
use crate::pool::ThreadPool;
use std::collections::{HashMap, HashSet, VecDeque};
use std::fs;
use std::io::Write;
use std::path::Path;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

// Single canonical aerial prompt cuts cold CPU text encoding in half (~0.7s on 2 vCPUs)
// while Whitened-QE immediately pulls the top visual matches into the query prototype.
const AERIAL_TEMPLATES: [&str; 1] = [
    "overhead aerial photograph of {q}",
];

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

/// Whitened `V_fg` linear classifier trained from `+Yes / -No` + unlabeled background negatives.
#[derive(Clone)]
struct LinearClf {
    w: [f32; PCA_DIMS],
    b: f32,
    subtractive_only: bool, // true for `-No`-only (clamps delta <= 0 instead of multiplicative AND)
    pos_set: HashSet<u32>,
    neg_set: HashSet<u32>,
}

/// Reusable Whitened-QE prototype & two-point logit calibration persisted on `QueryScorer::Text`
/// so zoomed-in `/view_matches` scores stay bit-for-bit consistent across the 2,500-object zoom boundary.
#[derive(Clone)]
struct QeParams {
    wf_p: [f32; PCA_DIMS],
    wc_p: [f32; PCA_DIMS],
    qe_ctx_w: f32,
    l_lo: f32,
    z_lo: f32,
    slope: f32,
    aux_weight: f32,
}

const CANON_COLORS: [&str; 7] = ["red", "white", "black", "blue", "gray", "yellow", "green"];

/// Zero-shot Bayes' rule color-attribute scorer:
/// `P(color, noun | v) = P(color | noun, v_fg) * P(noun | v_fg, v_ctx)^0.40`.
/// Uses pure-`V_fg` softmax over competing colors (zero neighbor context bleed, cancels out the
/// shared noun component) gated by a safe `fg/ctx` objectness prior (rescues dark/shadowed
/// objects while crushing off-class colored objects like red roofs or shipping containers).
#[derive(Clone)]
struct ColorAttrParams {
    q_noun_fg: [f32; PCA_DIMS],
    b_noun_fg: f32,
    q_noun_ctx: [f32; PCA_DIMS],
    b_noun_ctx: f32,
    color_queries: Vec<([f32; PCA_DIMS], f32)>,
    target_idx: usize,
    tau: f32,
    gamma: f32,
}

/// Reusable exact Stage-2 scorer stored in `QuerySession` so zoomed-in `/view_matches`
/// scores every object in the viewport directly via Hilbert cells (zero global top-5,000 dropouts).
#[derive(Clone)]
enum QueryScorer {
    Text {
        qf_p: [f32; PCA_DIMS],
        bf: f32,
        qc_p: [f32; PCA_DIMS],
        bc: f32,
        w_ctx: f32,
        is_prob: bool,
        qe: Option<Box<QeParams>>,
        clf: Option<LinearClf>,
    },
    ColorAttr {
        params: Box<ColorAttrParams>,
        clf: Option<LinearClf>,
    },
    Visual {
        wf: [f32; PCA_DIMS],
        wc: [f32; PCA_DIMS],
        clf: Option<LinearClf>,
    },
    SessionOnly,
}

impl QueryScorer {
    fn with_clf(self, new_clf: LinearClf, clear_qe: bool) -> Self {
        match self {
            QueryScorer::Text { qf_p, bf, qc_p, bc, w_ctx, is_prob, qe, .. } => QueryScorer::Text {
                qf_p, bf, qc_p, bc, w_ctx, is_prob,
                qe: if clear_qe { None } else { qe },
                clf: Some(new_clf),
            },
            QueryScorer::ColorAttr { params, .. } => QueryScorer::ColorAttr {
                params,
                clf: Some(new_clf),
            },
            QueryScorer::Visual { wf, wc, .. } => QueryScorer::Visual {
                wf, wc,
                clf: Some(new_clf),
            },
            QueryScorer::SessionOnly => QueryScorer::SessionOnly,
        }
    }

    fn score_ids(&self, db: &CfObj, pool: &ThreadPool, ids: &[u32]) -> Vec<f32> {
        if ids.is_empty() {
            return Vec::new();
        }
        match self {
            QueryScorer::Text { qf_p, bf, qc_p, bc, w_ctx, is_prob, qe, clf } => {
                let (cf, cc) = db.stage2_rerank_dual(pool, ids, qf_p, *bf, qc_p, *bc);
                let mut base_sc = if *is_prob {
                    let ls = db.hdr.logit_scale;
                    let lb = db.hdr.logit_bias;
                    let pf: Vec<f32> = cf.iter().map(|&c| sigmoid(ls * c + lb)).collect();
                    let pc: Vec<f32> = cc.iter().map(|&c| sigmoid(ls * c + lb)).collect();
                    fuse_fg_ctx(&pf, &pc, *w_ctx)
                } else {
                    let sd_f = pca_proj_std(qf_p, db.eig_fg());
                    let sd_c = pca_proj_std(qc_p, db.eig_ctx());
                    cf.iter().zip(&cc).map(|(&a, &b)| 0.65 * (a / sd_f) + 0.35 * (b / sd_c)).collect()
                };
                if *is_prob {
                    if let Some(q) = qe {
                        let z_vis = city_z_mmap(db, pool, ids, &q.wf_p, &q.wc_p, q.qe_ctx_w);
                        base_sc = apply_qe_blend(&base_sc, &z_vis, q);
                    }
                }
                match clf {
                    None => base_sc,
                    Some(c) => {
                        let delta = db.whitened_fg_linear(pool, ids, &c.w, c.b);
                        apply_text_clf(ids, &base_sc, &delta, *is_prob, c)
                    }
                }
            }
            QueryScorer::ColorAttr { params, clf } => {
                let base_sc = score_color_attr_ids(db, pool, ids, params);
                match clf {
                    None => base_sc,
                    Some(c) => {
                        let delta = db.whitened_fg_linear(pool, ids, &c.w, c.b);
                        apply_text_clf(ids, &base_sc, &delta, true, c)
                    }
                }
            }
            QueryScorer::Visual { wf, wc, clf } => {
                let (sf, sc) = db.stage2_rerank_dual(pool, ids, wf, 0.0, wc, 0.0);
                let sd_f = pca_proj_std(wf, db.eig_fg());
                match clf {
                    None => {
                        let sd_c = pca_proj_std(wc, db.eig_ctx());
                        sf.iter().zip(&sc).map(|(&a, &b)| 0.65 * (a / sd_f) + 0.35 * (b / sd_c)).collect()
                    }
                    Some(c) => {
                        let z_fg: Vec<f32> = sf.iter().map(|&a| a / sd_f).collect();
                        let delta = db.whitened_fg_linear(pool, ids, &c.w, c.b);
                        apply_visual_clf(ids, &z_fg, &delta, c)
                    }
                }
            }
            QueryScorer::SessionOnly => Vec::new(),
        }
    }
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

#[derive(Clone, Copy, PartialEq, Debug)]
enum SpatialRel {
    Near(f32),
    Far(f32),
    Inside,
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
                let poly_tm35: Vec<[f64; 2]> = poly_wgs.iter().map(|&[lon, lat]| {
                    let (x, y) = wgs84_to_tm35(lon, lat);
                    [x, y]
                }).collect();
                let mut b_min_x = f64::INFINITY; let mut b_max_x = f64::NEG_INFINITY;
                let mut b_min_y = f64::INFINITY; let mut b_max_y = f64::NEG_INFINITY;
                for &[x, y] in &poly_tm35 {
                    b_min_x = b_min_x.min(x); b_max_x = b_max_x.max(x);
                    b_min_y = b_min_y.min(y); b_max_y = b_max_y.max(y);
                }
                let meta = db.meta();
                let mut mask = vec![false; db.n()];
                let mask_ptr = mask.as_mut_ptr() as usize;
                pool.parallel_chunks(db.n(), |a, b| {
                    let dst = unsafe { std::slice::from_raw_parts_mut((mask_ptr as *mut bool).add(a), b - a) };
                    for (slot, m) in dst.iter_mut().zip(&meta[a..b]) {
                        let (cx, cy) = m.center();
                        let (x, y) = (cx as f64, cy as f64);
                        *slot = x >= b_min_x && x <= b_max_x && y >= b_min_y && y <= b_max_y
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
        EngineConfigInfo {
            bounds_wgs: self.db.hdr.bounds_wgs,
            n_objects: self.db.n(),
            n_coarse: self.db.hdr.n_coarse,
            year: self.year,
        }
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
            if pos + slen + FULL_DIMS * 4 > bytes.len() { break; }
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
            for &x in v { let _ = f.write_all(&x.to_le_bytes()); }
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

    /// Execute any search (text, QE, +Yes/-No, visual, contrastive, spatial join, or rare),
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

    /// Viewport matches for `sid`: when zoomed into `<= 2,500` objects, scores EVERY object in the
    /// viewport directly via contiguous Hilbert cells (zero global top-5,000 dropouts, ~2-5 ms);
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

        if let Some(raw_vp) = self.db.viewport_objects_exact(xmin, ymin, xmax, ymax, 8_000) {
            let meta = self.db.meta();
            let vp_ids: Vec<u32> = raw_vp
                .into_iter()
                .filter(|&id| {
                    let idx = id as usize;
                    if !self.is_in_border(idx) { return false; }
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

        // Zoomed out (>2,500 objects in viewport): instant slice from global top-K session.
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
            for (bi, (lo, hi, want)) in [(0.80f32, 1.01f32, 4usize), (0.45, 0.80, 4), (0.18, 0.45, 4)].into_iter().enumerate() {
                let mut pool: Vec<usize> = sess.scores.iter().enumerate()
                    .filter(|&(_, &s)| s >= lo && s < hi).map(|(k, _)| k).collect();
                rng.shuffle(&mut pool);
                let mut got = 0;
                for k in pool {
                    let oi = sess.ids[k] as usize;
                    if seen.insert(oi) {
                        chosen.push((oi, sess.scores[k]));
                        got += 1;
                        if got >= want { break; }
                    }
                }
                // On dense truncated queries where Stage-2 top-K doesn't reach middle/tail bands,
                // top up active-learning cards from the uncapped Stage-1 reservoir strata.
                if got < want {
                    if let Some(s1) = &sess.s1_strata {
                        let mut rpool = s1.samples[bi].clone();
                        rng.shuffle(&mut rpool);
                        for (id, sv) in rpool {
                            let oi = id as usize;
                            if seen.insert(oi) {
                                chosen.push((oi, sv));
                                got += 1;
                                if got >= want { break; }
                            }
                        }
                    }
                }
            }
        }
        if chosen.len() < 12 {
            for (a_i, b_i, want) in [(0usize, 40usize, 4usize), (40, 300, 4), (300, 1500, 4)] {
                let hi = b_i.min(sess.ids.len());
                if a_i >= hi { continue; }
                let mut pool: Vec<usize> = (a_i..hi).collect();
                rng.shuffle(&mut pool);
                let mut got = 0;
                for k in pool {
                    let oi = sess.ids[k] as usize;
                    if seen.insert(oi) {
                        chosen.push((oi, sess.scores[k]));
                        got += 1;
                        if got >= want || chosen.len() >= 12 { break; }
                    }
                }
                if chosen.len() >= 12 { break; }
            }
        }
        chosen.sort_by(|a, b| b.1.total_cmp(&a.1));
        chosen.truncate(12);
        chosen.into_iter().map(|(oi, sv)| RefineTile {
            id: oi,
            area: (meta[oi].area_m2 * 10.0).round() * 0.1,
            score: sv,
            prob: if sess.is_prob { Some(sv) } else { None },
        }).collect()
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
        let ids = self.db.viewport_objects(ax.min(bx) as f32, ay.min(by) as f32, ax.max(bx) as f32, ay.max(by) as f32, limit);
        ids.into_iter()
            .filter(|&id| self.is_in_border(id as usize))
            .map(|id| pack_item(&self.db, id as usize, 1.0, None))
            .collect()
    }

    pub fn pick_object(&self, lon: f64, lat: f64) -> MatchItem {
        let (x, y) = wgs84_to_tm35(lon, lat);
        let id = self.db.object_at_tm35(x as f32, y as f32);
        pack_item(&self.db, id, 1.0, None)
    }

    // --- Internal scoring & ranking helpers ---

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
        // 4-bit PCA-256 hits 100% Top-50 at 2,000; allow up to 5,000 on citywide (>500k) indexes so dense
        // queries like "bright red car" or "solar panels" aren't truncated at 2,000.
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

    fn city_z(&self, db: &CfObj, cand: &[u32], w_fg: &[f32; PCA_DIMS], w_ctx: &[f32; PCA_DIMS], ctx_w: f32) -> Vec<f32> {
        city_z_mmap(db, &self.pool, cand, w_fg, w_ctx, ctx_w)
    }

    /// Adaptive `fg/ctx` fusion + optional spatial-diverse Whitened-QE over already-reranked Stage-2 candidates.
    fn finalize_text_stage2(
        &self,
        db: &CfObj,
        cand: &[u32],
        cf: &[f32],
        cc: &[f32],
        use_qe: bool,
    ) -> (Vec<f32>, f32, String, Option<Box<QeParams>>) {
        let ls = db.hdr.logit_scale;
        let lb = db.hdr.logit_bias;
        let pf: Vec<f32> = cf.iter().map(|&c| sigmoid(ls * c + lb)).collect();
        let pc: Vec<f32> = cc.iter().map(|&c| sigmoid(ls * c + lb)).collect();
        let w_ctx = compute_ctx_dominance(&pf, &pc);
        let sc0 = fuse_fg_ctx(&pf, &pc, w_ctx);
        let mode = if w_ctx >= 0.20 { format!("text (ctx-w={w_ctx:.2})") } else { "text".into() };
        if !use_qe || cand.is_empty() {
            return (sc0, w_ctx, mode, None);
        }

        // Spatial-diverse Whitened-QE seed selection (up to 20 seeds >= 0.45, >= 15 m apart)
        let mut ord: Vec<usize> = (0..cand.len()).collect();
        ord.sort_by(|&a, &b| sc0[b].total_cmp(&sc0[a]));
        let meta = db.meta();
        let mut seeds: Vec<(usize, f32)> = Vec::new();
        for &pos in ord.iter().take(400) {
            let sv = sc0[pos];
            if sv < 0.45 { break; }
            let oi = cand[pos] as usize;
            let (x, y) = meta[oi].center();
            if seeds.iter().all(|&(si, _)| {
                let (sx, sy) = meta[si].center();
                (x - sx) * (x - sx) + (y - sy) * (y - sy) > 225.0
            }) {
                seeds.push((oi, sv * sv));
                if seeds.len() >= 20 { break; }
            }
        }
        if seeds.len() < 5 {
            return (sc0, w_ctx, mode, None);
        }

        let w_sum: f32 = seeds.iter().map(|&(_, w)| w).sum::<f32>() + 1e-12;
        let mut wf_p = [0.0f32; PCA_DIMS];
        let mut wc_p = [0.0f32; PCA_DIMS];
        for &(si, w) in &seeds {
            let wn = w / w_sum;
            let vf = db.pca_vec_fg(si);
            let vc = db.pca_vec_ctx(si);
            for d in 0..PCA_DIMS {
                wf_p[d] += wn * vf[d];
                wc_p[d] += wn * vc[d];
            }
        }
        let eig_f = db.eig_fg();
        let eig_c = db.eig_ctx();
        for d in 0..PCA_DIMS {
            wf_p[d] /= eig_f[d] + 0.015;
            wc_p[d] /= eig_c[d] + 0.015;
        }
        l2_normalize_512(&mut wf_p);
        l2_normalize_512(&mut wc_p);

        // Rerank the existing Stage-1 candidate pool directly (98.3% Top-50 parity, zero 2nd Stage-1/SSD wave!).
        let qe_ctx_w = (0.15 + 0.75 * w_ctx).clamp(0.15, 0.90);
        let z_vis = self.city_z(db, cand, &wf_p, &wc_p, qe_ctx_w);
        let (probs, l_lo, z_lo, slope) = calibrate_blend_to_probs(&sc0, &z_vis, 0.28);
        let qe_params = Box::new(QeParams {
            wf_p,
            wc_p,
            qe_ctx_w,
            l_lo,
            z_lo,
            slope,
            aux_weight: 0.28,
        });
        (probs, w_ctx, format!("{mode}+QE"), Some(qe_params))
    }

    /// Collect up to ~72 unlabeled background vectors (scale-matched local spatial neighbors around
    /// `pos_ids` + city-wide strided objects) excluding anything too similar to `pos_vecs` (`dot >= 0.72`).
    ///
    /// Dense-class guard: when explicit `-No` examples exist, measures what fraction of local spatial
    /// neighbors sit closer to the `+Yes` centroid than the `-No` centroid (`frac_pos_like`). On dense
    /// local classes (e.g. white cars = 77% of a lot, `frac_pos_like > 0.50`), drops positive-leaning
    /// local neighbors and scales down `w_bg` so unlabelled true positives cannot poison recall, while
    /// keeping rare classes (`frac_pos_like <= 0.50`) strictly protected by full local hard negatives.
    fn collect_background_vecs(
        &self,
        db: &CfObj,
        pos_u32: &[u32],
        pos_set: &HashSet<u32>,
        neg_set: &HashSet<u32>,
        pos_vecs: &[[f32; PCA_DIMS]],
        neg_vecs: &[[f32; PCA_DIMS]],
    ) -> (Vec<[f32; PCA_DIMS]>, f32) {
        let meta = db.meta();
        let mut areas: Vec<f32> = pos_u32.iter().map(|&id| meta[id as usize].area_m2).collect();
        areas.sort_by(|a, b| a.total_cmp(b));
        let med_a = areas.get(areas.len() / 2).copied().unwrap_or(10.0).max(1.0);
        let lo_a = 0.50 * med_a;
        let hi_a = 2.0 * med_a;

        let mut local_ids: Vec<u32> = Vec::with_capacity(48);
        let mut global_ids: Vec<u32> = Vec::with_capacity(24);
        let mut seen: HashSet<u32> = HashSet::with_capacity(128);
        // 1. Scale-matched local spatial neighbors (+/- 45 m around up to 6 spread-out positives)
        let n_anc = pos_u32.len().min(6);
        let step_anc = (pos_u32.len() / n_anc.max(1)).max(1);
        let mut local_pool = Vec::new();
        for i in (0..pos_u32.len()).step_by(step_anc).take(n_anc) {
            let (cx, cy) = meta[pos_u32[i] as usize].center();
            for oid in db.viewport_objects(cx - 45.0, cy - 45.0, cx + 45.0, cy + 45.0, 250) {
                if pos_set.contains(&oid) || neg_set.contains(&oid) || !self.is_in_border(oid as usize) {
                    continue;
                }
                let a = meta[oid as usize].area_m2;
                if a >= lo_a && a <= hi_a && seen.insert(oid) {
                    local_pool.push(oid);
                }
            }
        }
        let n_local = local_pool.len();
        if !local_pool.is_empty() {
            let take = n_local.min(48);
            let stride = (n_local / take).max(1);
            for oid in local_pool.into_iter().step_by(stride).take(48) {
                local_ids.push(oid);
            }
        }
        // 2. City-wide strided background across all scales (rejects red roofs, brick, trees, water)
        let take_global = if n_local >= 24 { 8 } else { 24 };
        let n = db.n();
        if n > 0 {
            let g_step = (n / (take_global + 8)).max(1);
            let mut got = 0usize;
            let mut idx = g_step / 2;
            while idx < n && got < take_global {
                let oid = idx as u32;
                if !pos_set.contains(&oid) && !neg_set.contains(&oid) && self.is_in_border(idx) && seen.insert(oid) {
                    global_ids.push(oid);
                    got += 1;
                }
                idx += g_step;
            }
        }
        if local_ids.is_empty() && global_ids.is_empty() {
            return (Vec::new(), 1.0);
        }
        let mut all_ids = Vec::with_capacity(local_ids.len() + global_ids.len());
        all_ids.extend_from_slice(&local_ids);
        all_ids.extend_from_slice(&global_ids);
        // Fault all background PcaRecords in parallel before reading via mmap.
        let zero = [0.0f32; PCA_DIMS];
        let _ = db.stage2_rerank_dual(&self.pool, &all_ids, &zero, 0.0, &zero, 0.0);

        let mut out = Vec::with_capacity(all_ids.len());
        let mut bg_weight_scale = 1.0f32;
        if !local_ids.is_empty() {
            let local_vecs: Vec<[f32; PCA_DIMS]> = local_ids
                .iter()
                .map(|&oid| db.whitened_fg_unit(oid as usize))
                .collect();
            let centroid_pair = if !pos_vecs.is_empty() && !neg_vecs.is_empty() {
                let mut mp = [0.0f32; PCA_DIMS];
                let mut mn = [0.0f32; PCA_DIMS];
                for v in pos_vecs { for d in 0..PCA_DIMS { mp[d] += v[d]; } }
                for v in neg_vecs { for d in 0..PCA_DIMS { mn[d] += v[d]; } }
                l2_normalize_512(&mut mp);
                l2_normalize_512(&mut mn);
                Some((mp, mn))
            } else {
                None
            };
            let dense_local = if let Some((ref mp, ref mn)) = centroid_pair {
                let n_pos_like = local_vecs
                    .iter()
                    .filter(|v| dot_512(v, mp) >= dot_512(v, mn))
                    .count();
                let frac = n_pos_like as f32 / local_vecs.len() as f32;
                if frac > 0.50 {
                    bg_weight_scale = (1.0 - 1.5 * (frac - 0.45)).clamp(0.20, 1.0);
                    true
                } else {
                    false
                }
            } else {
                false
            };
            for v in local_vecs {
                if pos_vecs.iter().any(|pv| dot_512(&v, pv) >= 0.72) {
                    continue;
                }
                if dense_local {
                    if let Some((ref mp, ref mn)) = centroid_pair {
                        if dot_512(&v, mp) >= dot_512(&v, mn) {
                            continue;
                        }
                    }
                }
                out.push(v);
            }
        }
        for oid in global_ids {
            let v = db.whitened_fg_unit(oid as usize);
            if !pos_vecs.iter().any(|pv| dot_512(&v, pv) >= 0.72) {
                out.push(v);
            }
        }
        (out, bg_weight_scale)
    }

    fn score_color_text(
        &self,
        db: &CfObj,
        color: &'static str,
        noun: &str,
        filter: &Stage1Filter<'_>,
    ) -> SingleTextResult {
        let v_noun = self.embed_text(noun);
        let v_obj = self.embed_text("object");
        let (q_noun_fg, b_noun_fg) = CfObj::project_query(&v_noun, db.mu_fg(), db.proj_fg());
        let (q_noun_ctx, b_noun_ctx) = CfObj::project_query(&v_noun, db.mu_ctx(), db.proj_ctx());

        let mut palette: Vec<&'static str> = CANON_COLORS.to_vec();
        let target_idx = match palette.iter().position(|&c| c == color) {
            Some(i) => i,
            None => {
                palette.push(color);
                palette.len() - 1
            }
        };
        let mut color_queries: Vec<([f32; PCA_DIMS], f32)> = Vec::with_capacity(palette.len());
        for &c in &palette {
            let vc_obj = self.embed_text(&format!("{c} object"));
            let mut vc = [0.0f32; FULL_DIMS];
            for d in 0..FULL_DIMS {
                vc[d] = v_noun[d] + (vc_obj[d] - v_obj[d]);
            }
            l2_normalize(&mut vc);
            color_queries.push(CfObj::project_query(&vc, db.mu_fg(), db.proj_fg()));
        }

        // Contrastive Stage-1 query pulls every city-wide candidate of the target color + noun
        // without drowning in the majority color (e.g. white cars when searching "red car").
        let n_comp = (color_queries.len() - 1).max(1) as f32;
        let mut q_s1_fg = [0.0f32; PCA_DIMS];
        let q_target = &color_queries[target_idx].0;
        for d in 0..PCA_DIMS {
            let mut comp_sum = 0.0f32;
            for (ci, (qc, _)) in color_queries.iter().enumerate() {
                if ci != target_idx {
                    comp_sum += qc[d];
                }
            }
            q_s1_fg[d] = q_target[d] - 0.55 * (comp_sum / n_comp) + 0.35 * q_noun_fg[d];
        }
        let want_col = if db.n() > 500_000 { 10_000 } else { 3_000 };
        let r_col = db.stage1_sq4_scan(&self.pool, false, &q_s1_fg, want_col, filter, None);
        let r_raw = db.stage1_sq4_scan(&self.pool, false, q_target, want_col * 2 / 5, filter, None);
        let r_ctx = db.stage1_sq4_scan(&self.pool, true, &q_noun_ctx, want_col / 6, filter, None);
        let mut cand = r_col.ids;
        cand.extend_from_slice(&r_raw.ids);
        cand.extend_from_slice(&r_ctx.ids);
        cand.sort_unstable();
        cand.dedup();

        let params = Box::new(ColorAttrParams {
            q_noun_fg,
            b_noun_fg,
            q_noun_ctx,
            b_noun_ctx,
            color_queries,
            target_idx,
            tau: 1.0,
            gamma: 0.40,
        });
        let scores = score_color_attr_ids(db, &self.pool, &cand, &params);
        let scorer = QueryScorer::ColorAttr { params, clf: None };
        SingleTextResult {
            ids: cand,
            scores,
            is_prob: true,
            mode: format!("color ({color} {noun})"),
            s1_strata: None,
            scorer,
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
            let z = self.city_z(db, &cand, &qf_p, &qc_p, 0.35);
            let s1 = fg_s1.filter(|s| s.total() > want);
            let scorer = QueryScorer::Text { qf_p, bf, qc_p, bc, w_ctx: 0.35, is_prob: false, qe: None, clf: None };
            return SingleTextResult { ids: cand, scores: z, is_prob: false, mode: "algebra".into(), s1_strata: s1, scorer };
        }
        let (probs, w_ctx, mode, qe) = self.finalize_text_stage2(db, &cand, &cf, &cc, use_qe);
        // Only activate uncapped Stage-1 streaming strata when the query actually overflowed the Stage-1 top-K cap;
        // rare/medium queries keep exact Stage-2 spatially-deduplicated strata.
        let s1 = (if w_ctx >= 0.50 { ctx_s1 } else { fg_s1 }).filter(|s| s.total() > want);
        let scorer = QueryScorer::Text { qf_p, bf, qc_p, bc, w_ctx, is_prob: true, qe, clf: None };
        SingleTextResult { ids: cand, scores: probs, is_prob: true, mode, s1_strata: s1, scorer }
    }

    fn score_sparse(&self, db: &CfObj, req: &SearchRequest) -> SparseRaw {
        let meta = db.meta();
        if req.rare {
            let mut ids = Vec::new();
            let mut sc = Vec::new();
            for (i, m) in meta.iter().enumerate() {
                let r = m.rarity();
                if r.is_finite() && m.area_m2 >= req.min_area && m.area_m2 <= req.max_area {
                    ids.push(i as u32);
                    sc.push(r);
                }
            }
            keep_top_n(&mut ids, &mut sc, 4000);
            return SparseRaw::simple(ids, sc, false, "rare (Mahalanobis)".into());
        }

        let text_clean = req.text.trim();
        let has_txt = !text_clean.is_empty();
        let has_pos = !req.pos_ids.is_empty();
        let has_neg = !req.neg_ids.is_empty();
        let base_filter = self.make_filter(req, &[]);

        let mut raw = if has_txt && !has_pos && !has_neg {
            if let Some((lhs, rel, rhs)) = parse_spatial_query(text_clean) {
                let a_res = self.score_single_text(db, &lhs, req.use_qe, &base_filter);
                let rhs_filter = Stage1Filter { in_border: &self.in_border, ..Stage1Filter::NONE };
                let b_res = self.score_single_text(db, &rhs, false, &rhs_filter);
                let (cand_a, sc_a, is_prob_a) = (a_res.ids, a_res.scores, a_res.is_prob);
                let (cand_b, sc_b, is_prob_b) = (b_res.ids, b_res.scores, b_res.is_prob);
                let th_b = if is_prob_b { 0.40 } else { 4.2 };
                let mut b_pairs: Vec<(u32, f32)> = cand_b.iter().copied().zip(sc_b.iter().copied())
                    .filter(|&(_, s)| s >= th_b).collect();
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
                                if ma.area_m2 < 0.75 * mb.area_m2 && ax >= bb[0] && ax <= bb[2] && ay >= bb[1] && ay <= bb[3] {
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
                                if (ax - bx) * (ax - bx) + (ay - by) * (ay - by) <= d2 { hit = true; }
                            });
                            hit
                        }
                        SpatialRel::Far(d) => {
                            let d2 = d * d;
                            let mut too_close = false;
                            grid.for_each_in_box(ax - d, ay - d, ax + d, ay + d, |k| {
                                let (bx, by) = meta[b_pairs[k].0 as usize].center();
                                if (ax - bx) * (ax - bx) + (ay - by) * (ay - by) < d2 { too_close = true; }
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
            } else {
                let res = self.score_single_text(db, text_clean, req.use_qe, &base_filter);
                SparseRaw::with_strata(res.ids, res.scores, res.s1_strata, res.scorer, res.is_prob, res.mode)
            }
        } else if !has_txt {
            // Pure visual search:
            //   - +Yes only: whitened centroid z-score
            //   - +Yes / -No: semi-supervised whitened V_fg logistic classifier gated by fg centroid (`is_prob = true`),
            //     eliminating parking-lot/white-car false positives while preserving exact viewport recall.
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
                for d in 0..PCA_DIMS { wf[d] += vf[d]; wc[d] += vc[d]; }
            }
            let eig_f = db.eig_fg();
            let eig_c = db.eig_ctx();
            for d in 0..PCA_DIMS {
                wf[d] /= eig_f[d] + 0.015;
                wc[d] /= eig_c[d] + 0.015;
            }
            l2_normalize_512(&mut wf);
            l2_normalize_512(&mut wc);

            let v_filter = self.make_filter(req, &neg_u32);
            let sd_f = pca_proj_std(&wf, eig_f);
            let clf_opt = if !pos_u32.is_empty() && !neg_u32.is_empty() {
                let pos_vecs: Vec<[f32; PCA_DIMS]> = pos_u32.iter().map(|&id| db.whitened_fg_unit(id as usize)).collect();
                let neg_vecs: Vec<[f32; PCA_DIMS]> = neg_u32.iter().map(|&id| db.whitened_fg_unit(id as usize)).collect();
                let (bg_vecs, bg_scale) = self.collect_background_vecs(db, &pos_u32, &pos_set, &neg_set, &pos_vecs, &neg_vecs);
                let reg = adaptive_logreg_reg(pos_vecs.len());
                let (w_sep, b_sep) = fit_semi_logreg(&pos_vecs, &neg_vecs, &bg_vecs, reg, 2.0, 3.0 * bg_scale);
                Some(LinearClf { w: w_sep, b: b_sep, subtractive_only: false, pos_set: pos_set.clone(), neg_set: neg_set.clone() })
            } else {
                None
            };

            let (r_fg, r_ctx, is_prob) = if let Some(c) = &clf_opt {
                let fb_ids: Vec<usize> = req.pos_ids.iter().chain(&req.neg_ids).copied().collect();
                let r_typ = typical_whitened_fg_norm(db, &fb_ids);
                // Mirror `sigmoid(1.5 * (z_fg - 2.5)) * sigmoid(clf)` in Stage-1 so non-matching objects stay gated!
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
            let mode = if has_neg { "visual-refined" } else { "visual" };
            SparseRaw::with_strata(cand, sc, s1_strata, scorer, is_prob, mode.into())
        } else {
            // Hybrid text + semi-supervised whitened V_fg logistic classifier (+Yes / -No):
            //   1. Always preserves the exact base text scorer (`ColorAttr` OR `Text`) so clicking
            //      `1 -No` or `1 +Yes` NEVER throws away zero-shot color/QE performance.
            //   2. For few explicit positives (`1..4 +Yes`), auto-mines diverse high-confidence
            //      positives from the base query that sit strictly closer to `+Yes` than `-No`,
            //      preventing 1-shot 512d overfitting (`1+/1-` jumps 0/29 -> 26/29, F1 0.95).
            //   3. Stores the wrapped `QueryScorer` on the session so zoomed-in `/view_matches`
            //      scores 100% of viewport objects identically.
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
            let is_color = matches!(init.scorer, QueryScorer::ColorAttr { .. });
            let (tv, _) = self.embed_contrastive(text_clean);
            let (qf_p, bf) = CfObj::project_query(&tv, db.mu_fg(), db.proj_fg());
            let (qc_p, _bc) = CfObj::project_query(&tv, db.mu_ctx(), db.proj_ctx());
            let eig_f = db.eig_fg();
            let ls = db.hdr.logit_scale;
            let lb = db.hdr.logit_bias;
            let base_scale = if is_prob { ls } else { 1.0 / pca_proj_std(&qf_p, eig_f) };
            let base_bias = if is_prob { ls * bf + lb } else { 0.0 };

            let (cand, sc, s1_strata, scorer) = match (!pos_vecs.is_empty(), !neg_vecs.is_empty()) {
                (true, _) => {
                    // For 1..4 explicit `+Yes`, auto-mine diverse high-confidence positives from the
                    // base text query (closer to `+Yes` than `-No`) so 1 click refines instead of wiping out matches!
                    let mut train_pos = pos_vecs.clone();
                    if is_prob && pos_vecs.len() < 5 && !init.ids.is_empty() {
                        let mut mp = [0.0f32; PCA_DIMS];
                        for v in &pos_vecs { for d in 0..PCA_DIMS { mp[d] += v[d]; } }
                        l2_normalize_512(&mut mp);
                        let mn_opt = if !neg_vecs.is_empty() {
                            let mut mn = [0.0f32; PCA_DIMS];
                            for v in &neg_vecs { for d in 0..PCA_DIMS { mn[d] += v[d]; } }
                            l2_normalize_512(&mut mn);
                            Some(mn)
                        } else {
                            None
                        };
                        let neg_is_base_hit = if !neg_u32.is_empty() {
                            let ns = init.scorer.score_ids(db, &self.pool, &neg_u32);
                            let avg = ns.iter().sum::<f32>() / ns.len().max(1) as f32;
                            avg >= 0.45
                        } else {
                            false
                        };
                        let min_sp = if neg_is_base_hit { 0.58 } else { 0.35 };
                        let min_gap = if neg_is_base_hit { 0.14 } else { 0.06 };
                        let want_auto = 10usize.saturating_sub(2 * pos_vecs.len());
                        let mut ord: Vec<usize> = (0..init.ids.len()).collect();
                        ord.sort_by(|&a, &b| init.scores[b].total_cmp(&init.scores[a]));
                        let mut got = 0usize;
                        for idx in ord {
                            if got >= want_auto { break; }
                            if init.scores[idx] < 0.50 { break; }
                            let id = init.ids[idx];
                            if pos_set.contains(&id) || neg_set.contains(&id) { continue; }
                            let v = db.whitened_fg_unit(id as usize);
                            let sp = dot_512(&v, &mp);
                            if sp < min_sp { continue; }
                            if let Some(ref mn) = mn_opt {
                                if sp < dot_512(&v, mn) + min_gap || neg_vecs.iter().any(|nv| dot_512(&v, nv) > 0.80) {
                                    continue;
                                }
                            }
                            train_pos.push(v);
                            got += 1;
                        }
                    }

                    let (bg_vecs, bg_scale) = self.collect_background_vecs(db, &pos_u32, &pos_set, &neg_set, &train_pos, &neg_vecs);
                    let reg = adaptive_logreg_reg(train_pos.len());
                    let (w_neg, w_bg) = if neg_vecs.is_empty() { (0.0, 3.0) } else { (1.5, 2.0 * bg_scale) };
                    let (w, b) = fit_semi_logreg(&train_pos, &neg_vecs, &bg_vecs, reg, w_neg, w_bg);
                    let fb_ids: Vec<usize> = req.pos_ids.iter().chain(&req.neg_ids).copied().collect();
                    let r_typ = typical_whitened_fg_norm(db, &fb_ids);
                    let s1_base_w = if is_prob { 0.40 } else { 0.65 };
                    let s1_clf_w = if is_prob { 1.0 } else { 0.5 };
                    let (q_comb, b_comb) = combine_linear_with_whitened(
                        &qf_p,
                        s1_base_w * base_scale,
                        s1_base_w * base_bias,
                        &w,
                        s1_clf_w,
                        s1_clf_w * b,
                        r_typ,
                        eig_f,
                    );
                    let calib = if is_prob { Stage1Calib::prob(1.0, b_comb) } else { Stage1Calib::zscore(1.0, b_comb) };
                    let r_fg = db.stage1_sq4_scan(&self.pool, false, &q_comb, want, &ref_filter, Some(&calib));
                    let r_ctx = db.stage1_sq4_scan(&self.pool, true, &qc_p, want / 4, &ref_filter, None);

                    // Union base candidates (`init.ids`) with refined Stage-1 scan + explicit `+Yes`,
                    // and score every candidate through the exact preserved base scorer (`ColorAttr` or `Text`)!
                    let mut cand = init.ids;
                    cand.extend_from_slice(&r_fg.ids);
                    cand.extend_from_slice(&r_ctx.ids);
                    cand.extend_from_slice(&pos_u32);
                    cand.sort_unstable();
                    cand.dedup();
                    let clear_qe = !is_color;
                    let clf = LinearClf { w, b, subtractive_only: false, pos_set: pos_set.clone(), neg_set: neg_set.clone() };
                    let scorer = init.scorer.with_clf(clf, clear_qe);
                    let sc = scorer.score_ids(db, &self.pool, &cand);
                    let s1_out = if is_color { None } else { r_fg.strata.filter(|s| s.total() > want) };
                    (cand, sc, s1_out, scorer)
                }
                (false, true) => {
                    // -No only: derive auto-positives from initial text/color matches, fit subtractive hyperplane,
                    // pull replacements, and wrap `init.scorer` directly (NEVER downgrading ColorAttr/QE!).
                    let (mut cand, mut base_sc, init_s1) = (init.ids, init.scores, init.s1_strata);
                    let mut ord: Vec<usize> = (0..cand.len()).collect();
                    ord.sort_by(|&a, &b| base_sc[b].total_cmp(&base_sc[a]));
                    let mut auto_pos = Vec::new();
                    let mut auto_pos_ids = Vec::new();
                    for idx in ord {
                        if auto_pos.len() >= 16 { break; }
                        let id = cand[idx];
                        if neg_set.contains(&id) { continue; }
                        let v = db.whitened_fg_unit(id as usize);
                        let near_neg = neg_vecs.iter().any(|nv| dot_512(&v, nv) > 0.85);
                        if !near_neg {
                            auto_pos.push(v);
                            auto_pos_ids.push(id as usize);
                        }
                    }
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
                        let clf = LinearClf { w, b, subtractive_only: true, pos_set: pos_set.clone(), neg_set: neg_set.clone() };
                        let delta = db.whitened_fg_linear(&self.pool, &cand, &clf.w, clf.b);
                        let sc = apply_text_clf(&cand, &base_sc, &delta, is_prob, &clf);
                        let scorer = init.scorer.with_clf(clf, false);
                        let s1_out = if is_color { None } else { r_fg.strata.filter(|s| s.total() > want) };
                        (cand, sc, s1_out, scorer)
                    }
                }
                (false, false) => (Vec::new(), Vec::new(), None, QueryScorer::SessionOnly),
            };
            SparseRaw::with_strata(cand, sc, s1_strata, scorer, is_prob, format!("refined ({}+/{}−)", req.pos_ids.len(), req.neg_ids.len()))
        };

        if req.min_area > 0.0 || req.max_area < 1e8 {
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
                sid, label, ids: Vec::new(), scores: Vec::new(),
                s1_strata: raw.s1_strata,
                scorer: raw.scorer,
                min_area, max_area,
                is_prob: raw.is_prob, mode: raw.mode,
                suggested_th: if raw.is_prob { 0.50 } else { 4.5 },
                anchors: raw.anchors, join: raw.join,
            };
        }
        let mut ord: Vec<usize> = (0..raw.ids.len())
            .filter(|&k| self.is_in_border(raw.ids[k] as usize))
            .collect();
        ord.sort_by(|&a, &b| raw.scores[b].total_cmp(&raw.scores[a]));
        let ord_ids: Vec<u32> = ord.iter().map(|&k| raw.ids[k]).collect();
        let ord_sc: Vec<f32> = ord.iter().map(|&k| raw.scores[k]).collect();
        let anchors: Vec<MatchItem> = raw.anchors.into_iter()
            .filter(|a| self.is_in_border(a.id))
            .collect();
        let (ids, scores) = dedup_spatial(&self.db, &ord_ids, &ord_sc, 25_000, raw.is_prob, if rare { 40.0 } else { 0.0 });
        let suggested_th = if raw.is_prob {
            if matches!(raw.scorer, QueryScorer::ColorAttr { .. }) { 0.40 } else { 0.50 }
        } else if rare {
            scores.get(50.min(scores.len().saturating_sub(1))).copied().unwrap_or(25.0)
        } else {
            let top = scores.first().copied().unwrap_or(4.6);
            ((top * 0.68).clamp(3.8, 4.8) * 100.0).round() * 0.01
        };
        QuerySession {
            sid, label, ids, scores, s1_strata: raw.s1_strata, scorer: raw.scorer,
            min_area, max_area, is_prob: raw.is_prob, mode: raw.mode,
            suggested_th, anchors, join: raw.join,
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
            if sc < h_cut { break; }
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

/// Apply whitened `V_fg` classifier to text base scores:
///   - Explicit `+Yes` (with or without `-No`, `is_prob`): multiplicative AND `P_base^0.35 * sigmoid(delta)`
///     so a huge generic `"car"` prior (`0.97`) can NEVER override a classifier rejection, while non-class
///     objects (`P_base ~ 0.005`) stay rejected and shadowed true positives (`P_base ~ 0.30`) are rescued.
///   - `-No` only (`subtractive_only`): strictly subtractive `sigmoid(logit(P_base) + delta.min(0.0))`.
fn apply_text_clf(ids: &[u32], base_sc: &[f32], delta: &[f32], is_prob: bool, clf: &LinearClf) -> Vec<f32> {
    let mut out = Vec::with_capacity(ids.len());
    for k in 0..ids.len() {
        let id = ids[k];
        if clf.neg_set.contains(&id) {
            out.push(if is_prob { 0.0 } else { -10.0 });
            continue;
        }
        if clf.pos_set.contains(&id) {
            out.push(if is_prob { 0.995 } else { base_sc[k].max(8.0) });
            continue;
        }
        let d = if clf.subtractive_only { delta[k].min(0.0) } else { delta[k] };
        if is_prob {
            if clf.subtractive_only {
                let p = base_sc[k].clamp(1e-5, 1.0 - 1e-5);
                out.push(sigmoid((p / (1.0 - p)).ln() + d));
            } else {
                let p_base = base_sc[k].clamp(1e-6, 1.0);
                out.push(p_base.powf(0.35) * sigmoid(d));
            }
        } else {
            out.push(base_sc[k] + 0.5 * d);
        }
    }
    out
}

/// Apply whitened `V_fg` classifier to pure visual search (`+Yes` + `-No`):
/// gates `sigmoid(delta)` by foreground centroid z-score `sigmoid(1.5 * (z_fg - 2.5))`
/// (`0.023` at `z=0`, `0.001` at `z=-2`, `0.905` at `z=4`; zero `V_ctx` bleed).
fn apply_visual_clf(ids: &[u32], z_fg: &[f32], delta: &[f32], clf: &LinearClf) -> Vec<f32> {
    let mut out = Vec::with_capacity(ids.len());
    for k in 0..ids.len() {
        let id = ids[k];
        if clf.neg_set.contains(&id) {
            out.push(0.0);
            continue;
        }
        if clf.pos_set.contains(&id) {
            out.push(0.995);
            continue;
        }
        let gate = sigmoid(1.5 * (z_fg[k] - 2.5));
        out.push(gate * sigmoid(delta[k]));
    }
    out
}

#[inline]
fn adaptive_logreg_reg(n_pos: usize) -> f32 {
    (0.025 / (n_pos.max(1) as f32)).clamp(0.004, 0.025)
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

#[inline]
fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x.clamp(-20.0, 20.0)).exp())
}

fn l2_normalize(v: &mut [f32; FULL_DIMS]) {
    let n = v.iter().map(|&x| x * x).sum::<f32>().sqrt() + 1e-12;
    for x in v.iter_mut() { *x /= n; }
}

fn l2_normalize_512(v: &mut [f32; PCA_DIMS]) {
    let n = v.iter().map(|&x| x * x).sum::<f32>().sqrt() + 1e-12;
    for x in v.iter_mut() { *x /= n; }
}

fn top_k_mean(xs: &[f32], k: usize) -> f32 {
    if xs.is_empty() { return 0.0; }
    let mut copy = xs.to_vec();
    let kk = k.min(copy.len());
    copy.select_nth_unstable_by(kk - 1, |a, b| b.total_cmp(a));
    copy[..kk].iter().sum::<f32>() / (kk as f32)
}

fn compute_ctx_dominance(pf: &[f32], pc: &[f32]) -> f32 {
    let m_fg = top_k_mean(pf, 20);
    let m_ctx = top_k_mean(pc, 20);
    // With soft-dimmed V_fg, a 0.12 lead by V_ctx cleanly identifies context-dependent queries (trampoline, pool, roundabout)
    // while intrinsic queries (bright red car, solar panels, tennis court) stay at w_ctx ~ 0!
    ((m_ctx - m_fg) / 0.12).clamp(0.0, 1.0)
}

/// Adaptive fg/ctx fusion: foreground leads on intrinsic queries (zero neighbor bleed),
/// while context boosts ambiguous objects (trampolines/pools/roundabouts) WITHOUT letting
/// pure-context neighbor bleed (P_fg = 0.000, like boarding stairs next to an airplane!) beat whole objects.
fn fuse_fg_ctx(pf: &[f32], pc: &[f32], w_ctx: f32) -> Vec<f32> {
    let g_w = 0.18 + 0.32 * w_ctx;
    pf.iter().zip(pc).map(|(&f, &c)| {
        let f_eff = f * (1.0 - w_ctx + w_ctx * (c / 0.12).clamp(0.0, 1.0));
        let geom = f_eff.clamp(1e-6, 1.0).powf(1.0 - g_w) * c.clamp(1e-6, 1.0).powf(g_w);
        let ctx_only = w_ctx * c * (f / 0.08).clamp(0.0, 1.0);
        f_eff.max(geom).max(ctx_only)
    }).collect()
}

fn city_z_mmap(
    db: &CfObj,
    pool: &ThreadPool,
    cand: &[u32],
    w_fg: &[f32; PCA_DIMS],
    w_ctx: &[f32; PCA_DIMS],
    ctx_w: f32,
) -> Vec<f32> {
    // Candidates are already faulted into OS page cache by Stage 2 -> read directly via mmap (zero syscalls!).
    let (sf, sc) = db.stage2_rerank_dual_mmap(pool, cand, w_fg, 0.0, w_ctx, 0.0);
    let sd_f = pca_proj_std(w_fg, db.eig_fg());
    let sd_c = pca_proj_std(w_ctx, db.eig_ctx());
    let fg_w = 1.0 - ctx_w;
    sf.iter().zip(&sc).map(|(&a, &b)| fg_w * (a / sd_f) + ctx_w * (b / sd_c)).collect()
}

fn apply_qe_blend(base_probs: &[f32], z_aux: &[f32], qe: &QeParams) -> Vec<f32> {
    base_probs
        .iter()
        .zip(z_aux)
        .map(|(&p, &z)| {
            let pc = p.clamp(1e-5, 1.0 - 1e-5);
            let l0 = (pc / (1.0 - pc)).ln();
            let aux_l = qe.l_lo + (z - qe.z_lo) * qe.slope;
            sigmoid((1.0 - qe.aux_weight) * l0 + qe.aux_weight * aux_l)
        })
        .collect()
}

/// Two-point quantile logit calibration anchoring both top-200 mean and pool median to SigLIP 2 logits.
/// Returns `(blended_probs, l_lo, z_lo, slope)` so `QueryScorer::Text` can reproduce exact QE scores on viewports.
fn calibrate_blend_to_probs(base_probs: &[f32], z_aux: &[f32], aux_weight: f32) -> (Vec<f32>, f32, f32, f32) {
    let n = base_probs.len();
    if n == 0 { return (Vec::new(), 0.0, 0.0, 1.0); }
    let logits: Vec<f32> = base_probs.iter().map(|&p| {
        let pc = p.clamp(1e-5, 1.0 - 1e-5);
        (pc / (1.0 - pc)).ln()
    }).collect();
    let k = 200.min(n);
    let mut ord: Vec<usize> = (0..n).collect();
    ord.select_nth_unstable_by(k - 1, |&a, &b| base_probs[b].total_cmp(&base_probs[a]));
    let l_hi = ord[..k].iter().map(|&i| logits[i]).sum::<f32>() / k as f32;
    let z_hi = ord[..k].iter().map(|&i| z_aux[i]).sum::<f32>() / k as f32;
    let l_lo = median_f32(&logits);
    let z_lo = median_f32(z_aux);
    let slope = ((l_hi - l_lo) / (z_hi - z_lo).max(1.0)).clamp(0.4, 3.5);
    let probs = logits.iter().zip(z_aux).map(|(&l0, &z)| {
        let aux_l = l_lo + (z - z_lo) * slope;
        sigmoid((1.0 - aux_weight) * l0 + aux_weight * aux_l)
    }).collect();
    (probs, l_lo, z_lo, slope)
}

fn median_f32(xs: &[f32]) -> f32 {
    let mut v = xs.to_vec();
    let mid = v.len() / 2;
    *v.select_nth_unstable_by(mid, |a, b| a.total_cmp(b)).1
}

/// Spatial-grid deduplication over score-sorted objects (~1-2 ms).
fn dedup_spatial(db: &CfObj, ord_ids: &[u32], ord_sc: &[f32], max_keep: usize, is_prob: bool, min_dist: f32) -> (Vec<u32>, Vec<f32>) {
    let n = ord_ids.len().min(max_keep.saturating_mul(3));
    if n == 0 { return (Vec::new(), Vec::new()); }
    let meta = db.meta();
    // Tight 25 m grid cells (or min_dist when spacing rare hits) -> checks ~3 neighbors instead of ~900!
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
        // Stop deduplicating dead probability tail (< 0.12) that never shows on map or in Count strata!
        if !s.is_finite() || (is_prob && s < 0.12 && kept_ids.len() >= 250) { break; }
        let oi = ord_ids[idx_r];
        let m = &meta[oi as usize];
        let b = m.bbox_tm35;
        let (cx, cy) = m.center();
        let a1 = ((b[2] - b[0]) * (b[3] - b[1])).max(1.0);
        let mut skip = false;
        let mut to_kill = Vec::new();

        grid.for_each_in_box(b[0] - pad, b[1] - pad, b[2] + pad, b[3] + pad, |sl| {
            if skip || !alive[sl] { return; }
            if min_dist > 0.0 {
                let (kx, ky) = kept_cxy[sl];
                if (cx - kx) * (cx - kx) + (cy - ky) * (cy - ky) < min_dist * min_dist {
                    skip = true;
                    return;
                }
            }
            let pb = kept_box[sl];
            let iw = b[2].min(pb[2]) - b[0].max(pb[0]);
            if iw <= 0.0 { return; }
            let ih = b[3].min(pb[3]) - b[1].max(pb[1]);
            if ih <= 0.0 { return; }
            let inter = iw * ih;
            let pa = kept_area[sl];
            if inter / (a1 + pa - inter + 1e-6) >= 0.40 { skip = true; return; }
            if a1 < 0.38 * pa && (inter / a1) >= 0.70 { skip = true; return; }
            if pa < 0.38 * a1 && (inter / pa) >= 0.70 && s >= kept_sc[sl] - delta_tol {
                to_kill.push(sl);
            }
        });
        if skip { continue; }
        for sl in to_kill { alive[sl] = false; }

        let slot = kept_ids.len();
        kept_ids.push(oi);
        kept_sc.push(s);
        kept_box.push(b);
        kept_area.push(a1);
        kept_cxy.push((cx, cy));
        alive.push(true);
        // Insert into all cells touched by the object's bbox (so large buildings still collide with cars inside them!)
        let gx0 = (b[0] / cell_sz).floor() as i32;
        let gx1 = (b[2] / cell_sz).floor() as i32;
        let gy0 = (b[1] / cell_sz).floor() as i32;
        let gy1 = (b[3] / cell_sz).floor() as i32;
        for gx in gx0..=gx1 {
            for gy in gy0..=gy1 {
                grid.insert((gx as f32 + 0.5) * cell_sz, (gy as f32 + 0.5) * cell_sz, slot);
            }
        }
        if kept_ids.len() >= max_keep { break; }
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
    if ids.len() <= top_n { return; }
    let mut ord: Vec<usize> = (0..ids.len()).collect();
    ord.select_nth_unstable_by(top_n - 1, |&a, &b| sc[b].total_cmp(&sc[a]));
    let ni: Vec<u32> = ord[..top_n].iter().map(|&k| ids[k]).collect();
    let ns: Vec<f32> = ord[..top_n].iter().map(|&k| sc[k]).collect();
    *ids = ni;
    *sc = ns;
}

fn score_color_attr_ids(
    db: &CfObj,
    pool: &ThreadPool,
    ids: &[u32],
    params: &ColorAttrParams,
) -> Vec<f32> {
    let (cf, cc) = db.stage2_rerank_dual(
        pool,
        ids,
        &params.q_noun_fg,
        params.b_noun_fg,
        &params.q_noun_ctx,
        params.b_noun_ctx,
    );
    let p_col = db.stage2_fg_softmax_mmap(
        pool,
        ids,
        &params.color_queries,
        params.target_idx,
        params.tau,
    );
    let ls = db.hdr.logit_scale;
    let lb = db.hdr.logit_bias;
    let mut out = Vec::with_capacity(ids.len());
    for i in 0..ids.len() {
        let pf = sigmoid(ls * cf[i] + lb);
        let pc = sigmoid(ls * cc[i] + lb);
        // Safe fg/ctx objectness gate: rescues shadowed/black objects (pf ~ 0.08, pc ~ 0.55)
        // while keeping pure-context neighbor bleed (pf ~ 0.0005) strictly crushed.
        let p_obj = pf.max(pc * (pf / 0.03).clamp(0.0, 1.0));
        out.push(p_col[i] * p_obj.clamp(1e-6, 1.0).powf(params.gamma));
    }
    out
}

/// Detect `[intensity?] <color> <noun>` queries (e.g. `"red car"`, `"bright red car"`, `"dark blue boat"`)
/// for Bayes' rule competing-color softmax scoring. Returns `None` on explicit `-neg` algebra or bare colors.
fn parse_color_query(expr: &str) -> Option<(&'static str, String)> {
    let trimmed = expr.trim();
    if trimmed.contains(" -") {
        return None;
    }
    let words: Vec<&str> = trimmed.split_whitespace().collect();
    if words.len() < 2 {
        return None;
    }
    let mut idx = 0usize;
    let w0 = words[0].to_ascii_lowercase();
    if matches!(w0.as_str(), "bright" | "vivid" | "dark" | "light" | "deep" | "pale") {
        if words.len() < 3 {
            return None;
        }
        idx = 1;
    }
    let cw = words[idx].to_ascii_lowercase();
    let canon: &'static str = match cw.as_str() {
        "red" | "crimson" | "scarlet" | "maroon" => "red",
        "white" => "white",
        "black" => "black",
        "blue" | "navy" => "blue",
        "gray" | "grey" | "silver" => "gray",
        "yellow" | "gold" => "yellow",
        "green" => "green",
        "orange" => "orange",
        "brown" => "brown",
        "pink" => "pink",
        "purple" | "violet" => "purple",
        "cyan" | "turquoise" | "teal" => "cyan",
        "beige" | "tan" => "beige",
        _ => return None,
    };
    let noun = words[idx + 1..].join(" ");
    if noun.is_empty() {
        return None;
    }
    Some((canon, noun))
}

fn parse_contrastive(expr: &str) -> (String, Vec<String>) {
    let mut parts = expr.split(" -");
    let pos = parts.next().unwrap_or("").trim().to_string();
    let negs: Vec<String> = parts.map(|s| s.trim().to_string()).filter(|s| !s.is_empty()).collect();
    (pos, negs)
}

fn parse_spatial_query(expr: &str) -> Option<(String, SpatialRel, String)> {
    let lower = expr.to_lowercase();
    for (kw, rel) in [
        (" not near ", SpatialRel::Far(40.0)),
        (" far from ", SpatialRel::Far(60.0)),
        (" away from ", SpatialRel::Far(60.0)),
        (" inside ", SpatialRel::Inside),
        (" next to ", SpatialRel::Near(20.0)),
        (" near ", SpatialRel::Near(25.0)),
    ] {
        if let Some(idx) = lower.find(kw) {
            let lhs = expr[..idx].trim();
            let rhs = expr[idx + kw.len()..].trim();
            if !lhs.is_empty() && !rhs.is_empty() {
                return Some((lhs.to_string(), rel, rhs.to_string()));
            }
        }
    }
    None
}

fn dot_512(a: &[f32; PCA_DIMS], b: &[f32; PCA_DIMS]) -> f32 {
    let mut s = 0.0f32;
    for d in 0..PCA_DIMS {
        s += a[d] * b[d];
    }
    s
}

/// Population standard deviation of `dot(w, v_pca)` using diagonal PCA eigenvalues.
fn pca_proj_std(w: &[f32; PCA_DIMS], eig: &[f32]) -> f32 {
    (w.iter()
        .zip(eig)
        .map(|(&wi, &ei)| (wi as f64) * (wi as f64) * (ei as f64))
        .sum::<f64>()
        + 1e-8)
        .sqrt() as f32
}

/// Typical L2 norm `||W v_fg||_2` on feedback objects (clamped around global isotropic expectation)
/// so whitened unit-vector classifiers `(w, b)` map cleanly into linear `v_fg` Stage-1 dot products.
fn typical_whitened_fg_norm(db: &CfObj, sample_ids: &[usize]) -> f32 {
    let eig = db.eig_fg();
    let ridge = WHITEN_RIDGE as f64;
    let r_global = eig
        .iter()
        .map(|&e| (e as f64) / ((e as f64) + ridge))
        .sum::<f64>()
        .sqrt() as f32;
    let mut sum = 0.0f32;
    let mut cnt = 0usize;
    for &id in sample_ids {
        if id < db.n() {
            let v = db.pca_vec_fg(id);
            let n2: f32 = v
                .iter()
                .zip(eig)
                .map(|(&vi, &ei)| vi * vi / (ei + WHITEN_RIDGE))
                .sum();
            sum += n2.sqrt();
            cnt += 1;
        }
    }
    if cnt == 0 {
        r_global.max(1e-3)
    } else {
        (sum / cnt as f32).clamp(0.5 * r_global, 2.0 * r_global).max(1e-3)
    }
}

/// Fold a whitened unit-vector linear classifier `(w, b)` directly into a base PCA-512 linear query
/// so Stage-1 SIMD scan ranks all 3.1M objects by `base_scale * dot(q_base, v) + base_bias + w_mult * dot(w, W v / r_typ) + b_extra`.
#[allow(clippy::too_many_arguments)]
fn combine_linear_with_whitened(
    q_base: &[f32; PCA_DIMS],
    base_scale: f32,
    base_bias: f32,
    w_white: &[f32; PCA_DIMS],
    w_mult: f32,
    b_extra: f32,
    r_typ: f32,
    eig_fg: &[f32],
) -> ([f32; PCA_DIMS], f32) {
    let mut out = [0.0f32; PCA_DIMS];
    let inv_r = w_mult / r_typ.max(1e-6);
    for d in 0..PCA_DIMS {
        out[d] = base_scale * q_base[d] + (w_white[d] * inv_r) / (eig_fg[d] + WHITEN_RIDGE).sqrt();
    }
    (out, base_bias + b_extra)
}

/// Semi-supervised L2-regularized logistic regression in whitened `PCA-512` foreground space.
///
/// Trains against explicit `-No` examples (weight `w_neg`) plus unlabeled local & city-wide background
/// examples `bg` (weight `w_bg`) via Nesterov accelerated gradient descent (120 steps, ~0.4 ms, zero crates).
/// Shared coarse class features cancel out while unlabeled background negatives prevent unclicked
/// subtypes (e.g. white/silver cars when only black cars were clicked `-No`) from leaking through.
fn fit_semi_logreg(
    pos: &[[f32; PCA_DIMS]],
    neg: &[[f32; PCA_DIMS]],
    bg: &[[f32; PCA_DIMS]],
    reg: f32,
    w_neg: f32,
    w_bg: f32,
) -> ([f32; PCA_DIMS], f32) {
    let mut w = [0.0f32; PCA_DIMS];
    if pos.is_empty() || (neg.is_empty() && bg.is_empty()) {
        return (w, 0.0);
    }
    let cp = 1.0 / pos.len() as f32;
    let eff_wn = if neg.is_empty() { 0.0 } else { w_neg };
    let eff_wb = if bg.is_empty() { 0.0 } else { w_bg };
    let cn = if neg.is_empty() { 0.0 } else { eff_wn / neg.len() as f32 };
    let cb = if bg.is_empty() { 0.0 } else { eff_wb / bg.len() as f32 };
    // Smoothness upper bound L <= reg + 0.5 * (1 + eff_wn + eff_wb) + 0.5 (since ||x||_2 = 1 and |sigma''| <= 0.25).
    let step = 1.0 / (reg + 0.5 * (1.0 + eff_wn + eff_wb) + 0.5);

    let mut b = 0.0f32;
    let mut yw = [0.0f32; PCA_DIMS];
    let mut yb = 0.0f32;

    for t in 0..120 {
        let mut gw = [0.0f32; PCA_DIMS];
        for d in 0..PCA_DIMS {
            gw[d] = reg * yw[d];
        }
        let mut gb = 0.0f32;

        for x in pos {
            let err = -cp * sigmoid(-(dot_512(&yw, x) + yb));
            gb += err;
            for d in 0..PCA_DIMS {
                gw[d] += err * x[d];
            }
        }
        if cn > 0.0 {
            for x in neg {
                let err = cn * sigmoid(dot_512(&yw, x) + yb);
                gb += err;
                for d in 0..PCA_DIMS {
                    gw[d] += err * x[d];
                }
            }
        }
        if cb > 0.0 {
            for x in bg {
                let err = cb * sigmoid(dot_512(&yw, x) + yb);
                gb += err;
                for d in 0..PCA_DIMS {
                    gw[d] += err * x[d];
                }
            }
        }

        let mut nw = [0.0f32; PCA_DIMS];
        for d in 0..PCA_DIMS {
            nw[d] = yw[d] - step * gw[d];
        }
        let nb = yb - step * gb;

        let mom = (t as f32) / ((t + 3) as f32);
        for d in 0..PCA_DIMS {
            yw[d] = nw[d] + mom * (nw[d] - w[d]);
        }
        yb = nb + mom * (nb - b);
        w = nw;
        b = nb;
    }
    (w, b)
}

#[cfg(test)]
fn fit_whitened_logreg(
    pos: &[[f32; PCA_DIMS]],
    neg: &[[f32; PCA_DIMS]],
    reg: f32,
) -> ([f32; PCA_DIMS], f32) {
    fit_semi_logreg(pos, neg, &[], reg, 1.0, 0.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn whitened_logreg_cancels_shared_class_and_separates_attribute() {
        let mk = |car: f32, color: f32, light: f32| {
            let mut v = [0.0f32; PCA_DIMS];
            v[0] = car;
            v[1] = color;
            v[2] = light;
            l2_normalize_512(&mut v);
            v
        };
        // Dominant shared car/parking-lot feature (0.92), small paint color (+0.25 red / -0.25 black),
        // and confounding lighting (+0.25 sun / -0.25 shadow).
        let red_sun = mk(0.92, 0.25, 0.25);
        let red_shadow = mk(0.92, 0.25, -0.25);
        let black_sun = mk(0.92, -0.25, 0.25);
        let black_shadow = mk(0.92, -0.25, -0.25);
        let neutral_car = mk(1.0, 0.0, 0.0);

        // User marks 2 red cars +Yes (sun + shadow) and 1 black car -No (shadow):
        let (w, b) = fit_whitened_logreg(&[red_sun, red_shadow], &[black_shadow], 0.015);
        let s_red_sun = dot_512(&w, &red_sun) + b;
        let s_red_sh = dot_512(&w, &red_shadow) + b;
        let s_blk_sun = dot_512(&w, &black_sun) + b;
        let s_blk_sh = dot_512(&w, &black_shadow) + b;
        let s_neutral = dot_512(&w, &neutral_car) + b;

        // Every red car gets boosted, every black car gets suppressed, shared car feature stays near 0.
        assert!(s_red_sun > 1.5, "red sun should be strongly positive, got {s_red_sun}");
        assert!(s_red_sh > 1.0, "red shadow should stay positive, got {s_red_sh}");
        assert!(s_blk_sun < -0.5, "black sun should be negative, got {s_blk_sun}");
        assert!(s_blk_sh < -1.5, "black shadow should be strongly negative, got {s_blk_sh}");
        assert!(s_neutral.abs() < 0.8, "shared car axis should cancel out, got {s_neutral}");
    }

    #[test]
    fn fuse_fg_ctx_suppresses_pure_context_bleed_but_boosts_real_objects() {
        // Object 0: neighbor bleed (P_fg = 0.0, P_ctx = 0.92, e.g. boarding stairs beside an airplane)
        // Object 1: real context-boosted object (P_fg = 0.12, P_ctx = 0.92, e.g. backyard trampoline)
        let fused = fuse_fg_ctx(&[0.0, 0.12], &[0.92, 0.92], 0.9);
        assert!(fused[0] < 0.05, "pure context bleed must stay suppressed, got {}", fused[0]);
        assert!(fused[1] > 0.80, "genuine foreground+context hit must score high, got {}", fused[1]);
    }

    #[test]
    fn query_parsers_handle_algebra_and_spatial_joins() {
        let (pos, negs) = parse_contrastive("tennis court -red clay -parking");
        assert_eq!(pos, "tennis court");
        assert_eq!(negs, vec!["red clay", "parking"]);

        let join = parse_spatial_query("boat or sailboat near wooden pier");
        assert_eq!(
            join,
            Some(("boat or sailboat".to_string(), SpatialRel::Near(25.0), "wooden pier".to_string()))
        );
        assert_eq!(parse_spatial_query("backyard trampoline"), None);

        assert_eq!(parse_color_query("red car"), Some(("red", "car".to_string())));
        assert_eq!(parse_color_query("bright red car"), Some(("red", "car".to_string())));
        assert_eq!(parse_color_query("dark blue wooden boat"), Some(("blue", "wooden boat".to_string())));
        assert_eq!(parse_color_query("silver van"), Some(("gray", "van".to_string())));
        assert_eq!(parse_color_query("red car -white car"), None);
        assert_eq!(parse_color_query("red"), None);
        assert_eq!(parse_color_query("swimming pool"), None);
    }

    #[test]
    fn combine_linear_with_whitened_matches_exact_text_plus_classifier_logit() {
        let mut eig = [0.05f32; PCA_DIMS];
        eig[0] = 0.25;
        eig[1] = 0.08;
        let mut q_text = [0.0f32; PCA_DIMS];
        q_text[0] = 0.4;
        q_text[1] = -0.2;
        let mut w = [0.0f32; PCA_DIMS];
        w[0] = 0.1;
        w[1] = 1.8;
        let mut v = [0.0f32; PCA_DIMS];
        v[0] = 0.5;
        v[1] = 0.3;
        v[2] = -0.1;

        let mut u = [0.0f32; PCA_DIMS];
        let mut norm2 = 0.0f32;
        for d in 0..PCA_DIMS {
            u[d] = v[d] / (eig[d] + WHITEN_RIDGE).sqrt();
            norm2 += u[d] * u[d];
        }
        let r_exact = norm2.sqrt();
        for x in &mut u { *x /= r_exact; }

        let (ls, bf, lb, b_clf) = (110.0f32, 0.08f32, -12.0f32, -0.45f32);
        let expected = ls * (dot_512(&q_text, &v) + bf) + lb + (dot_512(&w, &u) + b_clf);
        let (q_comb, b_comb) = combine_linear_with_whitened(
            &q_text, ls, ls * bf + lb, &w, 1.0, b_clf, r_exact, &eig,
        );
        let got = dot_512(&q_comb, &v) + b_comb;
        assert!((got - expected).abs() < 1e-4, "expected {expected}, got {got}");
    }

    #[test]
    fn multiplicative_text_clf_rejects_wrong_color_and_wrong_class_and_rescues_shadowed_hit() {
        let clf = LinearClf {
            w: [0.0; PCA_DIMS],
            b: 0.0,
            subtractive_only: false,
            pos_set: HashSet::new(),
            neg_set: HashSet::new(),
        };
        // 0: white car on "car" (P_base=0.97, clf=-2.5) -> must be rejected (<0.20)
        // 1: red roof on "car" (P_base=0.005, clf=+2.5) -> must be rejected (<0.25)
        // 2: shadowed red car (P_base=0.30, clf=+2.5) -> must be rescued (>0.55)
        // 3: bright red car (P_base=0.92, clf=+2.5) -> strong match (>0.85)
        let sc = apply_text_clf(
            &[0, 1, 2, 3],
            &[0.97, 0.005, 0.30, 0.92],
            &[-2.5, 2.5, 2.5, 2.5],
            true,
            &clf,
        );
        assert!(sc[0] < 0.20, "white car must be rejected, got {}", sc[0]);
        assert!(sc[1] < 0.16, "red roof must be strongly rejected, got {}", sc[1]);
        assert!(sc[2] > 0.58, "shadowed red car must be rescued, got {}", sc[2]);
        assert!(sc[3] > 0.85, "bright red car must score high, got {}", sc[3]);
    }

    #[test]
    fn visual_clf_gate_suppresses_non_matches_and_keeps_high_z_hits() {
        let clf = LinearClf {
            w: [0.0; PCA_DIMS],
            b: 0.0,
            subtractive_only: false,
            pos_set: HashSet::new(),
            neg_set: HashSet::new(),
        };
        let sc = apply_visual_clf(&[0, 1, 2], &[-2.0, 0.0, 4.5], &[3.0, 3.0, 3.0], &clf);
        assert!(sc[0] < 0.01, "z=-2 non-match must be gated out, got {}", sc[0]);
        assert!(sc[1] < 0.05, "z=0 non-match must be gated out, got {}", sc[1]);
        assert!(sc[2] > 0.88, "z=4.5 positive match must pass gate, got {}", sc[2]);
    }

    #[test]
    fn qe_blend_reproduces_calibrate_blend_exactly() {
        let base = vec![0.05, 0.15, 0.35, 0.62, 0.88, 0.96];
        let z_aux = vec![-1.2, 0.4, 1.8, 3.1, 4.7, 5.9];
        let (probs, l_lo, z_lo, slope) = calibrate_blend_to_probs(&base, &z_aux, 0.28);
        let qe = QeParams {
            wf_p: [0.0; PCA_DIMS],
            wc_p: [0.0; PCA_DIMS],
            qe_ctx_w: 0.20,
            l_lo,
            z_lo,
            slope,
            aux_weight: 0.28,
        };
        let reproduced = apply_qe_blend(&base, &z_aux, &qe);
        for (a, b) in probs.iter().zip(&reproduced) {
            assert!((a - b).abs() < 1e-6, "QE mismatch: {a} vs {b}");
        }
    }
}
