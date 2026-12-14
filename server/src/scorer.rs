//! Reusable exact Stage-2 scorers (`Text+QE`, `ColorAttr`, `Visual`) and query parsers.
//!
//! Storing `QueryScorer` on `QuerySession` guarantees zoomed-in exact Hilbert `/view_matches`
//! scores stay bit-for-bit identical to global `/search` scores across the 8,000-object zoom boundary.

use crate::cfobj::{CfObj, FULL_DIMS, PCA_DIMS, WHITEN_INV_RIDGE};
use crate::pool::ThreadPool;
use crate::refine::{LinearClf, apply_text_clf, apply_visual_clf, l2_normalize_512, sigmoid};

pub const CANON_COLORS: [&str; 7] = ["red", "white", "black", "blue", "gray", "yellow", "green"];

#[derive(Clone, Copy, PartialEq, Debug)]
pub enum SpatialRel {
    Near(f32),
    Far(f32),
    Inside,
}

/// Reusable Whitened-QE prototype & two-point logit calibration persisted on `QueryScorer::Text`
/// so zoomed-in `/view_matches` scores stay bit-for-bit consistent across the 8,000-object zoom boundary.
#[derive(Clone)]
pub struct QeParams {
    pub wf_p: [f32; PCA_DIMS],
    pub wc_p: [f32; PCA_DIMS],
    pub qe_ctx_w: f32,
    pub l_lo: f32,
    pub z_lo: f32,
    pub slope: f32,
    pub aux_weight: f32,
}

/// Zero-shot Bayes' rule color-attribute scorer:
/// `P(color, noun | v) = P(color | noun, v_fg) * P(noun | v_fg, v_ctx)^0.40`.
/// Uses pure-`V_fg` softmax over competing colors (zero neighbor context bleed, cancels out the
/// shared noun component) gated by a safe `fg/ctx` objectness prior (rescues dark/shadowed
/// objects while crushing off-class colored objects like red roofs or shipping containers).
#[derive(Clone)]
pub struct ColorAttrParams {
    pub q_noun_fg: [f32; PCA_DIMS],
    pub b_noun_fg: f32,
    pub q_noun_ctx: [f32; PCA_DIMS],
    pub b_noun_ctx: f32,
    pub color_queries: Vec<([f32; PCA_DIMS], f32)>,
    pub target_idx: usize,
    pub tau: f32,
    pub gamma: f32,
}

/// Reusable exact Stage-2 scorer stored in `QuerySession` so zoomed-in `/view_matches`
/// scores every object in the viewport directly via Hilbert cells.
#[derive(Clone)]
pub enum QueryScorer {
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
    pub fn is_color_attr(&self) -> bool {
        matches!(self, QueryScorer::ColorAttr { .. })
    }

    pub fn suggested_th(&self, is_prob: bool, rare: bool, scores: &[f32]) -> f32 {
        if is_prob {
            if self.is_color_attr() { 0.40 } else { 0.50 }
        } else if rare {
            scores.get(50.min(scores.len().saturating_sub(1))).copied().unwrap_or(25.0)
        } else {
            let top = scores.first().copied().unwrap_or(4.6);
            ((top * 0.68).clamp(3.8, 4.8) * 100.0).round() * 0.01
        }
    }

    pub fn with_clf(self, new_clf: LinearClf, clear_qe: bool) -> Self {
        match self {
            QueryScorer::Text { qf_p, bf, qc_p, bc, w_ctx, is_prob, qe, .. } => QueryScorer::Text {
                qf_p,
                bf,
                qc_p,
                bc,
                w_ctx,
                is_prob,
                qe: if clear_qe { None } else { qe },
                clf: Some(new_clf),
            },
            QueryScorer::ColorAttr { params, .. } => QueryScorer::ColorAttr {
                params,
                clf: Some(new_clf),
            },
            QueryScorer::Visual { wf, wc, .. } => QueryScorer::Visual {
                wf,
                wc,
                clf: Some(new_clf),
            },
            QueryScorer::SessionOnly => QueryScorer::SessionOnly,
        }
    }

    pub fn score_ids(&self, db: &CfObj, pool: &ThreadPool, ids: &[u32]) -> Vec<f32> {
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

/// Build `ColorAttrParams` + contrastive Stage-1 foreground query vector from boot-warmed color offsets.
pub fn build_color_attr_query<F>(
    db: &CfObj,
    color: &'static str,
    noun: &str,
    mut embed: F,
) -> (Box<ColorAttrParams>, [f32; PCA_DIMS])
where
    F: FnMut(&str) -> [f32; FULL_DIMS],
{
    let v_noun = embed(noun);
    let v_obj = embed("object");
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
        let vc_obj = embed(&format!("{c} object"));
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
    (params, q_s1_fg)
}

pub fn score_color_attr_ids(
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

/// Adaptive `fg/ctx` fusion + optional spatial-diverse Whitened-QE over already-reranked Stage-2 candidates.
pub fn finalize_text_stage2(
    db: &CfObj,
    pool: &ThreadPool,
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
        if sv < 0.45 {
            break;
        }
        let oi = cand[pos] as usize;
        let (x, y) = meta[oi].center();
        if seeds.iter().all(|&(si, _)| {
            let (sx, sy) = meta[si].center();
            (x - sx) * (x - sx) + (y - sy) * (y - sy) > 225.0
        }) {
            seeds.push((oi, sv * sv));
            if seeds.len() >= 20 {
                break;
            }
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
        wf_p[d] /= eig_f[d] + WHITEN_INV_RIDGE;
        wc_p[d] /= eig_c[d] + WHITEN_INV_RIDGE;
    }
    l2_normalize_512(&mut wf_p);
    l2_normalize_512(&mut wc_p);

    // Rerank existing Stage-1 candidate pool directly (98.3% Top-50 parity, zero 2nd Stage-1/SSD wave).
    let qe_ctx_w = (0.15 + 0.75 * w_ctx).clamp(0.15, 0.90);
    let z_vis = city_z_mmap(db, pool, cand, &wf_p, &wc_p, qe_ctx_w);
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

/// Detect `[intensity?] <color> <noun>` queries (e.g. `"red car"`, `"bright red car"`, `"dark blue boat"`)
/// for Bayes' rule competing-color softmax scoring. Returns `None` on explicit `-neg` algebra or bare colors.
pub fn parse_color_query(expr: &str) -> Option<(&'static str, String)> {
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

pub fn parse_contrastive(expr: &str) -> (String, Vec<String>) {
    let mut parts = expr.split(" -");
    let pos = parts.next().unwrap_or("").trim().to_string();
    let negs: Vec<String> = parts.map(|s| s.trim().to_string()).filter(|s| !s.is_empty()).collect();
    (pos, negs)
}

pub fn parse_spatial_query(expr: &str) -> Option<(String, SpatialRel, String)> {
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

pub fn city_z_mmap(
    db: &CfObj,
    pool: &ThreadPool,
    cand: &[u32],
    w_fg: &[f32; PCA_DIMS],
    w_ctx: &[f32; PCA_DIMS],
    ctx_w: f32,
) -> Vec<f32> {
    let (sf, sc) = db.stage2_rerank_dual_mmap(pool, cand, w_fg, 0.0, w_ctx, 0.0);
    let sd_f = pca_proj_std(w_fg, db.eig_fg());
    let sd_c = pca_proj_std(w_ctx, db.eig_ctx());
    let fg_w = 1.0 - ctx_w;
    sf.iter().zip(&sc).map(|(&a, &b)| fg_w * (a / sd_f) + ctx_w * (b / sd_c)).collect()
}

/// Population standard deviation of `dot(w, v_pca)` using diagonal PCA eigenvalues.
pub fn pca_proj_std(w: &[f32; PCA_DIMS], eig: &[f32]) -> f32 {
    (w.iter()
        .zip(eig)
        .map(|(&wi, &ei)| (wi as f64) * (wi as f64) * (ei as f64))
        .sum::<f64>()
        + 1e-8)
        .sqrt() as f32
}

pub fn l2_normalize(v: &mut [f32; FULL_DIMS]) {
    let n = v.iter().map(|&x| x * x).sum::<f32>().sqrt() + 1e-12;
    for x in v.iter_mut() {
        *x /= n;
    }
}

fn top_k_mean(xs: &[f32], k: usize) -> f32 {
    if xs.is_empty() {
        return 0.0;
    }
    let mut copy = xs.to_vec();
    let kk = k.min(copy.len());
    copy.select_nth_unstable_by(kk - 1, |a, b| b.total_cmp(a));
    copy[..kk].iter().sum::<f32>() / (kk as f32)
}

fn compute_ctx_dominance(pf: &[f32], pc: &[f32]) -> f32 {
    let m_fg = top_k_mean(pf, 20);
    let m_ctx = top_k_mean(pc, 20);
    ((m_ctx - m_fg) / 0.12).clamp(0.0, 1.0)
}

/// Adaptive fg/ctx fusion: foreground leads on intrinsic queries (zero neighbor bleed),
/// while context boosts ambiguous objects (trampolines/pools/roundabouts) without letting
/// pure-context neighbor bleed (`P_fg = 0.000`, e.g. boarding stairs beside an airplane) beat whole objects.
pub fn fuse_fg_ctx(pf: &[f32], pc: &[f32], w_ctx: f32) -> Vec<f32> {
    let g_w = 0.18 + 0.32 * w_ctx;
    pf.iter()
        .zip(pc)
        .map(|(&f, &c)| {
            let f_eff = f * (1.0 - w_ctx + w_ctx * (c / 0.12).clamp(0.0, 1.0));
            let geom = f_eff.clamp(1e-6, 1.0).powf(1.0 - g_w) * c.clamp(1e-6, 1.0).powf(g_w);
            let ctx_only = w_ctx * c * (f / 0.08).clamp(0.0, 1.0);
            f_eff.max(geom).max(ctx_only)
        })
        .collect()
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
fn calibrate_blend_to_probs(base_probs: &[f32], z_aux: &[f32], aux_weight: f32) -> (Vec<f32>, f32, f32, f32) {
    let n = base_probs.len();
    if n == 0 {
        return (Vec::new(), 0.0, 0.0, 1.0);
    }
    let logits: Vec<f32> = base_probs
        .iter()
        .map(|&p| {
            let pc = p.clamp(1e-5, 1.0 - 1e-5);
            (pc / (1.0 - pc)).ln()
        })
        .collect();
    let k = 200.min(n);
    let mut ord: Vec<usize> = (0..n).collect();
    ord.select_nth_unstable_by(k - 1, |&a, &b| base_probs[b].total_cmp(&base_probs[a]));
    let l_hi = ord[..k].iter().map(|&i| logits[i]).sum::<f32>() / k as f32;
    let z_hi = ord[..k].iter().map(|&i| z_aux[i]).sum::<f32>() / k as f32;
    let l_lo = median_f32(&logits);
    let z_lo = median_f32(z_aux);
    let slope = ((l_hi - l_lo) / (z_hi - z_lo).max(1.0)).clamp(0.4, 3.5);
    let probs = logits
        .iter()
        .zip(z_aux)
        .map(|(&l0, &z)| {
            let aux_l = l_lo + (z - z_lo) * slope;
            sigmoid((1.0 - aux_weight) * l0 + aux_weight * aux_l)
        })
        .collect();
    (probs, l_lo, z_lo, slope)
}

fn median_f32(xs: &[f32]) -> f32 {
    let mut v = xs.to_vec();
    let mid = v.len() / 2;
    *v.select_nth_unstable_by(mid, |a, b| a.total_cmp(b)).1
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fuse_fg_ctx_suppresses_pure_context_bleed_but_boosts_real_objects() {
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
