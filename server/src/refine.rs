//! Semi-supervised `+Yes / -No` foreground refinement in whitened `PCA-512` space.
//!
//! Owns the linear classifier (`LinearClf`), Nesterov logistic regression solver (`fit_semi_logreg`),
//! dense-class-guarded local/global background sampling (`collect_background_vecs`), few-shot
//! auto-mining (`mine_few_shot_positives`, `mine_subtractive_positives`), Stage-1 folding
//! (`combine_linear_with_whitened`), and multiplicative/subtractive score application.

use crate::cfobj::{CfObj, PCA_DIMS, WHITEN_SQRT_RIDGE};
use crate::pool::ThreadPool;
use std::collections::HashSet;

/// Whitened `V_fg` linear classifier trained from `+Yes / -No` + unlabeled background negatives.
#[derive(Clone)]
pub struct LinearClf {
    pub w: [f32; PCA_DIMS],
    pub b: f32,
    /// True for `-No`-only refinement (clamps `delta <= 0` instead of multiplicative AND).
    pub subtractive_only: bool,
    pub pos_set: HashSet<u32>,
    pub neg_set: HashSet<u32>,
}

/// Apply whitened `V_fg` classifier to text/color base scores:
///   - Explicit `+Yes` (`is_prob`): multiplicative AND `P_base^0.35 * sigmoid(delta)` so a huge generic
///     `"car"` prior (`0.97`) cannot override a classifier rejection, non-class objects (`P_base ~ 0.005`)
///     stay rejected, and shadowed true positives (`P_base ~ 0.30`) are rescued.
///   - `-No` only (`subtractive_only`): strictly subtractive `sigmoid(logit(P_base) + delta.min(0.0))`.
pub fn apply_text_clf(ids: &[u32], base_sc: &[f32], delta: &[f32], is_prob: bool, clf: &LinearClf) -> Vec<f32> {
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
pub fn apply_visual_clf(ids: &[u32], z_fg: &[f32], delta: &[f32], clf: &LinearClf) -> Vec<f32> {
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
pub fn adaptive_logreg_reg(n_pos: usize) -> f32 {
    (0.025 / (n_pos.max(1) as f32)).clamp(0.004, 0.025)
}

/// For `1..4` explicit `+Yes`, auto-mine up to `10 - 2*n_pos` diverse high-confidence base matches
/// sitting closer to the `+Yes` centroid than `-No` so 1-click refinement generalizes instead of
/// overfitting 512d space (`1+/1-` jumps `0/29 -> 26/29` median, `F1 0.95`).
#[allow(clippy::too_many_arguments)]
pub fn mine_few_shot_positives(
    db: &CfObj,
    init_ids: &[u32],
    init_scores: &[f32],
    pos_vecs: &[[f32; PCA_DIMS]],
    neg_vecs: &[[f32; PCA_DIMS]],
    pos_set: &HashSet<u32>,
    neg_set: &HashSet<u32>,
    neg_is_base_hit: bool,
) -> Vec<[f32; PCA_DIMS]> {
    let mut train_pos = pos_vecs.to_vec();
    if pos_vecs.len() >= 5 || init_ids.is_empty() {
        return train_pos;
    }
    let mut mp = [0.0f32; PCA_DIMS];
    for v in pos_vecs {
        for d in 0..PCA_DIMS {
            mp[d] += v[d];
        }
    }
    l2_normalize_512(&mut mp);
    let mn_opt = if !neg_vecs.is_empty() {
        let mut mn = [0.0f32; PCA_DIMS];
        for v in neg_vecs {
            for d in 0..PCA_DIMS {
                mn[d] += v[d];
            }
        }
        l2_normalize_512(&mut mn);
        Some(mn)
    } else {
        None
    };
    let min_sp = if neg_is_base_hit { 0.58 } else { 0.35 };
    let min_gap = if neg_is_base_hit { 0.14 } else { 0.06 };
    let want_auto = 10usize.saturating_sub(2 * pos_vecs.len());
    let mut ord: Vec<usize> = (0..init_ids.len()).collect();
    ord.sort_by(|&a, &b| init_scores[b].total_cmp(&init_scores[a]));
    let mut got = 0usize;
    for idx in ord {
        if got >= want_auto || init_scores[idx] < 0.50 {
            break;
        }
        let id = init_ids[idx];
        if pos_set.contains(&id) || neg_set.contains(&id) {
            continue;
        }
        let v = db.whitened_fg_unit(id as usize);
        let sp = dot_512(&v, &mp);
        if sp < min_sp {
            continue;
        }
        if let Some(ref mn) = mn_opt {
            if sp < dot_512(&v, mn) + min_gap || neg_vecs.iter().any(|nv| dot_512(&v, nv) > 0.80) {
                continue;
            }
        }
        train_pos.push(v);
        got += 1;
    }
    train_pos
}

/// Derive up to 16 auto-positives from top base matches far from `-No` (`dot <= 0.85`) for `-No`-only refinement.
pub fn mine_subtractive_positives(
    db: &CfObj,
    cand: &[u32],
    base_sc: &[f32],
    neg_vecs: &[[f32; PCA_DIMS]],
    neg_set: &HashSet<u32>,
) -> (Vec<[f32; PCA_DIMS]>, Vec<usize>) {
    let mut ord: Vec<usize> = (0..cand.len()).collect();
    ord.sort_by(|&a, &b| base_sc[b].total_cmp(&base_sc[a]));
    let mut auto_pos = Vec::new();
    let mut auto_pos_ids = Vec::new();
    for idx in ord {
        if auto_pos.len() >= 16 {
            break;
        }
        let id = cand[idx];
        if neg_set.contains(&id) {
            continue;
        }
        let v = db.whitened_fg_unit(id as usize);
        if !neg_vecs.iter().any(|nv| dot_512(&v, nv) > 0.85) {
            auto_pos.push(v);
            auto_pos_ids.push(id as usize);
        }
    }
    (auto_pos, auto_pos_ids)
}

/// Collect up to ~72 unlabeled background vectors (scale-matched local spatial neighbors around
/// `pos_u32` + city-wide strided objects) excluding anything too similar to `pos_vecs` (`dot >= 0.72`).
///
/// Dense-class guard: when explicit `-No` examples exist, measures what fraction of local spatial
/// neighbors sit closer to the `+Yes` centroid than the `-No` centroid (`frac_pos_like`). On dense
/// local classes (e.g. white cars = 77% of a lot, `frac_pos_like > 0.50`), drops positive-leaning
/// local neighbors and scales down `w_bg` so unlabelled true positives cannot poison recall, while
/// keeping rare classes (`frac_pos_like <= 0.50`) strictly protected by full local hard negatives.
#[allow(clippy::too_many_arguments)]
pub fn collect_background_vecs(
    db: &CfObj,
    pool: &ThreadPool,
    in_border: &[bool],
    pos_u32: &[u32],
    pos_set: &HashSet<u32>,
    neg_set: &HashSet<u32>,
    pos_vecs: &[[f32; PCA_DIMS]],
    neg_vecs: &[[f32; PCA_DIMS]],
) -> (Vec<[f32; PCA_DIMS]>, f32) {
    let is_in_border = |id: usize| in_border.is_empty() || in_border[id];
    let meta = db.meta();
    let mut areas: Vec<f32> = pos_u32.iter().map(|&id| meta[id as usize].area_m2).collect();
    areas.sort_by(|a, b| a.total_cmp(b));
    let med_a = areas.get(areas.len() / 2).copied().unwrap_or(10.0).max(1.0);
    let (lo_a, hi_a) = (0.50 * med_a, 2.0 * med_a);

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
            if pos_set.contains(&oid) || neg_set.contains(&oid) || !is_in_border(oid as usize) {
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
            if !pos_set.contains(&oid) && !neg_set.contains(&oid) && is_in_border(idx) && seen.insert(oid) {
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
    let _ = db.stage2_rerank_dual(pool, &all_ids, &zero, 0.0, &zero, 0.0);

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
            for v in pos_vecs {
                for d in 0..PCA_DIMS { mp[d] += v[d]; }
            }
            for v in neg_vecs {
                for d in 0..PCA_DIMS { mn[d] += v[d]; }
            }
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

/// Typical L2 norm `||W v_fg||_2` on feedback objects (clamped around global isotropic expectation)
/// so whitened unit-vector classifiers `(w, b)` map cleanly into linear `v_fg` Stage-1 dot products.
pub fn typical_whitened_fg_norm(db: &CfObj, sample_ids: &[usize]) -> f32 {
    let eig = db.eig_fg();
    let ridge = WHITEN_SQRT_RIDGE as f64;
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
                .map(|(&vi, &ei)| vi * vi / (ei + WHITEN_SQRT_RIDGE))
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
pub fn combine_linear_with_whitened(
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
        out[d] = base_scale * q_base[d] + (w_white[d] * inv_r) / (eig_fg[d] + WHITEN_SQRT_RIDGE).sqrt();
    }
    (out, base_bias + b_extra)
}

/// Semi-supervised L2-regularized logistic regression in whitened `PCA-512` foreground space.
///
/// Trains against explicit `-No` examples (weight `w_neg`) plus unlabeled local & city-wide background
/// examples `bg` (weight `w_bg`) via Nesterov accelerated gradient descent (120 steps, ~0.4 ms, zero crates).
pub fn fit_semi_logreg(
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
            for d in 0..PCA_DIMS { gw[d] += err * x[d]; }
        }
        if cn > 0.0 {
            for x in neg {
                let err = cn * sigmoid(dot_512(&yw, x) + yb);
                gb += err;
                for d in 0..PCA_DIMS { gw[d] += err * x[d]; }
            }
        }
        if cb > 0.0 {
            for x in bg {
                let err = cb * sigmoid(dot_512(&yw, x) + yb);
                gb += err;
                for d in 0..PCA_DIMS { gw[d] += err * x[d]; }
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

#[inline]
pub(crate) fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x.clamp(-20.0, 20.0)).exp())
}

pub(crate) fn dot_512(a: &[f32; PCA_DIMS], b: &[f32; PCA_DIMS]) -> f32 {
    let mut s = 0.0f32;
    for d in 0..PCA_DIMS {
        s += a[d] * b[d];
    }
    s
}

pub(crate) fn l2_normalize_512(v: &mut [f32; PCA_DIMS]) {
    let n = v.iter().map(|&x| x * x).sum::<f32>().sqrt() + 1e-12;
    for x in v.iter_mut() {
        *x /= n;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fit_whitened_logreg(pos: &[[f32; PCA_DIMS]], neg: &[[f32; PCA_DIMS]], reg: f32) -> ([f32; PCA_DIMS], f32) {
        fit_semi_logreg(pos, neg, &[], reg, 1.0, 0.0)
    }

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
        let red_sun = mk(0.92, 0.25, 0.25);
        let red_shadow = mk(0.92, 0.25, -0.25);
        let black_sun = mk(0.92, -0.25, 0.25);
        let black_shadow = mk(0.92, -0.25, -0.25);
        let neutral_car = mk(1.0, 0.0, 0.0);

        let (w, b) = fit_whitened_logreg(&[red_sun, red_shadow], &[black_shadow], 0.015);
        let s_red_sun = dot_512(&w, &red_sun) + b;
        let s_red_sh = dot_512(&w, &red_shadow) + b;
        let s_blk_sun = dot_512(&w, &black_sun) + b;
        let s_blk_sh = dot_512(&w, &black_shadow) + b;
        let s_neutral = dot_512(&w, &neutral_car) + b;

        assert!(s_red_sun > 1.5, "red sun should be strongly positive, got {s_red_sun}");
        assert!(s_red_sh > 1.0, "red shadow should stay positive, got {s_red_sh}");
        assert!(s_blk_sun < -0.5, "black sun should be negative, got {s_blk_sun}");
        assert!(s_blk_sh < -1.5, "black shadow should be strongly negative, got {s_blk_sh}");
        assert!(s_neutral.abs() < 0.8, "shared car axis should cancel out, got {s_neutral}");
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
            u[d] = v[d] / (eig[d] + WHITEN_SQRT_RIDGE).sqrt();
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
}
