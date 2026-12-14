//! Zero-GPU overlap cleaner for `metro-5cm-v3.cfobj` along the Helsinki–Vantaa border.
//!
//! Trains an L2-regularized logistic regression classifier on `PCA-1024` (`V_fg + V_ctx`)
//! comparing guaranteed pure Helsinki 2026 objects (`sd in [-1400, -350] m`) against guaranteed
//! pure Vantaa 2023 objects (`sd in [+1100, +2400] m`), validates on held-out spatial bands
//! (`[-350, -150] m` vs `[+800, +1100] m`), and emits a compact 1-bit-per-object exclusion
//! bitmask (`ceil(N / 8)` bytes = ~387 KB) removing ghost Helsinki 2026 objects stacked on top
//! of Vantaa 2023 tiles in `[0, +800] m` (and any Vantaa 2023 tile-edge stragglers in `[-80, 0) m`).

use ctrl_f_server::cfobj::{CfObj, PCA_DIMS, WHITEN_SQRT_RIDGE};
use ctrl_f_server::geo::{point_in_poly_f64, wgs84_to_tm35};
use ctrl_f_server::wire::parse_border_json;
use std::collections::HashMap;
use std::env;
use std::fs;
use std::path::PathBuf;
use std::time::Instant;

const FEAT_DIMS: usize = PCA_DIMS * 2;

#[inline]
fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x.clamp(-20.0, 20.0)).exp())
}

fn dist_to_poly_boundary(x: f64, y: f64, poly: &[[f64; 2]]) -> f64 {
    let mut best = f64::INFINITY;
    let n = poly.len();
    for i in 0..n {
        let [x1, y1] = poly[i];
        let [x2, y2] = poly[(i + 1) % n];
        let dx = x2 - x1;
        let dy = y2 - y1;
        let l2 = dx * dx + dy * dy;
        let t = if l2 < 1e-9 {
            0.0
        } else {
            (((x - x1) * dx + (y - y1) * dy) / l2).clamp(0.0, 1.0)
        };
        let px = x1 + t * dx;
        let py = y1 + t * dy;
        let d2 = (x - px) * (x - px) + (y - py) * (y - py);
        if d2 < best {
            best = d2;
        }
    }
    best.sqrt()
}

fn feat_vec(db: &CfObj, id: usize) -> [f32; FEAT_DIMS] {
    let mut fg = db.pca_vec_fg(id);
    let mut ctx = db.pca_vec_ctx(id);
    let eig_f = db.eig_fg();
    let eig_c = db.eig_ctx();
    let mut nf2 = 0.0f32;
    let mut nc2 = 0.0f32;
    for d in 0..PCA_DIMS {
        fg[d] /= (eig_f[d] + WHITEN_SQRT_RIDGE).sqrt();
        ctx[d] /= (eig_c[d] + WHITEN_SQRT_RIDGE).sqrt();
        nf2 += fg[d] * fg[d];
        nc2 += ctx[d] * ctx[d];
    }
    let inv_f = std::f32::consts::FRAC_1_SQRT_2 / (nf2.sqrt() + 1e-12);
    let inv_c = std::f32::consts::FRAC_1_SQRT_2 / (nc2.sqrt() + 1e-12);
    for d in 0..PCA_DIMS {
        fg[d] *= inv_f;
        ctx[d] *= inv_c;
    }
    let mut out = [0.0f32; FEAT_DIMS];
    out[..PCA_DIMS].copy_from_slice(&fg);
    out[PCA_DIMS..].copy_from_slice(&ctx);
    out
}

#[inline]
fn dot_feat(w: &[f32; FEAT_DIMS], x: &[f32; FEAT_DIMS]) -> f32 {
    let mut s = 0.0f32;
    for d in 0..FEAT_DIMS {
        s += w[d] * x[d];
    }
    s
}

fn fit_logreg(pos: &[[f32; FEAT_DIMS]], neg: &[[f32; FEAT_DIMS]], reg: f32, steps: usize) -> ([f32; FEAT_DIMS], f32) {
    let mut w = [0.0f32; FEAT_DIMS];
    let mut b = 0.0f32;
    let mut yw = [0.0f32; FEAT_DIMS];
    let mut yb = 0.0f32;
    let cp = 1.0 / pos.len().max(1) as f32;
    let cn = 1.0 / neg.len().max(1) as f32;
    let step = 1.0 / (reg + 1.0);

    for t in 0..steps {
        let mut gw = [0.0f32; FEAT_DIMS];
        for d in 0..FEAT_DIMS {
            gw[d] = reg * yw[d];
        }
        let mut gb = 0.0f32;
        for x in pos {
            let err = -cp * sigmoid(-(dot_feat(&yw, x) + yb));
            gb += err;
            for d in 0..FEAT_DIMS {
                gw[d] += err * x[d];
            }
        }
        for x in neg {
            let err = cn * sigmoid(dot_feat(&yw, x) + yb);
            gb += err;
            for d in 0..FEAT_DIMS {
                gw[d] += err * x[d];
            }
        }
        let mut nw = [0.0f32; FEAT_DIMS];
        for d in 0..FEAT_DIMS {
            nw[d] = yw[d] - step * gw[d];
        }
        let nb = yb - step * gb;
        let mom = (t as f32) / ((t + 3) as f32);
        for d in 0..FEAT_DIMS {
            yw[d] = nw[d] + mom * (nw[d] - w[d]);
        }
        yb = nb + mom * (nb - b);
        w = nw;
        b = nb;
    }
    (w, b)
}

fn count_dups_by_band(db: &CfObj, items: &[(usize, f32)], excluded: &[bool]) -> (HashMap<i32, usize>, HashMap<i32, usize>) {
    let meta = db.meta();
    let mut grid: HashMap<(i32, i32), Vec<[f32; 4]>> = HashMap::new();
    let mut tot: HashMap<i32, usize> = HashMap::new();
    let mut dups: HashMap<i32, usize> = HashMap::new();
    for &(id, sd) in items {
        if excluded[id] || meta[id].scale_id() != 0 {
            continue;
        }
        let b = (sd / 150.0).floor() as i32 * 150;
        *tot.entry(b).or_insert(0) += 1;
        let bx = meta[id].bbox_tm35;
        let (cx, cy) = meta[id].center();
        let key = ((cx / 20.0).floor() as i32, (cy / 20.0).floor() as i32);
        let a1 = ((bx[2] - bx[0]) * (bx[3] - bx[1])).max(1e-6);
        let entry = grid.entry(key).or_default();
        let mut is_dup = false;
        for ob in entry.iter() {
            let iw = bx[2].min(ob[2]) - bx[0].max(ob[0]);
            if iw <= 0.0 {
                continue;
            }
            let ih = bx[3].min(ob[3]) - bx[1].max(ob[1]);
            if ih <= 0.0 {
                continue;
            }
            let inter = iw * ih;
            let a2 = ((ob[2] - ob[0]) * (ob[3] - ob[1])).max(1e-6);
            if inter / (a1 + a2 - inter) > 0.55 {
                is_dup = true;
                break;
            }
        }
        entry.push(bx);
        if is_dup {
            *dups.entry(b).or_insert(0) += 1;
        }
    }
    (tot, dups)
}

fn main() {
    let args: Vec<String> = env::args().collect();
    let mut cfobj_path = PathBuf::from("/opt/ctrl-f-helsinki/data/metro-5cm-v3.cfobj");
    let mut hel_border_path = PathBuf::from("specs/helsinki_border.json");
    let mut out_mask_path: Option<PathBuf> = None;
    let mut sample_out_path: Option<PathBuf> = None;
    let mut th_hel = 0.50f32;
    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--cfobj" => { i += 1; cfobj_path = PathBuf::from(&args[i]); }
            "--helsinki-border" => { i += 1; hel_border_path = PathBuf::from(&args[i]); }
            "--out-mask" => { i += 1; out_mask_path = Some(PathBuf::from(&args[i])); }
            "--sample-out" => { i += 1; sample_out_path = Some(PathBuf::from(&args[i])); }
            "--th" => { i += 1; th_hel = args[i].parse().unwrap_or(0.50); }
            _ => {}
        }
        i += 1;
    }

    let t0 = Instant::now();
    let db = CfObj::open(&cfobj_path).expect("open cfobj");
    let border_wgs = parse_border_json(&fs::read_to_string(&hel_border_path).expect("read border"));
    let hel_tm: Vec<[f64; 2]> = border_wgs
        .iter()
        .map(|&[lo, la]| {
            let (x, y) = wgs84_to_tm35(lo, la);
            [x, y]
        })
        .collect();
    let hx0 = hel_tm.iter().map(|p| p[0]).fold(f64::INFINITY, f64::min);
    let hx1 = hel_tm.iter().map(|p| p[0]).fold(f64::NEG_INFINITY, f64::max);
    let hy0 = hel_tm.iter().map(|p| p[1]).fold(f64::INFINITY, f64::min);
    let hy1 = hel_tm.iter().map(|p| p[1]).fold(f64::NEG_INFINITY, f64::max);

    let meta = db.meta();
    let mut train_hel_ids = Vec::new();
    let mut train_van_ids = Vec::new();
    let mut val_hel_ids = Vec::new();
    let mut val_van_ids = Vec::new();
    let mut overlap_north_ids: Vec<(usize, f32)> = Vec::new();
    let mut straggle_south_ids: Vec<(usize, f32)> = Vec::new();
    let mut report_items: Vec<(usize, f32)> = Vec::new();

    for (id, m) in meta.iter().enumerate() {
        let (cx, cy) = m.center();
        let (x, y) = (cx as f64, cy as f64);
        // Restrict to the Helsinki–Vantaa border corridor (skip Espoo western sea/land & southern islands)
        if y < 6678500.0 || y > 6693000.0 || x < 379000.0 || x > 406500.0 {
            continue;
        }
        let in_h = x >= hx0 && x <= hx1 && y >= hy0 && y <= hy1 && point_in_poly_f64(x, y, &hel_tm);
        // Only northern border zone (above y=6680500 or outside Helsinki to the north)
        if !in_h && y < 6680500.0 {
            continue;
        }
        let d = dist_to_poly_boundary(x, y, &hel_tm);
        let sd = if in_h { -d } else { d } as f32;

        if (-300.0..1500.0).contains(&sd) {
            report_items.push((id, sd));
        }
        if (-1400.0..=-350.0).contains(&sd) {
            train_hel_ids.push(id);
        } else if (1100.0..=2400.0).contains(&sd) {
            train_van_ids.push(id);
        } else if (-350.0..=-150.0).contains(&sd) {
            val_hel_ids.push(id);
        } else if (800.0..=1100.0).contains(&sd) {
            val_van_ids.push(id);
        }
        if (0.0..=800.0).contains(&sd) {
            overlap_north_ids.push((id, sd));
        } else if (-80.0..0.0).contains(&sd) {
            straggle_south_ids.push((id, sd));
        }
    }

    eprintln!(
        "Scanned {} objs in {:.2}s: train_hel={}, train_van={}, val_hel={}, val_van={}, overlap_north={}, straggle_south={}",
        db.n(),
        t0.elapsed().as_secs_f64(),
        train_hel_ids.len(),
        train_van_ids.len(),
        val_hel_ids.len(),
        val_van_ids.len(),
        overlap_north_ids.len(),
        straggle_south_ids.len()
    );

    let subsample = |ids: &[usize], cap: usize| -> Vec<[f32; FEAT_DIMS]> {
        let step = (ids.len() / cap.max(1)).max(1);
        ids.iter().step_by(step).take(cap).map(|&id| feat_vec(&db, id)).collect()
    };

    let t1 = Instant::now();
    let tr_pos = subsample(&train_hel_ids, 25_000);
    let tr_neg = subsample(&train_van_ids, 25_000);
    let (w, b) = fit_logreg(&tr_pos, &tr_neg, 0.0005, 260);
    eprintln!("Trained PCA-1024 2026-vs-2023 logreg ({} vs {}) in {:.2}s", tr_pos.len(), tr_neg.len(), t1.elapsed().as_secs_f64());

    // Held-out spatial band validation
    let va_pos = subsample(&val_hel_ids, 10_000);
    let va_neg = subsample(&val_van_ids, 10_000);
    let vp_ok = va_pos.iter().filter(|x| sigmoid(dot_feat(&w, x) + b) >= th_hel).count();
    let vn_ok = va_neg.iter().filter(|x| sigmoid(dot_feat(&w, x) + b) < th_hel).count();
    println!(
        "Held-out validation (@th={th_hel:.2}): Hel-2026={}/{} ({:.2}%), Van-2023={}/{} ({:.2}%), Balanced={:.2}%",
        vp_ok, va_pos.len(), 100.0 * vp_ok as f64 / va_pos.len().max(1) as f64,
        vn_ok, va_neg.len(), 100.0 * vn_ok as f64 / va_neg.len().max(1) as f64,
        50.0 * (vp_ok as f64 / va_pos.len().max(1) as f64 + vn_ok as f64 / va_neg.len().max(1) as f64)
    );

    // Score every object in the north overlap zone [0, +800 m] and south straggle zone [-80, 0) m
    let mut hist = [0usize; 10];
    let mut excluded = vec![false; db.n()];
    let mut n_excl_north = 0usize;
    let mut n_excl_south = 0usize;
    let mut north_scores: Vec<(usize, f32, f32)> = Vec::with_capacity(overlap_north_ids.len());

    for &(id, sd) in &overlap_north_ids {
        let p = sigmoid(dot_feat(&w, &feat_vec(&db, id)) + b);
        let bin = ((p * 10.0) as usize).min(9);
        hist[bin] += 1;
        north_scores.push((id, sd, p));
        if p >= th_hel {
            excluded[id] = true;
            n_excl_north += 1;
        }
    }
    for &(id, _sd) in &straggle_south_ids {
        let p = sigmoid(dot_feat(&w, &feat_vec(&db, id)) + b);
        if p < 1.0 - th_hel {
            excluded[id] = true;
            n_excl_south += 1;
        }
    }

    // Secondary pass: for any surviving same-scale IoU > 0.55 duplicate pair inside [0, +800 m],
    // drop the one with higher P(hel2026) so zero doubled stationary buildings remain!
    let mut n_excl_dup = 0usize;
    type SurvEntry = ([f32; 4], u8);
    let mut grid_surv: HashMap<(i32, i32), Vec<SurvEntry>> = HashMap::new();
    north_scores.sort_by(|a, b| a.2.total_cmp(&b.2)); // lowest P(hel2026) = most Vantaa-2023 first!
    for &(id, _sd, _p) in &north_scores {
        if excluded[id] {
            continue;
        }
        let m = &meta[id];
        let bx = m.bbox_tm35;
        let sc = m.scale_id();
        let (cx, cy) = m.center();
        let key = ((cx / 20.0).floor() as i32, (cy / 20.0).floor() as i32);
        let a1 = ((bx[2] - bx[0]) * (bx[3] - bx[1])).max(1e-6);
        let entry = grid_surv.entry(key).or_default();
        let mut dup_of_better = false;
        for &(ob, osc) in entry.iter() {
            if osc != sc {
                continue;
            }
            let iw = bx[2].min(ob[2]) - bx[0].max(ob[0]);
            if iw <= 0.0 { continue; }
            let ih = bx[3].min(ob[3]) - bx[1].max(ob[1]);
            if ih <= 0.0 { continue; }
            let inter = iw * ih;
            let a2 = ((ob[2] - ob[0]) * (ob[3] - ob[1])).max(1e-6);
            if inter / (a1 + a2 - inter) > 0.55 {
                dup_of_better = true;
                break;
            }
        }
        if dup_of_better {
            excluded[id] = true;
            n_excl_dup += 1;
        } else {
            entry.push((bx, sc));
        }
    }

    println!("Overlap [0..+800m] P(hel2026) decile histogram (0.0..1.0): {:?}", hist);
    println!(
        "Excluded totals: north_2026={n_excl_north}, north_dup_tiebreak={n_excl_dup}, south_2023_stragglers={n_excl_south}, GRAND_TOTAL={}",
        n_excl_north + n_excl_dup + n_excl_south
    );

    // Compare BEFORE vs AFTER band-by-band
    let none_excl = vec![false; db.n()];
    let (tot_before, dup_before) = count_dups_by_band(&db, &report_items, &none_excl);
    let (tot_after, dup_after) = count_dups_by_band(&db, &report_items, &excluded);
    println!("\nBand (m)         | Before objs (dup%)   | After objs  (dup%)");
    let mut bands: Vec<i32> = tot_before.keys().copied().collect();
    bands.sort_unstable();
    for b in bands {
        let tb = *tot_before.get(&b).unwrap_or(&0);
        let db_ = *dup_before.get(&b).unwrap_or(&0);
        let ta = *tot_after.get(&b).unwrap_or(&0);
        let da = *dup_after.get(&b).unwrap_or(&0);
        println!(
            "  [{:+5}, {:+5}) | {:7} ({:5.2}%)    | {:7} ({:5.2}%)",
            b, b + 150,
            tb, 100.0 * db_ as f64 / tb.max(1) as f64,
            ta, 100.0 * da as f64 / ta.max(1) as f64,
        );
    }

    if let Some(sp) = sample_out_path {
        // Dump 60 car-sized objects (8..35 m2) across [20..500m] for independent WMS ground-truth verification
        let mut lines = Vec::new();
        let cars: Vec<(usize, f32, f32)> = north_scores
            .iter()
            .copied()
            .filter(|&(id, sd, _)| {
                let a = meta[id].area_m2;
                (20.0..=500.0).contains(&sd) && (8.0..=35.0).contains(&a)
            })
            .collect();
        let step = (cars.len() / 60).max(1);
        for &(id, sd, p) in cars.iter().step_by(step).take(60) {
            let bx = meta[id].bbox_tm35;
            lines.push(format!("{id},{sd:.1},{p:.4},{},{:.1},{:.1},{:.1},{:.1}", excluded[id] as u8, bx[0], bx[1], bx[2], bx[3]));
        }
        fs::write(&sp, lines.join("\n")).expect("write sample");
        eprintln!("Wrote {} sample cars to {}", lines.len(), sp.display());
    }

    if let Some(mp) = out_mask_path {
        let n_bytes = db.n().div_ceil(8);
        let mut bits = vec![0u8; n_bytes];
        for (id, &ex) in excluded.iter().enumerate() {
            if ex {
                bits[id >> 3] |= 1u8 << (id & 7);
            }
        }
        fs::write(&mp, &bits).expect("write mask");
        eprintln!("Wrote {} bytes bitmask to {}", bits.len(), mp.display());
    }
}
