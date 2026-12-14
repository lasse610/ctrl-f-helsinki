//! Stratified 40x40 m ETRS-TM35FIN Area-Frame Sampler for design-unbiased vehicle counting.
//!
//! Scans 100% of objects in a `.cfobj` v3 index (zero 5,000-candidate truncation), partitions
//! every 40x40 m cell intersecting the city border polygon into 4 exhaustive density strata
//! (`H0: 0`, `H1: 1..=2`, `H2: 3..=8`, `H3: 9+` predicted `"car"` objects at Stage-1 `P >= 0.50`),
//! records exact population counts `N_h` and city-wide model totals `T_model_h`, and draws a
//! deterministic uniform without-replacement stratified random sample (SRS) of cells with
//! exact Stage-2 PCA-512 scores for all SAM2 objects inside each sampled cell (+10 m margin).
//!
//! Usage:
//!   area_frame_sample \
//!     --cfobj /opt/ctrl-f-helsinki/data/metro-5cm-v3.cfobj \
//!     --text  /opt/ctrl-f-helsinki/data/siglip2-text.cftxt \
//!     --tiles /opt/ctrl-f-helsinki/data/metro-5cm.cftil \
//!     --border /opt/ctrl-f-helsinki/specs/metro_5cm_border.json \
//!     --helsinki-border /opt/ctrl-f-helsinki/specs/helsinki_border.json \
//!     --out /tmp/area_frame_manifest.json

use ctrl_f_server::cfobj::{CfObj, FULL_DIMS, POLY_PTS, Stage1Filter};
use ctrl_f_server::cftxt::Siglip2Text;
use ctrl_f_server::count::XorShift64;
use ctrl_f_server::engine::QueryEngine;
use ctrl_f_server::geo::{tm35_to_wgs84, wgs84_to_tm35};
use ctrl_f_server::media::TileArchive;
use ctrl_f_server::pool::ThreadPool;
use ctrl_f_server::wire;
use std::collections::HashMap;
use std::env;
use std::f64::consts::PI;
use std::fmt::Write as FmtWrite;
use std::fs;
use std::path::PathBuf;
use std::thread;
use std::time::Instant;

const CELL_M: f64 = 40.0;
const MARGIN_M: f32 = 10.0;
const SEED: u64 = 2026_1214;
const RESERVE_PER_STRATUM: usize = 30;
const PRIMARY_PLAN: [usize; 4] = [12, 14, 16, 18]; // H0, H1, H2, H3 = 60 primary cells

const QUERIES: [(&str, &str, f32); 6] = [
    ("car", "car", 0.30),
    ("red", "bright red car", 0.30),
    ("white", "white car", 0.50),
    ("black", "black car", 0.50),
    ("blue", "blue car", 0.50),
    ("van", "delivery van", 0.50),
];

fn point_in_poly(x: f64, y: f64, poly: &[[f64; 2]]) -> bool {
    let n = poly.len();
    if n < 3 { return false; }
    let mut inside = false;
    let mut j = n - 1;
    for i in 0..n {
        let (xi, yi) = (poly[i][0], poly[i][1]);
        let (xj, yj) = (poly[j][0], poly[j][1]);
        if ((yi > y) != (yj > y)) && (x < (xj - xi) * (y - yi) / (yj - yi + 1e-18) + xi) {
            inside = !inside;
        }
        j = i;
    }
    inside
}

#[allow(clippy::too_many_arguments)]
fn seg_intersects_box(ax: f64, ay: f64, bx: f64, by: f64, x0: f64, y0: f64, x1: f64, y1: f64) -> bool {
    // Liang-Barsky line-box clipping
    let dx = bx - ax;
    let dy = by - ay;
    let mut t0 = 0.0f64;
    let mut t1 = 1.0f64;
    for (p, q) in [(-dx, ax - x0), (dx, x1 - ax), (-dy, ay - y0), (dy, y1 - ay)] {
        if p.abs() < 1e-15 {
            if q < 0.0 { return false; }
        } else {
            let r = q / p;
            if p < 0.0 {
                if r > t1 { return false; }
                if r > t0 { t0 = r; }
            } else {
                if r < t0 { return false; }
                if r < t1 { t1 = r; }
            }
        }
    }
    t0 <= t1
}

fn cell_intersects_poly(x0: f64, y0: f64, x1: f64, y1: f64, poly: &[[f64; 2]]) -> (bool, bool) {
    let corners = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)];
    let mut n_in = 0usize;
    for &(cx, cy) in &corners {
        if point_in_poly(cx, cy, poly) {
            n_in += 1;
        }
    }
    if n_in == 4 {
        // Check if polygon edge dips inside the cell (concave notch)
        let n = poly.len();
        let mut edge_hits = false;
        for i in 0..n {
            let a = poly[i];
            let b = poly[(i + 1) % n];
            if seg_intersects_box(a[0], a[1], b[0], b[1], x0, y0, x1, y1) {
                edge_hits = true;
                break;
            }
        }
        return (true, edge_hits);
    }
    if n_in > 0 || point_in_poly(0.5 * (x0 + x1), 0.5 * (y0 + y1), poly) {
        return (true, true);
    }
    let n = poly.len();
    for i in 0..n {
        let a = poly[i];
        let b = poly[(i + 1) % n];
        if seg_intersects_box(a[0], a[1], b[0], b[1], x0, y0, x1, y1) {
            return (true, true);
        }
    }
    (false, false)
}

fn min_dist_to_poly_edges(x: f64, y: f64, poly: &[[f64; 2]]) -> f64 {
    let n = poly.len();
    let mut best = f64::INFINITY;
    for i in 0..n {
        let (ax, ay) = (poly[i][0], poly[i][1]);
        let (bx, by) = (poly[(i + 1) % n][0], poly[(i + 1) % n][1]);
        let dx = bx - ax;
        let dy = by - ay;
        let l2 = dx * dx + dy * dy;
        let t = if l2 > 1e-12 { (((x - ax) * dx + (y - ay) * dy) / l2).clamp(0.0, 1.0) } else { 0.0 };
        let px = ax + t * dx;
        let py = ay + t * dy;
        let d = ((x - px) * (x - px) + (y - py) * (y - py)).sqrt();
        if d < best { best = d; }
    }
    best
}

fn wgs84_to_tile(lon: f64, lat: f64, z: u32) -> (u32, u32) {
    let n = (1u64 << z) as f64;
    let tx = ((lon + 180.0) / 360.0 * n).floor().max(0.0) as u32;
    let lr = lat.to_radians();
    let ty = ((1.0 - (lr.tan() + 1.0 / lr.cos()).ln() / PI) * 0.5 * n).floor().max(0.0) as u32;
    (tx, ty)
}

#[inline]
fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x.clamp(-20.0, 20.0)).exp())
}

fn main() {
    let t0 = Instant::now();
    let args: Vec<String> = env::args().collect();
    let mut cfobj_path = PathBuf::new();
    let mut text_path = PathBuf::new();
    let mut tiles_path: Option<PathBuf> = None;
    let mut border_path = PathBuf::new();
    let mut hel_border_path: Option<PathBuf> = None;
    let mut qcache_path: Option<PathBuf> = None;
    let mut out_path = PathBuf::from("area_frame_manifest.json");

    let mut i = 1;
    while i < args.len() {
        let next = |idx: &mut usize| -> String {
            *idx += 1;
            args.get(*idx).cloned().expect("missing flag value")
        };
        match args[i].as_str() {
            "--cfobj" => cfobj_path = PathBuf::from(next(&mut i)),
            "--text" => text_path = PathBuf::from(next(&mut i)),
            "--tiles" => tiles_path = Some(PathBuf::from(next(&mut i))),
            "--border" => border_path = PathBuf::from(next(&mut i)),
            "--helsinki-border" => hel_border_path = Some(PathBuf::from(next(&mut i))),
            "--query-cache" => qcache_path = Some(PathBuf::from(next(&mut i))),
            "--out" => out_path = PathBuf::from(next(&mut i)),
            other => panic!("Unknown arg: {other}"),
        }
        i += 1;
    }

    let n_threads = thread::available_parallelism().map(|n| n.get()).unwrap_or(2);
    let pool = ThreadPool::new(n_threads);
    let db = CfObj::open(&cfobj_path).expect("open cfobj");
    let text = Siglip2Text::open(&text_path).expect("open cftxt");
    let tiles = tiles_path.as_ref().map(|p| TileArchive::open(p).expect("open cftil"));

    let border_wgs = wire::parse_border_json(&fs::read_to_string(&border_path).expect("read border"));
    let border_tm35: Vec<[f64; 2]> = border_wgs.iter().map(|&[lo, la]| {
        let (x, y) = wgs84_to_tm35(lo, la);
        [x, y]
    }).collect();
    let hel_tm35: Option<Vec<[f64; 2]>> = hel_border_path.as_ref().and_then(|p| fs::read_to_string(p).ok()).map(|s| {
        wire::parse_border_json(&s).into_iter().map(|[lo, la]| {
            let (x, y) = wgs84_to_tm35(lo, la);
            [x, y]
        }).collect()
    });

    // Build QueryEngine purely to reuse identical AERIAL_TEMPLATES text encoding + in_border mask.
    let engine = QueryEngine::new(
        CfObj::open(&cfobj_path).expect("reopen cfobj"),
        2026,
        text,
        ThreadPool::new(n_threads),
        Some(&border_wgs),
    );
    if let Some(qp) = &qcache_path {
        let n_q = engine.load_query_cache(qp);
        eprintln!("Loaded {n_q} cached query embeddings");
    }

    // 1. Compute exact in-border mask for all objects in db.
    let meta = db.meta();
    let mut b_min_x = f64::INFINITY; let mut b_max_x = f64::NEG_INFINITY;
    let mut b_min_y = f64::INFINITY; let mut b_max_y = f64::NEG_INFINITY;
    for &[x, y] in &border_tm35 {
        b_min_x = b_min_x.min(x); b_max_x = b_max_x.max(x);
        b_min_y = b_min_y.min(y); b_max_y = b_max_y.max(y);
    }
    let mut in_border = vec![false; db.n()];
    let mut n_in_border = 0usize;
    for (idx, m) in meta.iter().enumerate() {
        let (cx, cy) = m.center();
        let (x, y) = (cx as f64, cy as f64);
        if x >= b_min_x && x <= b_max_x && y >= b_min_y && y <= b_max_y && point_in_poly(x, y, &border_tm35) {
            in_border[idx] = true;
            n_in_border += 1;
        }
    }
    eprintln!("Objects in border: {n_in_border} / {} ({:.0} ms)", db.n(), t0.elapsed().as_secs_f64() * 1000.0);

    // 2. Build exhaustive 40x40 m grid frame U covering metro_5cm_border.json.
    let gx0 = (b_min_x / CELL_M).floor() as i32;
    let gx1 = (b_max_x / CELL_M).floor() as i32;
    let gy0 = (b_min_y / CELL_M).floor() as i32;
    let gy1 = (b_max_y / CELL_M).floor() as i32;

    let mut frame_cells: Vec<(i32, i32, bool)> = Vec::with_capacity(400_000);
    let mut cell_to_idx: HashMap<(i32, i32), usize> = HashMap::with_capacity(400_000);
    for gy in gy0..=gy1 {
        let y0 = gy as f64 * CELL_M;
        let y1 = y0 + CELL_M;
        for gx in gx0..=gx1 {
            let x0 = gx as f64 * CELL_M;
            let x1 = x0 + CELL_M;
            let (hits, is_border) = cell_intersects_poly(x0, y0, x1, y1, &border_tm35);
            if hits {
                let idx = frame_cells.len();
                frame_cells.push((gx, gy, is_border));
                cell_to_idx.insert((gx, gy), idx);
            }
        }
    }
    let n_cells = frame_cells.len();
    eprintln!("Frame U: {n_cells} 40x40 m cells ({:.1} km² bounding cells, {:.0} ms)",
        n_cells as f64 * CELL_M * CELL_M / 1e6, t0.elapsed().as_secs_f64() * 1000.0);

    // 3. Full-city Stage-1 SQ4 scans (zero 5,000 cap!) for all 6 queries.
    let filter = Stage1Filter {
        in_border: &in_border,
        min_area: 0.0,
        max_area: f32::INFINITY,
        exclude: &[],
    };
    let ls = db.hdr.logit_scale;
    let lb = db.hdr.logit_bias;

    let mut q_vecs: Vec<[f32; FULL_DIMS]> = Vec::new();
    let mut q_fg_proj: Vec<([f32; 512], f32)> = Vec::new();
    let mut q_ctx_proj: Vec<([f32; 512], f32)> = Vec::new();

    // Per-cell exact Stage-1 counts: [car_50, car_30, red_50, red_30, white_50, black_50, blue_50, van_50]
    let metric_names = ["car_50", "car_30", "red_50", "red_30", "white_50", "black_50", "blue_50", "van_50"];
    let mut cell_counts: Vec<[u16; 8]> = vec![[0u16; 8]; n_cells];
    let mut s1_car_map: HashMap<u32, f32> = HashMap::new();
    let mut s1_red_map: HashMap<u32, f32> = HashMap::new();

    for (qi, &(key, phrase, min_p)) in QUERIES.iter().enumerate() {
        let tv = engine.embed_text(phrase);
        let (qf, bf) = CfObj::project_query(&tv, db.mu_fg(), db.proj_fg());
        let (qc, bc) = CfObj::project_query(&tv, db.mu_ctx(), db.proj_ctx());
        let hits = db.stage1_sq4_above_prob(&pool, false, &qf, ls, ls * bf + lb, min_p, &filter);
        let mut n50 = 0usize;
        for &(id, p) in &hits {
            let (cx, cy) = meta[id as usize].center();
            let gx = (cx as f64 / CELL_M).floor() as i32;
            let gy = (cy as f64 / CELL_M).floor() as i32;
            let Some(&cidx) = cell_to_idx.get(&(gx, gy)) else { continue; };
            match qi {
                0 => {
                    cell_counts[cidx][1] = cell_counts[cidx][1].saturating_add(1);
                    if p >= 0.50 {
                        cell_counts[cidx][0] = cell_counts[cidx][0].saturating_add(1);
                        n50 += 1;
                    }
                    s1_car_map.insert(id, p);
                }
                1 => {
                    cell_counts[cidx][3] = cell_counts[cidx][3].saturating_add(1);
                    if p >= 0.50 {
                        cell_counts[cidx][2] = cell_counts[cidx][2].saturating_add(1);
                        n50 += 1;
                    }
                    s1_red_map.insert(id, p);
                }
                2 => { cell_counts[cidx][4] = cell_counts[cidx][4].saturating_add(1); n50 += 1; }
                3 => { cell_counts[cidx][5] = cell_counts[cidx][5].saturating_add(1); n50 += 1; }
                4 => { cell_counts[cidx][6] = cell_counts[cidx][6].saturating_add(1); n50 += 1; }
                5 => { cell_counts[cidx][7] = cell_counts[cidx][7].saturating_add(1); n50 += 1; }
                _ => {}
            }
        }
        eprintln!("  Query {:5} ({:?}): >=0.50 = {:6}, >={:.2} = {:6}", key, phrase, n50, min_p, hits.len());
        q_vecs.push(tv);
        q_fg_proj.push((qf, bf));
        q_ctx_proj.push((qc, bc));
    }

    // 4. Partition frame U into 4 exhaustive strata by exact Stage-1 car_50 count.
    let mut strata_cells: [Vec<usize>; 4] = [Vec::new(), Vec::new(), Vec::new(), Vec::new()];
    let mut strata_model_totals: [[u64; 8]; 4] = [[0u64; 8]; 4];
    for (cidx, cnts) in cell_counts.iter().enumerate() {
        let c50 = cnts[0];
        let h = match c50 {
            0 => 0,
            1..=2 => 1,
            3..=8 => 2,
            _ => 3,
        };
        strata_cells[h].push(cidx);
        for (dst, &val) in strata_model_totals[h].iter_mut().zip(cnts.iter()) {
            *dst += val as u64;
        }
    }
    let stratum_names = ["H0", "H1", "H2", "H3"];
    let stratum_labels = ["0 predicted cars", "1–2 predicted cars", "3–8 predicted cars", "9+ predicted cars"];
    for h in 0..4 {
        eprintln!(
            "  Stratum {} ({:18}): N_h = {:6} | car_50 = {:6} | red_50 = {:5}",
            stratum_names[h], stratum_labels[h], strata_cells[h].len(),
            strata_model_totals[h][0], strata_model_totals[h][2]
        );
    }

    // 5. Deterministic uniform SRS without replacement in each stratum.
    let mut rng = XorShift64::from_seed(SEED);
    let mut sampled: [Vec<usize>; 4] = [Vec::new(), Vec::new(), Vec::new(), Vec::new()];
    for h in 0..4 {
        let mut pool_h = strata_cells[h].clone();
        let take = RESERVE_PER_STRATUM.min(pool_h.len());
        // Partial Fisher-Yates (exact uniform SRS without replacement)
        for k in 0..take {
            let rem = pool_h.len() - k;
            let j = k + (rng.next_u64() as usize % rem);
            pool_h.swap(k, j);
        }
        pool_h.truncate(take);
        sampled[h] = pool_h;
    }

    // Assign balanced round-robin primary order (0..59) so ANY prefix is an unbiased SRS per stratum!
    let mut primary_order: HashMap<(usize, usize), usize> = HashMap::new();
    let mut cursors = [0usize; 4];
    let mut ord = 0usize;
    loop {
        let mut progressed = false;
        for h in [3usize, 2, 1, 0] {
            if cursors[h] < PRIMARY_PLAN[h] && cursors[h] < sampled[h].len() {
                primary_order.insert((h, cursors[h]), ord);
                ord += 1;
                cursors[h] += 1;
                progressed = true;
            }
        }
        if !progressed { break; }
    }

    // 6. For every sampled cell, collect all SAM2 objects in [x0-10, y0-10, x1+10, y1+10]
    //    and compute EXACT Stage-2 PCA-512 fg+ctx probabilities for all 6 queries.
    let mut json = String::with_capacity(4 * 1024 * 1024);
    writeln!(json, "{{").unwrap();
    writeln!(json, "  \"cell_size_m\": {:.1},", CELL_M).unwrap();
    writeln!(json, "  \"margin_m\": {:.1},", MARGIN_M).unwrap();
    writeln!(json, "  \"seed\": {},", SEED).unwrap();
    writeln!(json, "  \"n_objects_total\": {},", db.n()).unwrap();
    writeln!(json, "  \"n_objects_in_border\": {},", n_in_border).unwrap();
    writeln!(json, "  \"n_cells_total\": {},", n_cells).unwrap();

    // City-wide border polygon in TM35 for drawing boundary on partial border cells
    write!(json, "  \"border_tm35\": [").unwrap();
    for (idx, &[x, y]) in border_tm35.iter().enumerate() {
        if idx > 0 { write!(json, ",").unwrap(); }
        write!(json, "[{:.1},{:.1}]", x, y).unwrap();
    }
    writeln!(json, "],").unwrap();

    // Strata summary
    writeln!(json, "  \"strata\": [").unwrap();
    for h in 0..4 {
        write!(
            json,
            "    {{\"name\":\"{}\",\"label\":\"{}\",\"N\":{},\"primary_n\":{},\"model_totals\":{{",
            stratum_names[h], stratum_labels[h], strata_cells[h].len(), PRIMARY_PLAN[h]
        ).unwrap();
        for m in 0..8 {
            if m > 0 { write!(json, ",").unwrap(); }
            write!(json, "\"{}\":{}", metric_names[m], strata_model_totals[h][m]).unwrap();
        }
        writeln!(json, "}}}}{}", if h < 3 { "," } else { "" }).unwrap();
    }
    writeln!(json, "  ],").unwrap();

    // Sampled cells
    writeln!(json, "  \"cells\": [").unwrap();
    let mut flat_cells: Vec<(usize, usize, usize, Option<usize>)> = Vec::new();
    for (h, s_h) in sampled.iter().enumerate() {
        for (seq, &cidx) in s_h.iter().enumerate() {
            flat_cells.push((h, seq, cidx, primary_order.get(&(h, seq)).copied()));
        }
    }
    flat_cells.sort_by_key(|&(h, seq, _, po)| (po.unwrap_or(10_000), h, seq));

    for (ci, &(h, seq, cidx, po)) in flat_cells.iter().enumerate() {
        let (gx, gy, is_border_cell) = frame_cells[cidx];
        let x0 = gx as f64 * CELL_M;
        let y0 = gy as f64 * CELL_M;
        let x1 = x0 + CELL_M;
        let y1 = y0 + CELL_M;
        let cx_cell = 0.5 * (x0 + x1);
        let cy_cell = 0.5 * (y0 + y1);
        let (clon, clat) = tm35_to_wgs84(cx_cell, cy_cell);
        let corners_wgs = [
            tm35_to_wgs84(x0, y0),
            tm35_to_wgs84(x1, y0),
            tm35_to_wgs84(x1, y1),
            tm35_to_wgs84(x0, y1),
        ];
        let has_tile_z19 = tiles.as_ref().is_none_or(|ta| {
            let (tx, ty) = wgs84_to_tile(clon, clat, 19);
            ta.get(19, tx, ty).is_some()
        });
        let city = match &hel_tm35 {
            Some(hp) => {
                if point_in_poly(cx_cell, cy_cell, hp) {
                    "helsinki"
                } else if min_dist_to_poly_edges(cx_cell, cy_cell, hp) < 700.0 {
                    "vantaa_fringe"
                } else {
                    "vantaa"
                }
            }
            None => "metro",
        };

        // Exact SAM2 objects inside cell + 10 m margin
        let raw_ids = db.viewport_objects_exact(
            x0 as f32 - MARGIN_M,
            y0 as f32 - MARGIN_M,
            x1 as f32 + MARGIN_M,
            y1 as f32 + MARGIN_M,
            10_000,
        ).unwrap_or_default();
        let obj_ids: Vec<u32> = raw_ids.into_iter().filter(|&id| in_border[id as usize]).collect();

        // Exact Stage-2 PCA-512 scores for all 6 queries on every object in this cell+margin
        let mut s2_fg: Vec<Vec<f32>> = Vec::with_capacity(6);
        let mut s2_ctx: Vec<Vec<f32>> = Vec::with_capacity(6);
        for qi in 0..6 {
            let (qf, bf) = &q_fg_proj[qi];
            let (qc, bc) = &q_ctx_proj[qi];
            let (cf, cc) = db.stage2_rerank_dual(&pool, &obj_ids, qf, *bf, qc, *bc);
            s2_fg.push(cf.into_iter().map(|c| sigmoid(ls * c + lb)).collect());
            s2_ctx.push(cc.into_iter().map(|c| sigmoid(ls * c + lb)).collect());
        }

        write!(
            json,
            "    {{\"cell_id\":\"{}_{}\",\"stratum\":\"{}\",\"stratum_seq\":{},\"primary_order\":{},\"tm35\":[{:.1},{:.1},{:.1},{:.1}],\"center_wgs\":[{:.6},{:.6}],\"corners_wgs\":[[{:.6},{:.6}],[{:.6},{:.6}],[{:.6},{:.6}],[{:.6},{:.6}]],\"is_border_cell\":{},\"has_tile_z19\":{},\"city\":\"{}\",\"model_counts_s1\":{{",
            gx, gy, stratum_names[h], seq,
            match po { Some(v) => v.to_string(), None => "null".into() },
            x0, y0, x1, y1, clon, clat,
            corners_wgs[0].0, corners_wgs[0].1,
            corners_wgs[1].0, corners_wgs[1].1,
            corners_wgs[2].0, corners_wgs[2].1,
            corners_wgs[3].0, corners_wgs[3].1,
            is_border_cell, has_tile_z19, city,
        ).unwrap();
        for m in 0..8 {
            if m > 0 { write!(json, ",").unwrap(); }
            write!(json, "\"{}\":{}", metric_names[m], cell_counts[cidx][m]).unwrap();
        }
        write!(json, "}},\"sam2_objects\":[").unwrap();
        for (k, &oid) in obj_ids.iter().enumerate() {
            if k > 0 { write!(json, ",").unwrap(); }
            let om = &meta[oid as usize];
            let b = om.bbox_tm35;
            let (ocx, ocy) = om.center();
            let in_cell = (ocx as f64) >= x0 && (ocx as f64) < x1 && (ocy as f64) >= y0 && (ocy as f64) < y1;
            let s1c = s1_car_map.get(&oid).copied().unwrap_or(0.0);
            let s1r = s1_red_map.get(&oid).copied().unwrap_or(0.0);
            let half_px = if om.scale_id() == 0 { 0.05f32 } else { 0.20 };
            let px0 = b[0] + half_px;
            let px1 = (b[2] - half_px).max(px0 + 0.05);
            let py0 = b[1] + half_px;
            let py1 = (b[3] - half_px).max(py0 + 0.05);
            let pu8 = db.poly_u8(oid as usize);
            write!(
                json,
                "{{\"id\":{},\"in_cell\":{},\"area\":{:.2},\"scale\":{},\"cx\":{:.2},\"cy\":{:.2},\"bbox\":[{:.2},{:.2},{:.2},{:.2}],\"s1_car\":{:.3},\"s1_red\":{:.3},\"s2_fg\":[{:.3},{:.3},{:.3},{:.3},{:.3},{:.3}],\"s2_ctx\":[{:.3},{:.3},{:.3},{:.3},{:.3},{:.3}],\"poly\":[",
                oid, in_cell, om.area_m2, om.scale_id(), ocx, ocy,
                b[0], b[1], b[2], b[3], s1c, s1r,
                s2_fg[0][k], s2_fg[1][k], s2_fg[2][k], s2_fg[3][k], s2_fg[4][k], s2_fg[5][k],
                s2_ctx[0][k], s2_ctx[1][k], s2_ctx[2][k], s2_ctx[3][k], s2_ctx[4][k], s2_ctx[5][k],
            ).unwrap();
            for (p_i, pt) in pu8.iter().enumerate().take(POLY_PTS) {
                if p_i > 0 { write!(json, ",").unwrap(); }
                // Top-down v coordinate matching `engine.rs:pack_item` and `pipeline/index.py`.
                let px = px0 + (pt[0] as f32 / 255.0) * (px1 - px0);
                let py = py1 - (pt[1] as f32 / 255.0) * (py1 - py0);
                write!(json, "[{:.2},{:.2}]", px, py).unwrap();
            }
            write!(json, "]}}").unwrap();
        }
        writeln!(json, "]}}{}", if ci + 1 < flat_cells.len() { "," } else { "" }).unwrap();
    }
    writeln!(json, "  ]").unwrap();
    writeln!(json, "}}").unwrap();

    fs::write(&out_path, json.as_bytes()).expect("write manifest json");
    eprintln!(
        "Wrote {} ({:.2} MB, {} sampled cells) in {:.2} s",
        out_path.display(),
        json.len() as f64 / (1024.0 * 1024.0),
        flat_cells.len(),
        t0.elapsed().as_secs_f64()
    );
}
