//! Microbenchmark & sanity verifier for `cfobj.rs` (zero GPU, pure Rust SQ4-PCA256 + PCA-512 SIMD).

use std::thread;
use std::time::Instant;

use ctrl_f_server::cfobj::{CfObj, FULL_DIMS};
use ctrl_f_server::pool::ThreadPool;

fn main() {
    let pool = ThreadPool::new(thread::available_parallelism().map(|n| n.get()).unwrap_or(4));
    let path = std::env::args()
        .nth(1)
        .unwrap_or_else(|| "../data/bundle/metro-5cm-v3.cfobj".into());

    let t0 = Instant::now();
    let db = CfObj::open(&path).expect("failed to open .cfobj");
    let open_us = t0.elapsed().as_micros();
    println!(
        "Opened {} in {} µs | N={} ({} fine, {} coarse) | bounds_wgs={:?}",
        path, open_us, db.hdr.n_objects, db.hdr.n_fine, db.hdr.n_coarse, db.hdr.bounds_wgs
    );

    // Deterministic synthetic unit query vector
    let mut q = [0.0f32; FULL_DIMS];
    let mut s = 123456789u64;
    let mut norm2 = 0.0f32;
    for v in &mut q {
        s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
        let x = ((s >> 33) as f32 / (u32::MAX as f32)) * 2.0 - 1.0;
        *v = x;
        norm2 += x * x;
    }
    let inv = 1.0 / norm2.sqrt();
    for v in &mut q {
        *v *= inv;
    }

    let (q_fg_pca, bias_fg) = CfObj::project_query(&q, db.mu_fg(), db.proj_fg());
    let (q_ctx_pca, bias_ctx) = CfObj::project_query(&q, db.mu_ctx(), db.proj_ctx());

    // Measure COLD (first touch of mmap pages) vs WARM (steady-state in OS page cache)
    let t_cold = Instant::now();
    let mut f0 = db.stage1_sq4_top_k(&pool, false, &q_fg_pca, 2000);
    let c0 = db.stage1_sq4_top_k(&pool, true, &q_ctx_pca, 2000);
    f0.extend_from_slice(&c0);
    f0.sort_unstable();
    f0.dedup();
    let _ = db.stage2_rerank_dual(&pool, &f0, &q_fg_pca, bias_fg, &q_ctx_pca, bias_ctx);
    let ms_cold = t_cold.elapsed().as_secs_f64() * 1000.0;

    // Benchmark 40 WARM runs of FULL 2-view Stage 1 SQ4-PCA256 + union + Stage 2 PCA-512 rerank
    let runs = 40;
    let t_s1 = Instant::now();
    let mut last_ids = Vec::new();
    for _ in 0..runs {
        let mut f = db.stage1_sq4_top_k(&pool, false, &q_fg_pca, 2000);
        let c = db.stage1_sq4_top_k(&pool, true, &q_ctx_pca, 2000);
        f.extend_from_slice(&c);
        f.sort_unstable();
        f.dedup();
        last_ids = f;
    }
    let ms_s1 = t_s1.elapsed().as_secs_f64() * 1000.0 / runs as f64;

    let t_s2 = Instant::now();
    let mut top_s = 0.0f32;
    for _ in 0..runs {
        let (sf, sc) = db.stage2_rerank_dual(&pool, &last_ids, &q_fg_pca, bias_fg, &q_ctx_pca, bias_ctx);
        top_s = sf[0].max(sc[0]);
    }
    let ms_s2 = t_s2.elapsed().as_secs_f64() * 1000.0 / runs as f64;

    // Benchmark Hilbert viewport query (150m x 120m box in center of Helsinki)
    let [bx0, by0, bx1, by1] = db.hdr.bounds_tm35;
    let cx = 0.5 * (bx0 + bx1);
    let cy = 0.5 * (by0 + by1);
    let t_vp = Instant::now();
    let mut vp_n = 0usize;
    for _ in 0..1000 {
        vp_n = db.viewport_objects(cx - 75.0, cy - 60.0, cx + 75.0, cy + 60.0, 450).len();
    }
    let us_vp = t_vp.elapsed().as_secs_f64() * 1e6 / 1000.0;

    println!("Cold first-touch (unpaged mmap):                      {:.2} ms", ms_cold);
    println!("Warm Stage 1 (both fg+ctx SQ4-PCA256 + union {}):   {:.2} ms", last_ids.len(), ms_s1);
    println!("Warm Stage 2 (both fg+ctx PCA-512 i8x8 rerank):       {:.2} ms (sample={:.4})", ms_s2, top_s);
    println!("TOTAL WARM 2-STAGE VECTOR SEARCH IN RUST:             {:.2} ms", ms_s1 + ms_s2);
    println!("Hilbert viewport query (150m x 120m -> {} objs):      {:.1} µs", vp_n, us_vp);
}
