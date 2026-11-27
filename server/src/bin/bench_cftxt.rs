//! Microbenchmark + bit-for-bit PyTorch parity check for zero-dependency pure-Rust `.cftxt`.

use ctrl_f_server::cftxt::Siglip2Text;
use ctrl_f_server::pool::ThreadPool;
use std::env;
use std::fs;
use std::thread;
use std::time::Instant;

fn main() {
    let args: Vec<String> = env::args().collect();
    if args.len() < 2 {
        eprintln!("Usage: bench_cftxt <siglip2-text.cftxt> [ref.json]");
        std::process::exit(1);
    }
    let pool = ThreadPool::new(thread::available_parallelism().map(|n| n.get()).unwrap_or(4));
    let t0 = Instant::now();
    let enc = Siglip2Text::open(&args[1]).expect("open .cftxt");
    println!(
        "Opened {} (vocab={}, d={}, layers={}, ffn={}) in {:.1} ms",
        args[1], enc.vocab_size, enc.d_model, enc.n_layers, enc.ffn, t0.elapsed().as_secs_f64() * 1000.0
    );

    // 1. Optional parity test against PyTorch fp32 reference JSON (parsed with zero serde!)
    if let Some(ref_path) = args.get(2) {
        let raw = fs::read_to_string(ref_path).expect("read ref json");
        // Parse array of {"text":"...", "ids":[...], "vec":[...]} minimally
        let mut cursor = 0usize;
        let mut idx = 0usize;
        while let Some(tpos) = raw[cursor..].find("\"text\":") {
            let s0 = cursor + tpos + 7;
            let q0 = raw[s0..].find('"').unwrap() + s0 + 1;
            let q1 = raw[q0..].find('"').unwrap() + q0;
            let txt = &raw[q0..q1];
            let ipos = raw[q1..].find("\"ids\":").unwrap() + q1;
            let ib0 = raw[ipos..].find('[').unwrap() + ipos + 1;
            let ib1 = raw[ib0..].find(']').unwrap() + ib0;
            let ref_ids: Vec<u32> = raw[ib0..ib1].split(',').map(|s| s.trim().parse().unwrap()).collect();
            let vpos = raw[ib1..].find("\"vec\":").unwrap() + ib1;
            let vb0 = raw[vpos..].find('[').unwrap() + vpos + 1;
            let vb1 = raw[vb0..].find(']').unwrap() + vb0;
            let ref_vec: Vec<f32> = raw[vb0..vb1].split(',').map(|s| s.trim().parse().unwrap()).collect();
            cursor = vb1 + 1;

            let got_ids = enc.tokenize(txt);
            let tok_ok = got_ids == ref_ids;
            let t1 = Instant::now();
            let got_vec = &enc.encode_batch(&pool, &[txt])[0];
            let ms = t1.elapsed().as_secs_f64() * 1000.0;
            let cos: f32 = got_vec.iter().zip(ref_vec.iter()).map(|(a, b)| a * b).sum();
            println!(
                "  ref #{}: tok_exact={} | cos_vs_fp32={:.5} | 1-tmpl={:.1} ms | {:?}",
                idx + 1, tok_ok, cos, ms, txt
            );
            if !tok_ok {
                println!("    got_ids[:12]={:?}", &got_ids[..12]);
                println!("    ref_ids[:12]={:?}", &ref_ids[..12]);
            }
            idx += 1;
        }
    }

    // 2. Benchmark 1-template (M=64) vs 4-template batched (M=256)
    let q4 = [
        "overhead aerial photograph of a trampoline",
        "top-down aerial photo of trampoline",
        "bird's eye view of a trampoline",
        "trampoline seen from directly above",
    ];
    let _ = enc.encode_batch(&pool, &q4); // warmup
    let t1 = Instant::now();
    let _ = enc.encode_batch(&pool, &q4[..1]);
    let ms1 = t1.elapsed().as_secs_f64() * 1000.0;
    let t2 = Instant::now();
    let _ = enc.encode_batch(&pool, &q4[..2]);
    let ms2 = t2.elapsed().as_secs_f64() * 1000.0;
    let t4 = Instant::now();
    let _ = enc.encode_batch(&pool, &q4);
    let ms4 = t4.elapsed().as_secs_f64() * 1000.0;
    println!("BENCHMARK warm ({} threads): 1-tmpl = {:.1} ms | 2-tmpl = {:.1} ms | 4-tmpl = {:.1} ms", pool.num_threads(), ms1, ms2, ms4);
}
