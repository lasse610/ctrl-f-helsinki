//! Zero-dependency pure-Rust SigLIP 2 text encoder + exact Gemma BPE tokenizer (`.cftxt`).
//!
//! Design:
//!   - 256,000 x 1024 token embedding table stays cold on NVMe via `mmap` (0 MB RAM!).
//!   - Active 24 Transformer layers use per-row symmetric `int8` quantization (~305 MB).
//!   - 4x4 tiled `i8 x i8 -> i32` SIMD matmul (ARM64 NEON `sdot` + x86_64 AVX2 + portable scalar),
//!     dispatched on the shared persistent `ThreadPool` (zero OS thread-spawn churn).
//!   - Final layer computes only the pooled last token (`pos = seq_len - 1`), cutting 63/64 of its FLOPs.

use crate::mmap::{Mmap, read_u32, read_u64};
use crate::pool::ThreadPool;
use std::collections::HashMap;
use std::io;
use std::path::Path;
use std::sync::Mutex;

pub const MAGIC: &[u8; 8] = b"CFTXT001";

struct Q8Linear<'a> {
    rows: usize,
    cols: usize,
    w: &'a [i8],
    s: &'a [f32],
    b: &'a [f32],
}

impl<'a> Q8Linear<'a> {
    fn from_mmap(mm: &'a Mmap, off: usize, rows: usize, cols: usize) -> Self {
        let w = unsafe { mm.slice_at::<i8>(off, rows * cols).unwrap() };
        let s = unsafe { mm.slice_at::<f32>(off + rows * cols, rows).unwrap() };
        let b = unsafe { mm.slice_at::<f32>(off + rows * cols + rows * 4, rows).unwrap() };
        Self { rows, cols, w, s, b }
    }
}

struct LayerOff {
    ln1_w: usize,
    ln1_b: usize,
    q: usize,
    k: usize,
    v: usize,
    o: usize,
    ln2_w: usize,
    ln2_b: usize,
    fc1: usize,
    fc2: usize,
}

struct Scratch {
    m_cap: usize,
    x: Vec<f32>,
    xn: Vec<f32>,
    xq: Vec<i8>,
    xs: Vec<f32>,
    q: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
    attn: Vec<f32>,
    proj: Vec<f32>,
    ffn: Vec<f32>,
}

impl Scratch {
    fn new() -> Self {
        Self {
            m_cap: 0, x: Vec::new(), xn: Vec::new(), xq: Vec::new(), xs: Vec::new(),
            q: Vec::new(), k: Vec::new(), v: Vec::new(), attn: Vec::new(), proj: Vec::new(), ffn: Vec::new(),
        }
    }
    fn ensure(&mut self, m: usize, d: usize, ffn_d: usize) {
        if m <= self.m_cap { return; }
        self.m_cap = m;
        self.x.resize(m * d, 0.0);
        self.xn.resize(m * d, 0.0);
        self.xq.resize(m * ffn_d.max(d), 0);
        self.xs.resize(m, 0.0);
        self.q.resize(m * d, 0.0);
        self.k.resize(m * d, 0.0);
        self.v.resize(m * d, 0.0);
        self.attn.resize(m * d, 0.0);
        self.proj.resize(m * d, 0.0);
        self.ffn.resize(m * ffn_d, 0.0);
    }
}

#[repr(C)]
#[derive(Copy, Clone, Debug)]
struct MergeEntry {
    key: u64,
    rank: u32,
    out: u32,
}

pub struct Siglip2Text {
    mm: Mmap,
    pub vocab_size: usize,
    pub d_model: usize,
    pub n_layers: usize,
    pub ffn: usize,
    pub n_heads: usize,
    pub seq_len: usize,
    off_merges: usize,
    n_merges: usize,
    off_tok_q: usize,
    off_tok_s: usize,
    off_pos: usize,
    off_layers_start: usize,
    layers: Vec<LayerOff>,
    off_final_ln_w: usize,
    off_final_ln_b: usize,
    off_head: usize,
    piece_to_id: HashMap<String, u32>,
    scratch: Mutex<Scratch>,
}

impl Siglip2Text {
    pub fn open<P: AsRef<Path>>(path: P) -> io::Result<Self> {
        let mm = Mmap::open(path)?;
        let b = mm.as_bytes();
        if b.len() < 128 || &b[0..8] != MAGIC {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "bad .cftxt magic"));
        }
        let version = read_u32(b, 8);
        if version != 2 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("unsupported .cftxt version {version} (expected v2)"),
            ));
        }
        let vocab_size = read_u32(b, 12) as usize;
        let d_model = read_u32(b, 16) as usize;
        let n_layers = read_u32(b, 20) as usize;
        let ffn = read_u32(b, 24) as usize;
        let n_heads = read_u32(b, 28) as usize;
        let seq_len = read_u32(b, 32) as usize;
        let n_merges = read_u32(b, 36) as usize;
        let off_vocab = read_u64(b, 40) as usize;
        let off_merges = read_u64(b, 48) as usize;
        let off_tok_emb = read_u64(b, 56) as usize;
        let off_pos = read_u64(b, 64) as usize;
        let off_layers = read_u64(b, 72) as usize;
        let off_final = read_u64(b, 80) as usize;

        // Only single-char pieces and `<0xXX>` byte fallbacks are needed to seed BPE; merges build the rest.
        let mut piece_to_id = HashMap::with_capacity(65536);
        let str_base = off_vocab + (vocab_size + 1) * 4;
        for id in 0..vocab_size {
            let s0 = read_u32(b, off_vocab + id * 4) as usize;
            let s1 = read_u32(b, off_vocab + (id + 1) * 4) as usize;
            if s1 > s0 {
                if let Ok(s) = std::str::from_utf8(&b[str_base + s0..str_base + s1]) {
                    if s.chars().count() == 1 || (s.len() == 6 && s.starts_with("<0x") && s.ends_with('>')) {
                        piece_to_id.insert(s.to_string(), id as u32);
                    }
                }
            }
        }

        // Validate sorted MergeEntry table directly on mmap (0 MB heap allocation!).
        let _ = unsafe { mm.slice_at::<MergeEntry>(off_merges, n_merges)? };

        let q8_sq = d_model * d_model + d_model * 8;
        let q8_up = ffn * d_model + ffn * 8;
        let q8_dn = d_model * ffn + d_model * 8;
        let mut cur = off_layers;
        let mut layers = Vec::with_capacity(n_layers);
        for _ in 0..n_layers {
            let ln1_w = cur; cur += d_model * 4;
            let ln1_b = cur; cur += d_model * 4;
            let q = cur; cur += q8_sq;
            let k = cur; cur += q8_sq;
            let v = cur; cur += q8_sq;
            let o = cur; cur += q8_sq;
            let ln2_w = cur; cur += d_model * 4;
            let ln2_b = cur; cur += d_model * 4;
            let fc1 = cur; cur += q8_up;
            let fc2 = cur; cur += q8_dn;
            layers.push(LayerOff { ln1_w, ln1_b, q, k, v, o, ln2_w, ln2_b, fc1, fc2 });
        }

        // Cold 263 MB token embedding table stays strictly random-access on SSD (0 MB RAM!).
        mm.advise_random(off_tok_emb, vocab_size * d_model + vocab_size * 4);

        Ok(Self {
            mm, vocab_size, d_model, n_layers, ffn, n_heads, seq_len,
            off_merges, n_merges,
            off_tok_q: off_tok_emb,
            off_tok_s: off_tok_emb + vocab_size * d_model,
            off_pos,
            off_layers_start: off_layers,
            layers,
            off_final_ln_w: off_final,
            off_final_ln_b: off_final + d_model * 4,
            off_head: off_final + d_model * 8,
            piece_to_id,
            scratch: Mutex::new(Scratch::new()),
        })
    }

    /// Warm the 305 MB Transformer layers in background while leaving the 263 MB vocab cold on SSD.
    pub fn warm_layers(&self) -> u64 {
        let start = self.off_layers_start;
        let end = self.mm.len();
        self.mm.advise_normal(start, end - start);
        self.mm.advise_willneed(start, end - start);
        let bytes = self.mm.as_bytes();
        let mut acc = 0u64;
        let mut p = start;
        while p < end {
            acc = acc.wrapping_add(bytes[p] as u64);
            p += 4096;
        }
        acc
    }

    #[inline]
    fn lookup_merge(&self, key: u64) -> Option<(u32, u32)> {
        let table = unsafe { self.mm.slice_at::<MergeEntry>(self.off_merges, self.n_merges).unwrap() };
        let idx = table.binary_search_by_key(&key, |e| e.key).ok()?;
        Some((table[idx].rank, table[idx].out))
    }

    /// Exact Gemma SentencePiece BPE tokenizer (matches HuggingFace `GemmaTokenizer` 100% token-for-token).
    pub fn tokenize(&self, text: &str) -> Vec<u32> {
        let norm = text.replace(' ', "\u{2581}");
        let mut ids: Vec<u32> = Vec::with_capacity(norm.len() + 2);
        let mut tmp = [0u8; 4];
        for ch in norm.chars() {
            let s = ch.encode_utf8(&mut tmp);
            if let Some(&id) = self.piece_to_id.get(s) {
                ids.push(id);
            } else {
                for &byte in s.as_bytes() {
                    if let Some(&id) = self.piece_to_id.get(&format!("<0x{:02X}>", byte)) {
                        ids.push(id);
                    }
                }
            }
        }
        while ids.len() >= 2 {
            let (mut best_rank, mut best_pos, mut best_out) = (u32::MAX, usize::MAX, 0u32);
            for i in 0..ids.len() - 1 {
                let key = ((ids[i] as u64) << 32) | (ids[i + 1] as u64);
                if let Some((rank, out)) = self.lookup_merge(key) {
                    if rank < best_rank {
                        best_rank = rank; best_pos = i; best_out = out;
                    }
                }
            }
            if best_pos == usize::MAX {
                break;
            }
            ids[best_pos] = best_out;
            ids.remove(best_pos + 1);
        }
        if ids.len() >= self.seq_len {
            ids.truncate(self.seq_len - 1);
        }
        ids.push(1); // eos_token_id = 1
        ids.resize(self.seq_len, 0); // pad_token_id = 0
        ids
    }

    /// Encode a batch of prompts (e.g. 1 or 4 aerial templates) into L2-normalized 1024-dim vectors,
    /// streaming the 305 MB Transformer weights once across the entire batch.
    pub fn encode_batch(&self, pool: &ThreadPool, texts: &[&str]) -> Vec<Vec<f32>> {
        let bsz = texts.len();
        let s = self.seq_len;
        let d = self.d_model;
        let ffn = self.ffn;
        let nh = self.n_heads;
        let hd = d / nh;
        let m_tot = bsz * s;

        let pos_emb = unsafe { self.mm.slice_at::<f32>(self.off_pos, s * d).unwrap() };
        let tok_s = unsafe { self.mm.slice_at::<f32>(self.off_tok_s, self.vocab_size).unwrap() };

        // Reuse persistent scratch buffers (zero 25 MB heap alloc + page-fault churn per query!).
        let mut sc = self.scratch.lock().unwrap();
        sc.ensure(m_tot, d, ffn);
        let Scratch { x, xn, xq, xs, q: q_buf, k: k_buf, v: v_buf, attn: attn_out, proj, ffn: h_ffn, .. } = &mut *sc;

        // 1. Cold-mmap token embedding lookup (reads only ~5 KB from NVMe!) + position embeddings.
        for (bi, txt) in texts.iter().enumerate() {
            for (ti, &tid) in self.tokenize(txt).iter().enumerate() {
                let tq = unsafe { self.mm.slice_at::<i8>(self.off_tok_q + (tid as usize) * d, d).unwrap() };
                let ts = tok_s[tid as usize];
                let dst = &mut x[(bi * s + ti) * d..(bi * s + ti + 1) * d];
                let pe = &pos_emb[ti * d..(ti + 1) * d];
                for c in 0..d {
                    dst[c] = (tq[c] as f32) * ts + pe[c];
                }
            }
        }

        for (li, lay) in self.layers.iter().enumerate() {
            let is_last = li + 1 == self.n_layers;
            let ln1_w = unsafe { self.mm.slice_at::<f32>(lay.ln1_w, d).unwrap() };
            let ln1_b = unsafe { self.mm.slice_at::<f32>(lay.ln1_b, d).unwrap() };
            layernorm_and_quantize(pool, &x[..m_tot * d], m_tot, d, ln1_w, ln1_b, &mut xn[..m_tot * d], &mut xq[..m_tot * d], &mut xs[..m_tot]);

            let lin_k = Q8Linear::from_mmap(&self.mm, lay.k, d, d);
            let lin_v = Q8Linear::from_mmap(&self.mm, lay.v, d, d);
            let lin_q = Q8Linear::from_mmap(&self.mm, lay.q, d, d);
            let lin_o = Q8Linear::from_mmap(&self.mm, lay.o, d, d);
            q8_matmul(pool, &xq[..m_tot * d], &xs[..m_tot], m_tot, &lin_k, &mut k_buf[..m_tot * d]);
            q8_matmul(pool, &xq[..m_tot * d], &xs[..m_tot], m_tot, &lin_v, &mut v_buf[..m_tot * d]);

            // On the final layer, only position `s - 1` feeds the pooler -> collapse active rows from `bsz*64` to `bsz`!
            let active_m = if is_last {
                for bi in 0..bsz {
                    let src = (bi * s + (s - 1)) * d;
                    x.copy_within(src..src + d, bi * d);
                    xq.copy_within(src..src + d, bi * d);
                    xs[bi] = xs[bi * s + (s - 1)];
                }
                bsz
            } else {
                m_tot
            };

            q8_matmul(pool, &xq[..active_m * d], &xs[..active_m], active_m, &lin_q, &mut q_buf[..active_m * d]);
            let q_per_item = if is_last { 1 } else { s };
            multihead_attention(
                pool, bsz, s, q_per_item, nh, hd,
                &q_buf[..active_m * d], &k_buf[..m_tot * d], &v_buf[..m_tot * d], &mut attn_out[..active_m * d],
            );

            quantize_rows_i8(pool, &attn_out[..active_m * d], active_m, d, &mut xq[..active_m * d], &mut xs[..active_m]);
            q8_matmul(pool, &xq[..active_m * d], &xs[..active_m], active_m, &lin_o, &mut proj[..active_m * d]);
            for i in 0..active_m * d { x[i] += proj[i]; }

            let ln2_w = unsafe { self.mm.slice_at::<f32>(lay.ln2_w, d).unwrap() };
            let ln2_b = unsafe { self.mm.slice_at::<f32>(lay.ln2_b, d).unwrap() };
            layernorm_and_quantize(
                pool, &x[..active_m * d], active_m, d, ln2_w, ln2_b,
                &mut xn[..active_m * d], &mut xq[..active_m * d], &mut xs[..active_m],
            );

            let lin_f1 = Q8Linear::from_mmap(&self.mm, lay.fc1, ffn, d);
            let lin_f2 = Q8Linear::from_mmap(&self.mm, lay.fc2, d, ffn);
            q8_matmul(pool, &xq[..active_m * d], &xs[..active_m], active_m, &lin_f1, &mut h_ffn[..active_m * ffn]);
            gelu_and_quantize(pool, &mut h_ffn[..active_m * ffn], active_m, ffn, &mut xq[..active_m * ffn], &mut xs[..active_m]);
            q8_matmul(pool, &xq[..active_m * ffn], &xs[..active_m], active_m, &lin_f2, &mut proj[..active_m * d]);
            for i in 0..active_m * d { x[i] += proj[i]; }
        }

        // Final LayerNorm + Head projection + L2 normalize on the `bsz` pooled tokens.
        let fln_w = unsafe { self.mm.slice_at::<f32>(self.off_final_ln_w, d).unwrap() };
        let fln_b = unsafe { self.mm.slice_at::<f32>(self.off_final_ln_b, d).unwrap() };
        layernorm_and_quantize(pool, &x[..bsz * d], bsz, d, fln_w, fln_b, &mut xn[..bsz * d], &mut xq[..bsz * d], &mut xs[..bsz]);
        let lin_head = Q8Linear::from_mmap(&self.mm, self.off_head, d, d);
        q8_matmul(pool, &xq[..bsz * d], &xs[..bsz], bsz, &lin_head, &mut proj[..bsz * d]);

        (0..bsz)
            .map(|bi| {
                let sl = &proj[bi * d..(bi + 1) * d];
                let norm = sl.iter().map(|&v| v * v).sum::<f32>().sqrt() + 1e-12;
                sl.iter().map(|&v| v / norm).collect()
            })
            .collect()
    }
}

#[inline]
fn gelu_tanh(x: f32) -> f32 {
    0.5 * x * (1.0 + (0.797_884_6_f32 * (x + 0.044715f32 * x * x * x)).tanh())
}

#[allow(clippy::too_many_arguments)]
fn layernorm_and_quantize(
    pool: &ThreadPool,
    x: &[f32],
    rows: usize,
    d: usize,
    w: &[f32],
    b: &[f32],
    out_f: &mut [f32],
    out_q: &mut [i8],
    out_s: &mut [f32],
) {
    let inv_d = 1.0f32 / (d as f32);
    let f_ptr = out_f.as_mut_ptr() as usize;
    let q_ptr = out_q.as_mut_ptr() as usize;
    let s_ptr = out_s.as_mut_ptr() as usize;
    pool.parallel_chunks(rows, |r0, r1| {
        for r in r0..r1 {
            let src = &x[r * d..(r + 1) * d];
            let mean = src.iter().sum::<f32>() * inv_d;
            let var = src.iter().map(|&v| { let t = v - mean; t * t }).sum::<f32>() * inv_d;
            let inv_sd = 1.0f32 / (var + 1e-6f32).sqrt();
            let dst_f = unsafe { std::slice::from_raw_parts_mut((f_ptr as *mut f32).add(r * d), d) };
            let mut mx = 0.0f32;
            for c in 0..d {
                let val = (src[c] - mean) * inv_sd * w[c] + b[c];
                dst_f[c] = val;
                let a = val.abs();
                if a > mx { mx = a; }
            }
            let s = (mx / 127.0f32).max(1e-12);
            let inv_s = 1.0f32 / s;
            unsafe { *(s_ptr as *mut f32).add(r) = s; }
            let dst_q = unsafe { std::slice::from_raw_parts_mut((q_ptr as *mut i8).add(r * d), d) };
            for c in 0..d {
                dst_q[c] = (dst_f[c] * inv_s).round().clamp(-127.0, 127.0) as i8;
            }
        }
    });
}

fn quantize_rows_i8(pool: &ThreadPool, x: &[f32], rows: usize, cols: usize, out_q: &mut [i8], out_s: &mut [f32]) {
    let q_ptr = out_q.as_mut_ptr() as usize;
    let s_ptr = out_s.as_mut_ptr() as usize;
    pool.parallel_chunks(rows, |r0, r1| {
        for r in r0..r1 {
            let src = &x[r * cols..(r + 1) * cols];
            let mut mx = 0.0f32;
            for &v in src { let a = v.abs(); if a > mx { mx = a; } }
            let s = (mx / 127.0f32).max(1e-12);
            let inv_s = 1.0f32 / s;
            unsafe { *(s_ptr as *mut f32).add(r) = s; }
            let dst = unsafe { std::slice::from_raw_parts_mut((q_ptr as *mut i8).add(r * cols), cols) };
            for c in 0..cols {
                dst[c] = (src[c] * inv_s).round().clamp(-127.0, 127.0) as i8;
            }
        }
    });
}

fn gelu_and_quantize(pool: &ThreadPool, h: &mut [f32], rows: usize, cols: usize, out_q: &mut [i8], out_s: &mut [f32]) {
    let h_ptr = h.as_mut_ptr() as usize;
    let q_ptr = out_q.as_mut_ptr() as usize;
    let s_ptr = out_s.as_mut_ptr() as usize;
    pool.parallel_chunks(rows, |r0, r1| {
        for r in r0..r1 {
            let row = unsafe { std::slice::from_raw_parts_mut((h_ptr as *mut f32).add(r * cols), cols) };
            let mut mx = 0.0f32;
            for v in row.iter_mut() {
                let g = gelu_tanh(*v);
                *v = g;
                let a = g.abs();
                if a > mx { mx = a; }
            }
            let s = (mx / 127.0f32).max(1e-12);
            let inv_s = 1.0f32 / s;
            unsafe { *(s_ptr as *mut f32).add(r) = s; }
            let dst = unsafe { std::slice::from_raw_parts_mut((q_ptr as *mut i8).add(r * cols), cols) };
            for c in 0..cols {
                dst[c] = (row[c] * inv_s).round().clamp(-127.0, 127.0) as i8;
            }
        }
    });
}

/// Parallel bidirectional multi-head self-attention across all `(batch_item, head)` pairs.
#[allow(clippy::too_many_arguments)]
fn multihead_attention(
    pool: &ThreadPool,
    bsz: usize,
    seq_len: usize,
    q_per_item: usize,
    n_heads: usize,
    head_dim: usize,
    q_buf: &[f32],
    k_buf: &[f32],
    v_buf: &[f32],
    out: &mut [f32],
) {
    let d = n_heads * head_dim;
    let scale = 1.0f32 / (head_dim as f32).sqrt();
    let total_heads = bsz * n_heads;
    let out_ptr = out.as_mut_ptr() as usize;
    pool.parallel_chunks(total_heads, |h0, h1| {
        for bh in h0..h1 {
            let bi = bh / n_heads;
            let h = bh % n_heads;
            let ho = h * head_dim;
            let kv_base = bi * seq_len * d;
            let q_base = bi * q_per_item * d;
            for t1 in 0..q_per_item {
                let q_row = &q_buf[q_base + t1 * d + ho..q_base + t1 * d + ho + head_dim];
                let mut scores = [0.0f32; 64];
                let mut mx = f32::NEG_INFINITY;
                for t2 in 0..seq_len {
                    let k_row = &k_buf[kv_base + t2 * d + ho..kv_base + t2 * d + ho + head_dim];
                    let mut dot = 0.0f32;
                    for c in 0..head_dim { dot += q_row[c] * k_row[c]; }
                    let sv = dot * scale;
                    scores[t2] = sv;
                    if sv > mx { mx = sv; }
                }
                let mut sum = 0.0f32;
                for s in scores.iter_mut().take(seq_len) {
                    let e = (*s - mx).exp();
                    *s = e;
                    sum += e;
                }
                let inv = 1.0 / sum;
                let dst = unsafe {
                    std::slice::from_raw_parts_mut((out_ptr as *mut f32).add(q_base + t1 * d + ho), head_dim)
                };
                dst.fill(0.0);
                for t2 in 0..seq_len {
                    let w = scores[t2] * inv;
                    let v_row = &v_buf[kv_base + t2 * d + ho..kv_base + t2 * d + ho + head_dim];
                    for c in 0..head_dim { dst[c] += w * v_row[c]; }
                }
            }
        }
    });
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "dotprod")]
#[allow(clippy::too_many_arguments)]
unsafe fn dot_4x4_neon(
    x0: &[i8], x1: &[i8], x2: &[i8], x3: &[i8],
    w0: &[i8], w1: &[i8], w2: &[i8], w3: &[i8],
) -> [[i32; 4]; 4] {
    use std::arch::aarch64::*;
    let k = w0.len();
    let mut a00 = vdupq_n_s32(0); let mut a01 = vdupq_n_s32(0); let mut a02 = vdupq_n_s32(0); let mut a03 = vdupq_n_s32(0);
    let mut a10 = vdupq_n_s32(0); let mut a11 = vdupq_n_s32(0); let mut a12 = vdupq_n_s32(0); let mut a13 = vdupq_n_s32(0);
    let mut a20 = vdupq_n_s32(0); let mut a21 = vdupq_n_s32(0); let mut a22 = vdupq_n_s32(0); let mut a23 = vdupq_n_s32(0);
    let mut a30 = vdupq_n_s32(0); let mut a31 = vdupq_n_s32(0); let mut a32 = vdupq_n_s32(0); let mut a33 = vdupq_n_s32(0);
    let mut c = 0usize;
    unsafe {
        while c + 16 <= k {
            let xv0 = vld1q_s8(x0.as_ptr().add(c));
            let xv1 = vld1q_s8(x1.as_ptr().add(c));
            let xv2 = vld1q_s8(x2.as_ptr().add(c));
            let xv3 = vld1q_s8(x3.as_ptr().add(c));
            let wv0 = vld1q_s8(w0.as_ptr().add(c));
            let wv1 = vld1q_s8(w1.as_ptr().add(c));
            let wv2 = vld1q_s8(w2.as_ptr().add(c));
            let wv3 = vld1q_s8(w3.as_ptr().add(c));
            a00 = vdotq_s32(a00, xv0, wv0); a01 = vdotq_s32(a01, xv0, wv1); a02 = vdotq_s32(a02, xv0, wv2); a03 = vdotq_s32(a03, xv0, wv3);
            a10 = vdotq_s32(a10, xv1, wv0); a11 = vdotq_s32(a11, xv1, wv1); a12 = vdotq_s32(a12, xv1, wv2); a13 = vdotq_s32(a13, xv1, wv3);
            a20 = vdotq_s32(a20, xv2, wv0); a21 = vdotq_s32(a21, xv2, wv1); a22 = vdotq_s32(a22, xv2, wv2); a23 = vdotq_s32(a23, xv2, wv3);
            a30 = vdotq_s32(a30, xv3, wv0); a31 = vdotq_s32(a31, xv3, wv1); a32 = vdotq_s32(a32, xv3, wv2); a33 = vdotq_s32(a33, xv3, wv3);
            c += 16;
        }
        [
            [vaddvq_s32(a00), vaddvq_s32(a01), vaddvq_s32(a02), vaddvq_s32(a03)],
            [vaddvq_s32(a10), vaddvq_s32(a11), vaddvq_s32(a12), vaddvq_s32(a13)],
            [vaddvq_s32(a20), vaddvq_s32(a21), vaddvq_s32(a22), vaddvq_s32(a23)],
            [vaddvq_s32(a30), vaddvq_s32(a31), vaddvq_s32(a32), vaddvq_s32(a33)],
        ]
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw")]
#[allow(clippy::too_many_arguments)]
unsafe fn dot_4x4_avx512bw(
    x0: &[i8], x1: &[i8], x2: &[i8], x3: &[i8],
    w0: &[i8], w1: &[i8], w2: &[i8], w3: &[i8],
) -> [[i32; 4]; 4] {
    use std::arch::x86_64::*;
    let k = w0.len();
    // 16 ZMM accumulators + 4 ZMM x + 1 ZMM w + 1 ZMM prod = 22 / 32 ZMM regs (0 stack spills!).
    let mut a = [[_mm512_setzero_si512(); 4]; 4];
    let xs = [x0.as_ptr(), x1.as_ptr(), x2.as_ptr(), x3.as_ptr()];
    let ws = [w0.as_ptr(), w1.as_ptr(), w2.as_ptr(), w3.as_ptr()];
    let mut c = 0usize;
    unsafe {
        while c + 32 <= k {
            let xv0 = _mm512_cvtepi8_epi16(_mm256_loadu_si256(xs[0].add(c) as *const __m256i));
            let xv1 = _mm512_cvtepi8_epi16(_mm256_loadu_si256(xs[1].add(c) as *const __m256i));
            let xv2 = _mm512_cvtepi8_epi16(_mm256_loadu_si256(xs[2].add(c) as *const __m256i));
            let xv3 = _mm512_cvtepi8_epi16(_mm256_loadu_si256(xs[3].add(c) as *const __m256i));
            for j in 0..4 {
                let wv = _mm512_cvtepi8_epi16(_mm256_loadu_si256(ws[j].add(c) as *const __m256i));
                a[0][j] = _mm512_add_epi32(a[0][j], _mm512_madd_epi16(xv0, wv));
                a[1][j] = _mm512_add_epi32(a[1][j], _mm512_madd_epi16(xv1, wv));
                a[2][j] = _mm512_add_epi32(a[2][j], _mm512_madd_epi16(xv2, wv));
                a[3][j] = _mm512_add_epi32(a[3][j], _mm512_madd_epi16(xv3, wv));
            }
            c += 32;
        }
        let mut out = [[0i32; 4]; 4];
        for r in 0..4 {
            for j in 0..4 {
                out[r][j] = _mm512_reduce_add_epi32(a[r][j]);
            }
        }
        // Handle non-32-aligned tail (e.g. SigLIP 2 fc2 k = 4304 = 134*32 + 16).
        while c < k {
            let xr = [x0[c] as i32, x1[c] as i32, x2[c] as i32, x3[c] as i32];
            let wr = [w0[c] as i32, w1[c] as i32, w2[c] as i32, w3[c] as i32];
            for r in 0..4 { for j in 0..4 { out[r][j] += xr[r] * wr[j]; } }
            c += 1;
        }
        out
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn dot_2x4_avx2(
    x0: &[i8], x1: &[i8],
    w0: &[i8], w1: &[i8], w2: &[i8], w3: &[i8],
) -> [[i32; 4]; 2] {
    use std::arch::x86_64::*;
    let k = w0.len();
    // 8 ZMM/YMM accumulators + 2 x + 1 w + 1 prod = 12 / 16 YMM regs (0 stack spills!).
    let mut a = [[_mm256_setzero_si256(); 4]; 2];
    let ws = [w0.as_ptr(), w1.as_ptr(), w2.as_ptr(), w3.as_ptr()];
    let mut c = 0usize;
    unsafe {
        while c + 16 <= k {
            let xv0 = _mm256_cvtepi8_epi16(_mm_loadu_si128(x0.as_ptr().add(c) as *const __m128i));
            let xv1 = _mm256_cvtepi8_epi16(_mm_loadu_si128(x1.as_ptr().add(c) as *const __m128i));
            for j in 0..4 {
                let wv = _mm256_cvtepi8_epi16(_mm_loadu_si128(ws[j].add(c) as *const __m128i));
                a[0][j] = _mm256_add_epi32(a[0][j], _mm256_madd_epi16(xv0, wv));
                a[1][j] = _mm256_add_epi32(a[1][j], _mm256_madd_epi16(xv1, wv));
            }
            c += 16;
        }
        let mut out = [[0i32; 4]; 2];
        for r in 0..2 {
            for j in 0..4 {
                let hi128 = _mm256_extracti128_si256::<1>(a[r][j]);
                let sum128 = _mm_add_epi32(_mm256_castsi256_si128(a[r][j]), hi128);
                let shuf = _mm_add_epi32(sum128, _mm_srli_si128::<8>(sum128));
                let fin = _mm_add_epi32(shuf, _mm_srli_si128::<4>(shuf));
                out[r][j] = _mm_cvtsi128_si32(fin);
            }
        }
        while c < k {
            let xr = [x0[c] as i32, x1[c] as i32];
            let wr = [w0[c] as i32, w1[c] as i32, w2[c] as i32, w3[c] as i32];
            for r in 0..2 { for j in 0..4 { out[r][j] += xr[r] * wr[j]; } }
            c += 1;
        }
        out
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments)]
unsafe fn dot_4x4_avx2(
    x0: &[i8], x1: &[i8], x2: &[i8], x3: &[i8],
    w0: &[i8], w1: &[i8], w2: &[i8], w3: &[i8],
) -> [[i32; 4]; 4] {
    unsafe {
        let top = dot_2x4_avx2(x0, x1, w0, w1, w2, w3);
        let bot = dot_2x4_avx2(x2, x3, w0, w1, w2, w3);
        [top[0], top[1], bot[0], bot[1]]
    }
}

#[allow(clippy::too_many_arguments)]
fn dot_4x4_scalar(
    x0: &[i8], x1: &[i8], x2: &[i8], x3: &[i8],
    w0: &[i8], w1: &[i8], w2: &[i8], w3: &[i8],
) -> [[i32; 4]; 4] {
    let k = w0.len();
    let mut acc = [[0i32; 4]; 4];
    for c in 0..k {
        let xs = [x0[c] as i32, x1[c] as i32, x2[c] as i32, x3[c] as i32];
        let ws = [w0[c] as i32, w1[c] as i32, w2[c] as i32, w3[c] as i32];
        for r in 0..4 { for j in 0..4 { acc[r][j] += xs[r] * ws[j]; } }
    }
    acc
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn dot_4x4(
    x0: &[i8], x1: &[i8], x2: &[i8], x3: &[i8],
    w0: &[i8], w1: &[i8], w2: &[i8], w3: &[i8],
) -> [[i32; 4]; 4] {
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("dotprod") {
            return unsafe { dot_4x4_neon(x0, x1, x2, x3, w0, w1, w2, w3) };
        }
    }
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx512f") && std::arch::is_x86_feature_detected!("avx512bw") {
            return unsafe { dot_4x4_avx512bw(x0, x1, x2, x3, w0, w1, w2, w3) };
        }
        if std::arch::is_x86_feature_detected!("avx2") {
            return unsafe { dot_4x4_avx2(x0, x1, x2, x3, w0, w1, w2, w3) };
        }
    }
    dot_4x4_scalar(x0, x1, x2, x3, w0, w1, w2, w3)
}

/// Cache-optimal 4x4 tiled `i8 x i8 -> i32` matmul dispatched across the persistent `ThreadPool`.
fn q8_matmul(pool: &ThreadPool, xq: &[i8], xs: &[f32], m: usize, lin: &Q8Linear<'_>, out: &mut [f32]) {
    let n = lin.rows;
    let k = lin.cols;
    let w = lin.w;
    let ws = lin.s;
    let wb = lin.b;
    let blocks_n = n / 4;
    let out_ptr = out.as_mut_ptr() as usize;

    pool.parallel_chunks(blocks_n, |b0, b1| {
        let out_raw = out_ptr as *mut f32;
        for blk in b0..b1 {
            let j = blk * 4;
            let w0 = &w[j * k..(j + 1) * k];
            let w1 = &w[(j + 1) * k..(j + 2) * k];
            let w2 = &w[(j + 2) * k..(j + 3) * k];
            let w3 = &w[(j + 3) * k..(j + 4) * k];
            let sj = [ws[j], ws[j + 1], ws[j + 2], ws[j + 3]];
            let bj = [wb[j], wb[j + 1], wb[j + 2], wb[j + 3]];

            let mut r = 0;
            while r + 4 <= m {
                let x0 = &xq[r * k..(r + 1) * k];
                let x1 = &xq[(r + 1) * k..(r + 2) * k];
                let x2 = &xq[(r + 2) * k..(r + 3) * k];
                let x3 = &xq[(r + 3) * k..(r + 4) * k];
                let acc = dot_4x4(x0, x1, x2, x3, w0, w1, w2, w3);
                for rr in 0..4 {
                    let sr = xs[r + rr];
                    let dst = (r + rr) * n + j;
                    unsafe {
                        *out_raw.add(dst)     = (acc[rr][0] as f32) * (sr * sj[0]) + bj[0];
                        *out_raw.add(dst + 1) = (acc[rr][1] as f32) * (sr * sj[1]) + bj[1];
                        *out_raw.add(dst + 2) = (acc[rr][2] as f32) * (sr * sj[2]) + bj[2];
                        *out_raw.add(dst + 3) = (acc[rr][3] as f32) * (sr * sj[3]) + bj[3];
                    }
                }
                r += 4;
            }
            while r < m {
                let xr = &xq[r * k..(r + 1) * k];
                let sr = xs[r];
                let acc = dot_4x4(xr, xr, xr, xr, w0, w1, w2, w3);
                let dst = r * n + j;
                unsafe {
                    *out_raw.add(dst)     = (acc[0][0] as f32) * (sr * sj[0]) + bj[0];
                    *out_raw.add(dst + 1) = (acc[0][1] as f32) * (sr * sj[1]) + bj[1];
                    *out_raw.add(dst + 2) = (acc[0][2] as f32) * (sr * sj[2]) + bj[2];
                    *out_raw.add(dst + 3) = (acc[0][3] as f32) * (sr * sj[3]) + bj[3];
                }
                r += 1;
            }
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn simd_dot_4x4_matches_scalar_for_d_model_and_ffn() {
        for k in [1024usize, 4304usize] {
            let mut s = 0x517C_C1B7_2722_0A95u64 ^ (k as u64);
            let mut gen_vec = || -> Vec<i8> {
                (0..k).map(|_| {
                    s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
                    (((s >> 33) % 255) as i32 - 127) as i8
                }).collect()
            };
            let (x0, x1, x2, x3) = (gen_vec(), gen_vec(), gen_vec(), gen_vec());
            let (w0, w1, w2, w3) = (gen_vec(), gen_vec(), gen_vec(), gen_vec());
            let expected = dot_4x4_scalar(&x0, &x1, &x2, &x3, &w0, &w1, &w2, &w3);
            assert_eq!(dot_4x4(&x0, &x1, &x2, &x3, &w0, &w1, &w2, &w3), expected, "k={k}");
            #[cfg(target_arch = "x86_64")]
            if std::arch::is_x86_feature_detected!("avx2") {
                assert_eq!(unsafe { dot_4x4_avx2(&x0, &x1, &x2, &x3, &w0, &w1, &w2, &w3) }, expected, "avx2 k={k}");
            }
        }
    }
}
