//! Zero-copy `mmap` + high-queue-depth NVMe `pread` reader for `.cfobj` v3 object indexes.
//!
//! Two-stage spatial-semantic retrieval:
//!   - Stage 1 (hot RAM, `288 B/obj`): 4-bit `SQ4-PCA256` dual views scanned via NEON/AVX2 with a
//!     zero-write per-thread L1 min-heap.
//!   - Stage 2 (cold NVMe): interleaved `1,032 B` `PcaRecord` per object (both views on one 4 KB SSD
//!     page), read in parallel at `QD = 32` via `pread`; already-faulted Whitened-QE passes read
//!     directly via zero-syscall `mmap`.
//!
//! Layout specification: `specs/FORMATS.md` Section 1.

use crate::count::XorShift64;
use crate::geo::{hilbert_xy2d, point_in_poly_u8};
use crate::mmap::{Mmap, advise_file_random};
use crate::pool::ThreadPool;
use std::fs::File;
use std::io;
use std::os::unix::fs::FileExt;
use std::path::Path;
use std::sync::Mutex;
use std::thread;

pub const MAGIC: &[u8; 8] = b"CFOBJ001";
pub const FULL_DIMS: usize = 1024;
pub const PCA_DIMS: usize = 512;
pub const SQ4_DIMS: usize = 256;
pub const GRID_N: usize = 256;
pub const POLY_PTS: usize = 16;
pub const NUM_STRATA: usize = 4;
pub const RESERVOIR_CAP: usize = 256;
/// Ridge for `Σ^(-1/2)` foreground whitening (`v_fg[d] / sqrt(eig_fg[d] + r)`) used by refinement classifiers.
/// Production `metro-5cm-v3.cfobj` has `eig_fg[0] = 0.0394`, `eig_fg[15] = 0.0020`, `eig_fg[511] = 1e-5`.
/// At `0.002` (`15/512` eigenvalues above ridge, `4.54x` scale ratio), dominant class/lighting axes are
/// suppressed without amplifying tail noise (`+0.059 AP` and `+26 pt P@0.5` on 300 red-car trials).
pub const WHITEN_SQRT_RIDGE: f32 = 0.002;
/// Ridge for `Σ^(-1)` inverse-covariance whitening (`v[d] / (eig[d] + r)`) used by QE and visual centroids
/// (squared denominator needs a larger ridge than `Σ^(-1/2)` to avoid amplifying tail PCA components).
pub const WHITEN_INV_RIDGE: f32 = 0.015;

/// Exact population counts + provably uniform without-replacement reservoir samples
/// collected in a single pass during Stage-1 SIMD scan (zero extra RAM/NVMe reads).
#[derive(Clone, Debug)]
pub struct Stage1Strata {
    pub counts: [usize; NUM_STRATA],
    pub samples: [Vec<(u32, f32)>; NUM_STRATA],
}

impl Stage1Strata {
    pub fn empty() -> Self {
        Self {
            counts: [0; NUM_STRATA],
            samples: std::array::from_fn(|_| Vec::new()),
        }
    }

    pub fn total(&self) -> usize {
        self.counts.iter().sum()
    }
}

/// Optional eligibility filter evaluated only on the cold path (<1% of objects) during Stage-1.
#[derive(Clone, Copy)]
pub struct Stage1Filter<'a> {
    pub in_border: &'a [bool],
    pub min_area: f32,
    pub max_area: f32,
    pub exclude: &'a [u32],
}

impl<'a> Stage1Filter<'a> {
    pub const NONE: Self = Self {
        in_border: &[],
        min_area: 0.0,
        max_area: f32::INFINITY,
        exclude: &[],
    };

    #[inline(always)]
    fn allows(&self, id: u32, meta: &[ObjMeta]) -> bool {
        let idx = id as usize;
        if !self.in_border.is_empty() && !self.in_border[idx] {
            return false;
        }
        if self.min_area > 0.0 || self.max_area < 1e8 {
            let a = meta[idx].area_m2;
            if a < self.min_area || a > self.max_area {
                return false;
            }
        }
        if !self.exclude.is_empty() && self.exclude.contains(&id) {
            return false;
        }
        true
    }
}

/// Affine calibration mapping Stage-1 approximate dot product `dot(v_256, q_256)` into score space:
/// `score = sigmoid(dot_scale * dot + dot_bias)` if `apply_sigmoid`, else `dot_scale * dot + dot_bias`.
#[derive(Clone, Copy, Debug)]
pub struct Stage1Calib {
    pub cuts: [f32; NUM_STRATA],
    pub dot_scale: f32,
    pub dot_bias: f32,
    pub apply_sigmoid: bool,
}

impl Stage1Calib {
    pub fn prob(dot_scale: f32, dot_bias: f32) -> Self {
        Self {
            cuts: [0.80, 0.50, 0.25, 0.12],
            dot_scale,
            dot_bias,
            apply_sigmoid: true,
        }
    }

    pub fn zscore(dot_scale: f32, dot_bias: f32) -> Self {
        Self {
            cuts: [5.5, 4.5, 3.8, 3.2],
            dot_scale,
            dot_bias,
            apply_sigmoid: false,
        }
    }
}

pub struct Stage1ScanResult {
    pub ids: Vec<u32>,
    pub strata: Option<Stage1Strata>,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Header {
    pub magic: [u8; 8],
    pub version: u32,
    pub n_objects: u32,
    pub n_fine: u32,
    pub n_coarse: u32,
    pub full_dims: u32,
    pub pca_dims: u32,
    pub grid_n: u32,
    pub poly_pts: u32,
    pub logit_scale: f32,
    pub logit_bias: f32,
    pub bounds_tm35: [f32; 4],
    pub bounds_wgs: [f32; 4],
    pub offsets: [u64; 10],
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct ObjMeta {
    pub bbox_tm35: [f32; 4], // [x0, y0, x1, y1] in ETRS-TM35FIN meters
    pub area_m2: f32,
    pub rarity_x100: u16,
    pub sam_iou_u8: u8,
    pub flags: u8, // bit 0: scale_id (0 = fine 5cm, 1 = mid/coarse)
}

/// Interleaved cold PCA-512 record in `.cfobj` v3 (1,032 B -> both views fit on one 4 KB SSD page).
#[repr(C)]
#[derive(Clone, Copy)]
pub struct PcaRecord {
    pub fg_q: [i8; PCA_DIMS],
    pub ctx_q: [i8; PCA_DIMS],
    pub fg_s: f32,
    pub ctx_s: f32,
}

impl ObjMeta {
    #[inline]
    pub fn scale_id(&self) -> u8 {
        self.flags & 1
    }

    #[inline]
    pub fn center(&self) -> (f32, f32) {
        (
            0.5 * (self.bbox_tm35[0] + self.bbox_tm35[2]),
            0.5 * (self.bbox_tm35[1] + self.bbox_tm35[3]),
        )
    }

    #[inline]
    pub fn rarity(&self) -> f32 {
        if self.rarity_x100 > 0 { self.rarity_x100 as f32 * 0.01 } else { f32::NEG_INFINITY }
    }
}

pub struct CfObj {
    mmap: Mmap,
    file: File,
    pub hdr: Header,
}

impl CfObj {
    /// Memory-map a `.cfobj` v3 file (~0.2 ms cold boot, zero heap copies).
    pub fn open(path: impl AsRef<Path>) -> io::Result<Self> {
        let file = File::open(path.as_ref())?;
        let mmap = Mmap::open(path.as_ref())?;
        if mmap.len() < 4096 {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "file smaller than 4096-byte header"));
        }
        let hdr = unsafe { mmap.slice_at::<Header>(0, 1)?[0] };
        if &hdr.magic != MAGIC {
            return Err(io::Error::new(io::ErrorKind::InvalidData, format!("bad .cfobj magic: {:?}", hdr.magic)));
        }
        if hdr.version != 3 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("unsupported .cfobj version {} (expected v3)", hdr.version),
            ));
        }
        if hdr.full_dims as usize != FULL_DIMS || hdr.pca_dims as usize != PCA_DIMS {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "unexpected vector dimensions"));
        }
        let cold_start = hdr.offsets[5] as usize;
        if cold_start < mmap.len() {
            let cold_len = mmap.len() - cold_start;
            mmap.advise_random(cold_start, cold_len);
            advise_file_random(&file, cold_start as u64, cold_len as u64);
        }
        Ok(Self { mmap, file, hdr })
    }

    /// Sequentially pre-fault ONLY the hot compact sections (SQ4 codes + ObjMeta + Stage-1 scales),
    /// keeping the multi-GB cold PCA-512 & polygon sections strictly on SSD until queried.
    pub fn warm_hot_sections(&self) -> u64 {
        let mut ranges = Vec::with_capacity(3);
        let hot_start = self.hdr.offsets[1] as usize;
        let hot_end = self.hdr.offsets[5] as usize;
        if hot_end > hot_start {
            ranges.push((hot_start, hot_end));
        }
        let s6 = self.hdr.offsets[6] as usize;
        let s7 = self.hdr.offsets[7] as usize;
        if s6 > 0 { ranges.push((s6, s6 + self.n() * 4)); }
        if s7 > 0 { ranges.push((s7, s7 + self.n() * 4)); }
        let bytes = self.mmap.as_bytes();
        let mut acc = 0u64;
        for (a, b) in ranges {
            let end = b.min(bytes.len());
            if end > a {
                self.mmap.advise_normal(a, end - a);
                self.mmap.advise_willneed(a, end - a);
                let mut p = a;
                while p < end {
                    acc = acc.wrapping_add(bytes[p] as u64);
                    p += 4096;
                }
            }
        }
        acc
    }

    #[inline]
    pub fn n(&self) -> usize {
        self.hdr.n_objects as usize
    }

    #[inline]
    fn section<T: Copy>(&self, idx: usize, count: usize) -> &[T] {
        let off = self.hdr.offsets[idx] as usize;
        unsafe { self.mmap.slice_at::<T>(off, count).expect("valid .cfobj section") }
    }

    // --- Calibration floats (section 0) ---
    fn calib_floats(&self) -> &[f32] {
        let total = 2 * FULL_DIMS + 2 * PCA_DIMS * FULL_DIMS + 2 * PCA_DIMS;
        self.section::<f32>(0, total)
    }

    pub fn mu_fg(&self) -> &[f32] { &self.calib_floats()[0..FULL_DIMS] }
    pub fn mu_ctx(&self) -> &[f32] { &self.calib_floats()[FULL_DIMS..2 * FULL_DIMS] }
    pub fn proj_fg(&self) -> &[f32] {
        let s = 2 * FULL_DIMS;
        &self.calib_floats()[s..s + PCA_DIMS * FULL_DIMS]
    }
    pub fn proj_ctx(&self) -> &[f32] {
        let s = 2 * FULL_DIMS + PCA_DIMS * FULL_DIMS;
        &self.calib_floats()[s..s + PCA_DIMS * FULL_DIMS]
    }
    pub fn eig_fg(&self) -> &[f32] {
        let s = 2 * FULL_DIMS + 2 * PCA_DIMS * FULL_DIMS;
        &self.calib_floats()[s..s + PCA_DIMS]
    }
    pub fn eig_ctx(&self) -> &[f32] {
        let s = 2 * FULL_DIMS + 2 * PCA_DIMS * FULL_DIMS + PCA_DIMS;
        &self.calib_floats()[s..s + PCA_DIMS]
    }

    // --- Hot RAM sections (1..4, 6..7) ---
    #[inline] pub fn cell_offsets(&self) -> &[u32] { self.section::<u32>(1, GRID_N * GRID_N + 1) }
    #[inline] fn fg_sq4(&self) -> &[[u8; SQ4_DIMS / 2]] { self.section::<[u8; SQ4_DIMS / 2]>(2, self.n()) }
    #[inline] fn ctx_sq4(&self) -> &[[u8; SQ4_DIMS / 2]] { self.section::<[u8; SQ4_DIMS / 2]>(3, self.n()) }
    #[inline] fn fg_s_hot(&self) -> &[f32] { self.section::<f32>(6, self.n()) }
    #[inline] fn ctx_s_hot(&self) -> &[f32] { self.section::<f32>(7, self.n()) }
    #[inline] pub fn meta(&self) -> &[ObjMeta] { self.section::<ObjMeta>(4, self.n()) }

    // --- Cold NVMe sections (5, 9) ---
    #[inline] fn pca_records(&self) -> &[PcaRecord] { self.section::<PcaRecord>(5, self.n()) }
    #[inline] pub fn poly_u8(&self, id: usize) -> &[[u8; 2]; POLY_PTS] {
        &self.section::<[[u8; 2]; POLY_PTS]>(9, self.n())[id]
    }

    /// Project a 1024-dim query vector into centered PCA-512 space + scalar bias `dot(mu, q)`.
    pub fn project_query(q: &[f32], mu: &[f32], proj: &[f32]) -> ([f32; PCA_DIMS], f32) {
        let mut bias = 0.0f32;
        for d in 0..FULL_DIMS { bias += mu[d] * q[d]; }
        let mut out = [0.0f32; PCA_DIMS];
        for r in 0..PCA_DIMS {
            let row = &proj[r * FULL_DIMS..(r + 1) * FULL_DIMS];
            let mut acc = 0.0f32;
            for d in 0..FULL_DIMS { acc += row[d] * q[d]; }
            out[r] = acc;
        }
        (out, bias)
    }

    /// Stage 1: Parallel 4-bit `PCA-256` NEON/AVX2/AVX-512 scan with zero-write L1-resident min-heap.
    pub fn stage1_sq4_top_k(&self, pool: &ThreadPool, use_ctx: bool, q_pca: &[f32; PCA_DIMS], want: usize) -> Vec<u32> {
        self.stage1_sq4_scan(pool, use_ctx, q_pca, want, &Stage1Filter::NONE, None).ids
    }

    /// Fused Stage-1 SIMD scan: returns exact filtered top-`want` candidates AND (optionally)
    /// exact population counts + provably uniform 256-ID reservoir samples per stratum across all
    /// `N` objects in RAM, in a single pass with zero extra NVMe/RAM reads.
    pub fn stage1_sq4_scan(
        &self,
        pool: &ThreadPool,
        use_ctx: bool,
        q_pca: &[f32; PCA_DIMS],
        want: usize,
        filter: &Stage1Filter<'_>,
        calib: Option<&Stage1Calib>,
    ) -> Stage1ScanResult {
        let codes = if use_ctx { self.ctx_sq4() } else { self.fg_sq4() };
        let scales = if use_ctx { self.ctx_s_hot() } else { self.fg_s_hot() };
        let meta = self.meta();
        let n = codes.len();
        if n == 0 || want == 0 {
            return Stage1ScanResult {
                ids: Vec::new(),
                strata: calib.map(|_| Stage1Strata::empty()),
            };
        }
        let want = want.min(n);
        let q_max = q_pca[..SQ4_DIMS].iter().fold(0.0f32, |m, &v| m.max(v.abs()));
        if q_max < 1e-12 {
            return Stage1ScanResult {
                ids: Vec::new(),
                strata: calib.map(|_| Stage1Strata::empty()),
            };
        }
        let q_scale = q_max / 127.0;
        let inv_q = 1.0 / q_scale;
        let mut q_i8 = [0i8; SQ4_DIMS];
        for (dst, &val) in q_i8.iter_mut().zip(&q_pca[..SQ4_DIMS]) {
            *dst = (val * inv_q).round().clamp(-127.0, 127.0) as i8;
        }
        let sq4q = Sq4Query::new(&q_i8);
        let strata_spec = calib.and_then(|c| {
            let score_a = c.dot_scale * q_scale;
            if score_a <= 1e-12 { return None; }
            let score_b = c.dot_bias;
            let mut raw_cuts = [0.0f32; NUM_STRATA];
            for (dst, &cut) in raw_cuts.iter_mut().zip(&c.cuts) {
                let target = if c.apply_sigmoid {
                    let p = cut.clamp(1e-6, 1.0 - 1e-6);
                    (p / (1.0 - p)).ln()
                } else {
                    cut
                };
                *dst = (target - score_b) / score_a;
            }
            Some(StrataSpec {
                raw_cuts,
                score_a,
                score_b,
                apply_sigmoid: c.apply_sigmoid,
            })
        });

        let nt = pool.num_threads();
        let chunk = n.div_ceil(nt);
        let clock_seed = XorShift64::from_clock().next_u64();
        let local_top: Mutex<Vec<MinItem>> = Mutex::new(Vec::with_capacity(want * nt));
        let local_strata: Mutex<Vec<Stage1Strata>> = Mutex::new(Vec::with_capacity(nt));

        pool.run_workers(|tid, _nt| {
            let start = tid * chunk;
            let end = (start + chunk).min(n);
            if start >= end { return; }
            let take = want.min(end - start);
            let mut heap: std::collections::BinaryHeap<MinItem> = std::collections::BinaryHeap::with_capacity(take + 1);
            let mut t_strata = strata_spec.as_ref().map(|spec| {
                let seed = clock_seed ^ ((tid as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15));
                ThreadStrata::new(*spec, filter, meta, seed)
            });
            scan_sq4_chunk(
                &codes[start..end],
                &scales[start..end],
                meta,
                filter,
                start as u32,
                &sq4q,
                take,
                &mut heap,
                t_strata.as_mut(),
            );
            local_top.lock().unwrap().extend(heap);
            if let Some(st) = t_strata {
                local_strata.lock().unwrap().push(Stage1Strata { counts: st.counts, samples: st.samples });
            }
        });

        let mut merged = local_top.into_inner().unwrap();
        if merged.len() > want {
            merged.select_nth_unstable_by(want - 1, |a, b| b.0.total_cmp(&a.0));
            merged.truncate(want);
        }
        let ids = merged.into_iter().map(|m| m.1).collect();
        let strata = if strata_spec.is_some() {
            let mut rng = XorShift64::from_seed(clock_seed ^ 0xD1B5_4A32_D192_ED03);
            Some(merge_thread_strata(local_strata.into_inner().unwrap(), &mut rng))
        } else {
            calib.map(|_| Stage1Strata::empty())
        };
        Stage1ScanResult { ids, strata }
    }

    /// Exact full-index Stage-1 SQ4-PCA256 threshold scan (zero top-K truncation).
    /// Returns every eligible `(id, prob)` whose calibrated Stage-1 probability is `>= min_prob`.
    #[allow(clippy::too_many_arguments)]
    pub fn stage1_sq4_above_prob(
        &self,
        pool: &ThreadPool,
        use_ctx: bool,
        q_pca: &[f32; PCA_DIMS],
        dot_scale: f32,
        dot_bias: f32,
        min_prob: f32,
        filter: &Stage1Filter<'_>,
    ) -> Vec<(u32, f32)> {
        let codes = if use_ctx { self.ctx_sq4() } else { self.fg_sq4() };
        let scales = if use_ctx { self.ctx_s_hot() } else { self.fg_s_hot() };
        let meta = self.meta();
        let n = codes.len();
        if n == 0 || dot_scale <= 1e-12 {
            return Vec::new();
        }
        let q_max = q_pca[..SQ4_DIMS].iter().fold(0.0f32, |m, &v| m.max(v.abs()));
        if q_max < 1e-12 {
            return Vec::new();
        }
        let q_scale = q_max / 127.0;
        let inv_q = 1.0 / q_scale;
        let mut q_i8 = [0i8; SQ4_DIMS];
        for (dst, &val) in q_i8.iter_mut().zip(&q_pca[..SQ4_DIMS]) {
            *dst = (val * inv_q).round().clamp(-127.0, 127.0) as i8;
        }
        let sq4q = Sq4Query::new(&q_i8);
        let score_a = dot_scale * q_scale;
        let p_clamped = min_prob.clamp(1e-6, 1.0 - 1e-6);
        let raw_cut = ((p_clamped / (1.0 - p_clamped)).ln() - dot_bias) / score_a;

        let nt = pool.num_threads();
        let chunk = n.div_ceil(nt);
        let out: Mutex<Vec<(u32, f32)>> = Mutex::new(Vec::new());
        pool.run_workers(|tid, _nt| {
            let start = tid * chunk;
            let end = (start + chunk).min(n);
            if start >= end { return; }
            let mut local = Vec::new();
            for (idx, (packed, &scale)) in codes[start..end].iter().zip(&scales[start..end]).enumerate() {
                let dot = dot_sq4_256_fast(packed, &sq4q);
                let sc = (dot as f32) * scale;
                if sc >= raw_cut {
                    let id = (start + idx) as u32;
                    if filter.allows(id, meta) {
                        let logit = score_a * sc + dot_bias;
                        let prob = 1.0 / (1.0 + (-logit.clamp(-20.0, 20.0)).exp());
                        local.push((id, prob));
                    }
                }
            }
            if !local.is_empty() {
                out.lock().unwrap().extend(local);
            }
        });
        out.into_inner().unwrap()
    }

    /// Stage 2 dual-view rerank (`fg` + `ctx` in ONE pass!).
    /// Dispatches `QD = 32` parallel `pread`s over interleaved `1,032 B` `PcaRecord`s so cold NVMe
    /// reads run at ~80,000 IOPS (~30x faster than sync mmap) while warm OS-cached reads stay ~1 ms.
    pub fn stage2_rerank_dual(
        &self,
        pool: &ThreadPool,
        ids: &[u32],
        q_fg: &[f32; PCA_DIMS],
        bias_fg: f32,
        q_ctx: &[f32; PCA_DIMS],
        bias_ctx: f32,
    ) -> (Vec<f32>, Vec<f32>) {
        let k = ids.len();
        if k == 0 {
            return (Vec::new(), Vec::new());
        }
        let (qf_i8, qf_s) = quant_query_512(q_fg);
        let (qc_i8, qc_s) = quant_query_512(q_ctx);
        let mut out_f = vec![0.0f32; k];
        let mut out_c = vec![0.0f32; k];
        let pf_ptr = out_f.as_mut_ptr() as usize;
        let pc_ptr = out_c.as_mut_ptr() as usize;

        let base_off = self.hdr.offsets[5];
        let rec_sz = std::mem::size_of::<PcaRecord>() as u64;
        let io_threads = if k >= 512 { 32 } else { pool.num_threads() };
        let chunk = k.div_ceil(io_threads);
        thread::scope(|sc| {
            for ti in 0..io_threads {
                let a = ti * chunk;
                let b = (a + chunk).min(k);
                if a >= b { continue; }
                let ids_sl = &ids[a..b];
                let file_ref = &self.file;
                sc.spawn(move || {
                    let mut raw = [0u8; std::mem::size_of::<PcaRecord>()];
                    let df = unsafe { std::slice::from_raw_parts_mut((pf_ptr as *mut f32).add(a), b - a) };
                    let dc = unsafe { std::slice::from_raw_parts_mut((pc_ptr as *mut f32).add(a), b - a) };
                    for (slot, &id) in ids_sl.iter().enumerate() {
                        let off = base_off + (id as u64) * rec_sz;
                        if file_ref.read_exact_at(&mut raw, off).is_ok() {
                            let rec = unsafe { &*(raw.as_ptr() as *const PcaRecord) };
                            df[slot] = (dot_i8_512(&rec.fg_q, &qf_i8) as f32) * (rec.fg_s * qf_s) + bias_fg;
                            dc[slot] = (dot_i8_512(&rec.ctx_q, &qc_i8) as f32) * (rec.ctx_s * qc_s) + bias_ctx;
                        }
                    }
                });
            }
        });
        (out_f, out_c)
    }

    /// Zero-syscall `mmap` dual-view Stage-2 rerank for candidates already faulted into OS page cache
    /// (used on the 2nd Whitened-QE pass to avoid redundant `pread` syscalls).
    pub fn stage2_rerank_dual_mmap(
        &self,
        pool: &ThreadPool,
        ids: &[u32],
        q_fg: &[f32; PCA_DIMS],
        bias_fg: f32,
        q_ctx: &[f32; PCA_DIMS],
        bias_ctx: f32,
    ) -> (Vec<f32>, Vec<f32>) {
        let k = ids.len();
        if k == 0 {
            return (Vec::new(), Vec::new());
        }
        let (qf_i8, qf_s) = quant_query_512(q_fg);
        let (qc_i8, qc_s) = quant_query_512(q_ctx);
        let mut out_f = vec![0.0f32; k];
        let mut out_c = vec![0.0f32; k];
        let pf_ptr = out_f.as_mut_ptr() as usize;
        let pc_ptr = out_c.as_mut_ptr() as usize;
        let recs = self.pca_records();
        pool.parallel_chunks(k, |a, b| {
            let df = unsafe { std::slice::from_raw_parts_mut((pf_ptr as *mut f32).add(a), b - a) };
            let dc = unsafe { std::slice::from_raw_parts_mut((pc_ptr as *mut f32).add(a), b - a) };
            for (slot, &id) in ids[a..b].iter().enumerate() {
                let rec = &recs[id as usize];
                df[slot] = (dot_i8_512(&rec.fg_q, &qf_i8) as f32) * (rec.fg_s * qf_s) + bias_fg;
                dc[slot] = (dot_i8_512(&rec.ctx_q, &qc_i8) as f32) * (rec.ctx_s * qc_s) + bias_ctx;
            }
        });
        (out_f, out_c)
    }

    /// Zero-syscall `mmap` SIMD multi-query foreground softmax over already-faulted `PcaRecord`s.
    /// Evaluates `softmax_c(tau * (logit_scale * (dot(fg, q_c) + b_c) + logit_bias))[target_idx]`
    /// across `queries` in a single pass (~1.5 ms for 16,000 objects × 7 colors on AVX2/AVX-512BW).
    pub fn stage2_fg_softmax_mmap(
        &self,
        pool: &ThreadPool,
        ids: &[u32],
        queries: &[([f32; PCA_DIMS], f32)],
        target_idx: usize,
        tau: f32,
    ) -> Vec<f32> {
        let k = ids.len();
        if k == 0 || queries.is_empty() || target_idx >= queries.len() {
            return vec![0.0; k];
        }
        let q_quant: Vec<([i8; PCA_DIMS], f32, f32)> = queries
            .iter()
            .map(|(q, b)| {
                let (qi, qs) = quant_query_512(q);
                (qi, qs, *b)
            })
            .collect();
        let ls = self.hdr.logit_scale;
        let lb = self.hdr.logit_bias;
        let mut out = vec![0.0f32; k];
        let out_ptr = out.as_mut_ptr() as usize;
        let recs = self.pca_records();
        pool.parallel_chunks(k, |a, b| {
            let dst = unsafe { std::slice::from_raw_parts_mut((out_ptr as *mut f32).add(a), b - a) };
            let mut logits = [0.0f32; 16];
            let m = q_quant.len().min(16);
            for (slot, &id) in ids[a..b].iter().enumerate() {
                let rec = &recs[id as usize];
                let mut mx = f32::NEG_INFINITY;
                for c in 0..m {
                    let (ref qi, qs, qb) = q_quant[c];
                    let cos = (dot_i8_512(&rec.fg_q, qi) as f32) * (rec.fg_s * qs) + qb;
                    let l = tau * (ls * cos + lb);
                    logits[c] = l;
                    if l > mx { mx = l; }
                }
                let mut sum = 0.0f32;
                for &l in &logits[..m] {
                    sum += (l - mx).exp();
                }
                dst[slot] = (logits[target_idx] - mx).exp() / sum.max(1e-12);
            }
        });
        out
    }

    /// Whitened, L2-normalized `PCA-512` foreground vector (`v_fg[d] / sqrt(eig_fg[d] + WHITEN_SQRT_RIDGE)`).
    pub fn whitened_fg_unit(&self, id: usize) -> [f32; PCA_DIMS] {
        let rec = &self.pca_records()[id];
        let eig = self.eig_fg();
        let mut out = [0.0f32; PCA_DIMS];
        let mut norm2 = 0.0f32;
        for d in 0..PCA_DIMS {
            let v = (rec.fg_q[d] as f32) / (eig[d] + WHITEN_SQRT_RIDGE).sqrt();
            out[d] = v;
            norm2 += v * v;
        }
        let inv = 1.0 / (norm2.sqrt() + 1e-12);
        for v in &mut out {
            *v *= inv;
        }
        out
    }

    /// Evaluate linear hyperplane `dot(w, whitened_fg_unit(id)) + bias` over candidates in parallel.
    pub fn whitened_fg_linear(
        &self,
        pool: &ThreadPool,
        cand: &[u32],
        w: &[f32; PCA_DIMS],
        bias: f32,
    ) -> Vec<f32> {
        if cand.is_empty() {
            return Vec::new();
        }
        let eig = self.eig_fg();
        let mut inv_eig = [0.0f32; PCA_DIMS];
        let mut w_eff = [0.0f32; PCA_DIMS];
        for d in 0..PCA_DIMS {
            let ie = 1.0 / (eig[d] + WHITEN_SQRT_RIDGE);
            inv_eig[d] = ie;
            w_eff[d] = w[d] * ie.sqrt();
        }
        let mut out = vec![0.0f32; cand.len()];
        let out_ptr = out.as_mut_ptr() as usize;
        let recs = self.pca_records();
        pool.parallel_chunks(cand.len(), |a, b| {
            let dst = unsafe { std::slice::from_raw_parts_mut((out_ptr as *mut f32).add(a), b - a) };
            for (slot, &id) in dst.iter_mut().zip(&cand[a..b]) {
                let q = &recs[id as usize].fg_q;
                let mut dot = 0.0f32;
                let mut norm2 = 0.0f32;
                for d in 0..PCA_DIMS {
                    let qf = q[d] as f32;
                    dot += qf * w_eff[d];
                    norm2 += qf * qf * inv_eig[d];
                }
                *slot = dot / (norm2.sqrt() + 1e-12) + bias;
            }
        });
        out
    }

    pub fn pca_vec_fg(&self, id: usize) -> [f32; PCA_DIMS] {
        let rec = &self.pca_records()[id];
        let mut out = [0.0f32; PCA_DIMS];
        for (dst, &q) in out.iter_mut().zip(&rec.fg_q) {
            *dst = (q as f32) * rec.fg_s;
        }
        out
    }

    pub fn pca_vec_ctx(&self, id: usize) -> [f32; PCA_DIMS] {
        let rec = &self.pca_records()[id];
        let mut out = [0.0f32; PCA_DIMS];
        for (dst, &q) in out.iter_mut().zip(&rec.ctx_q) {
            *dst = (q as f32) * rec.ctx_s;
        }
        out
    }

    fn hilbert_cells_in_box(&self, x0: f32, y0: f32, x1: f32, y1: f32) -> Vec<usize> {
        let [bx0, by0, bx1, by1] = self.hdr.bounds_tm35;
        let span_x = (bx1 - bx0).max(1.0);
        let span_y = (by1 - by0).max(1.0);
        let gx0 = (((x0 - bx0) / span_x) * GRID_N as f32).floor().clamp(0.0, (GRID_N - 1) as f32) as u64;
        let gx1 = (((x1 - bx0) / span_x) * GRID_N as f32).floor().clamp(0.0, (GRID_N - 1) as f32) as u64;
        let gy0 = (((y0 - by0) / span_y) * GRID_N as f32).floor().clamp(0.0, (GRID_N - 1) as f32) as u64;
        let gy1 = (((y1 - by0) / span_y) * GRID_N as f32).floor().clamp(0.0, (GRID_N - 1) as f32) as u64;
        let mut cells = Vec::with_capacity(((gx1 - gx0 + 1) * (gy1 - gy0 + 1)) as usize);
        for gy in gy0..=gy1 {
            for gx in gx0..=gx1 {
                cells.push(hilbert_xy2d(GRID_N as u64, gx, gy) as usize);
            }
        }
        cells
    }

    /// `O(1)`-per-cell Hilbert viewport query returning objects overlapping `[x0..x1, y0..y1]` in TM35,
    /// sorted smallest-first so hovering a car or skylight always wins over a surrounding building.
    pub fn viewport_objects(&self, x0: f32, y0: f32, x1: f32, y1: f32, limit: usize) -> Vec<u32> {
        let cells = self.cell_offsets();
        let meta = self.meta();
        let mut out = Vec::with_capacity(limit.min(512));
        for h in self.hilbert_cells_in_box(x0, y0, x1, y1) {
            for id in (cells[h] as usize)..(cells[h + 1] as usize) {
                let m = &meta[id];
                if m.bbox_tm35[2] >= x0 && m.bbox_tm35[0] <= x1 && m.bbox_tm35[3] >= y0 && m.bbox_tm35[1] <= y1 {
                    out.push(id as u32);
                    if out.len() >= limit {
                        out.sort_by(|&a, &b| meta[a as usize].area_m2.total_cmp(&meta[b as usize].area_m2));
                        return out;
                    }
                }
            }
        }
        out.sort_by(|&a, &b| meta[a as usize].area_m2.total_cmp(&meta[b as usize].area_m2));
        out
    }

    /// Exact Hilbert-ordered viewport scan returning `Some(ids)` (in ascending SSD offset order)
    /// when at most `max_count` objects overlap `[x0..x1, y0..y1]`, or `None` immediately when zoomed out.
    pub fn viewport_objects_exact(&self, x0: f32, y0: f32, x1: f32, y1: f32, max_count: usize) -> Option<Vec<u32>> {
        let mut h_cells = self.hilbert_cells_in_box(x0, y0, x1, y1);
        h_cells.sort_unstable();
        h_cells.dedup();
        let cells = self.cell_offsets();
        let meta = self.meta();
        let mut out = Vec::with_capacity(512);
        for h in h_cells {
            let c0 = cells[h] as usize;
            let c1 = cells[h + 1] as usize;
            for (off, m) in meta[c0..c1].iter().enumerate() {
                if m.bbox_tm35[2] >= x0 && m.bbox_tm35[0] <= x1 && m.bbox_tm35[3] >= y0 && m.bbox_tm35[1] <= y1 {
                    if out.len() >= max_count {
                        return None;
                    }
                    out.push((c0 + off) as u32);
                }
            }
        }
        Some(out)
    }

    /// Pick the smallest valid object whose polygon contains TM35 point `(x, y)`, falling back to nearest center.
    pub fn object_at_tm35(&self, x: f32, y: f32, in_border: &[bool]) -> usize {
        let cells = self.cell_offsets();
        let meta = self.meta();
        let allowed = |id: usize| in_border.is_empty() || in_border[id];
        let mut best_hit: Option<(usize, f32)> = None;
        for h in self.hilbert_cells_in_box(x - 100.0, y - 100.0, x + 100.0, y + 100.0) {
            let c0 = cells[h] as usize;
            let c1 = cells[h + 1] as usize;
            for (id, m) in meta[c0..c1].iter().enumerate().map(|(o, m)| (c0 + o, m)) {
                if !allowed(id) {
                    continue;
                }
                let b = m.bbox_tm35;
                if x >= b[0] && x <= b[2] && y >= b[1] && y <= b[3] {
                    let rx = (x - b[0]) / (b[2] - b[0]).max(1e-6);
                    let ry = (b[3] - y) / (b[3] - b[1]).max(1e-6);
                    if point_in_poly_u8(rx, ry, self.poly_u8(id))
                        && best_hit.is_none_or(|(_, a)| m.area_m2 < a)
                    {
                        best_hit = Some((id, m.area_m2));
                    }
                }
            }
        }
        if let Some((id, _)) = best_hit {
            return id;
        }
        let mut best_i = 0usize;
        let mut best_d2 = f32::INFINITY;
        for h in self.hilbert_cells_in_box(x - 200.0, y - 200.0, x + 200.0, y + 200.0) {
            let c0 = cells[h] as usize;
            let c1 = cells[h + 1] as usize;
            for (id, m) in meta[c0..c1].iter().enumerate().map(|(o, m)| (c0 + o, m)) {
                if !allowed(id) {
                    continue;
                }
                let (cx, cy) = m.center();
                let d2 = (cx - x) * (cx - x) + (cy - y) * (cy - y);
                if d2 < best_d2 { best_d2 = d2; best_i = id; }
            }
        }
        best_i
    }
}

fn quant_query_512(q: &[f32; PCA_DIMS]) -> ([i8; PCA_DIMS], f32) {
    let q_max = q.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
    let q_scale = q_max / 127.0 + 1e-12;
    let inv_q = 1.0 / q_scale;
    let mut out = [0i8; PCA_DIMS];
    for d in 0..PCA_DIMS {
        out[d] = (q[d] * inv_q).round().clamp(-127.0, 127.0) as i8;
    }
    (out, q_scale)
}

#[derive(Copy, Clone)]
struct MinItem(f32, u32);
impl PartialEq for MinItem { fn eq(&self, o: &Self) -> bool { self.0 == o.0 } }
impl Eq for MinItem {}
impl PartialOrd for MinItem { fn partial_cmp(&self, o: &Self) -> Option<std::cmp::Ordering> { Some(self.cmp(o)) } }
impl Ord for MinItem {
    fn cmp(&self, o: &Self) -> std::cmp::Ordering { o.0.total_cmp(&self.0) }
}

/// Pre-permuted SQ4-256 query layout so x86 SIMD scans unsigned `[0..15]` nibbles directly
/// via `maddubs_epi16` (no per-object `-7`, `abs`, or `sign`, and `acc16` never overflows `i16`).
struct Sq4Query {
    #[cfg_attr(target_arch = "x86_64", allow(dead_code))]
    q_i8: [i8; SQ4_DIMS],
    #[cfg_attr(not(target_arch = "x86_64"), allow(dead_code))]
    q_lo: [i8; SQ4_DIMS / 2],
    #[cfg_attr(not(target_arch = "x86_64"), allow(dead_code))]
    q_hi: [i8; SQ4_DIMS / 2],
    #[cfg_attr(not(target_arch = "x86_64"), allow(dead_code))]
    bias7: i32,
}

impl Sq4Query {
    fn new(q_i8: &[i8; SQ4_DIMS]) -> Self {
        let mut q_lo = [0i8; SQ4_DIMS / 2];
        let mut q_hi = [0i8; SQ4_DIMS / 2];
        let mut sum = 0i32;
        let mut c = 0usize;
        while c < SQ4_DIMS / 2 {
            for k in 0..16 {
                let lo = q_i8[c * 2 + k];
                let hi = q_i8[c * 2 + 16 + k];
                q_lo[c + k] = lo;
                q_hi[c + k] = hi;
                sum += (lo as i32) + (hi as i32);
            }
            c += 16;
        }
        Self { q_i8: *q_i8, q_lo, q_hi, bias7: 7 * sum }
    }
}

#[derive(Clone, Copy)]
struct StrataSpec {
    raw_cuts: [f32; NUM_STRATA],
    score_a: f32,
    score_b: f32,
    apply_sigmoid: bool,
}

struct ThreadStrata<'a> {
    spec: StrataSpec,
    filter: &'a Stage1Filter<'a>,
    meta: &'a [ObjMeta],
    counts: [usize; NUM_STRATA],
    samples: [Vec<(u32, f32)>; NUM_STRATA],
    rng: XorShift64,
}

impl<'a> ThreadStrata<'a> {
    fn new(spec: StrataSpec, filter: &'a Stage1Filter<'a>, meta: &'a [ObjMeta], seed: u64) -> Self {
        Self {
            spec,
            filter,
            meta,
            counts: [0; NUM_STRATA],
            samples: std::array::from_fn(|_| Vec::new()),
            rng: XorShift64::from_seed(seed),
        }
    }

    #[cold]
    #[inline(never)]
    fn observe(&mut self, id: u32, raw_sc: f32) {
        if !self.filter.allows(id, self.meta) {
            return;
        }
        let cuts = &self.spec.raw_cuts;
        let h = if raw_sc >= cuts[0] {
            0
        } else if raw_sc >= cuts[1] {
            1
        } else if raw_sc >= cuts[2] {
            2
        } else {
            3
        };
        self.counts[h] += 1;
        let n_seen = self.counts[h];
        let slot = if self.samples[h].len() < RESERVOIR_CAP {
            Some(self.samples[h].len())
        } else {
            let j = (self.rng.next_u64() as usize) % n_seen;
            if j < RESERVOIR_CAP { Some(j) } else { None }
        };
        if let Some(pos) = slot {
            let lin = self.spec.score_a * raw_sc + self.spec.score_b;
            let cal = if self.spec.apply_sigmoid {
                1.0 / (1.0 + (-lin.clamp(-20.0, 20.0)).exp())
            } else {
                lin
            };
            if pos == self.samples[h].len() {
                self.samples[h].push((id, cal));
            } else {
                self.samples[h][pos] = (id, cal);
            }
        }
    }
}

/// Exact hypergeometric merge of per-thread without-replacement reservoirs into a single
/// provably uniform without-replacement sample of size `min(sum(counts), RESERVOIR_CAP)`.
fn merge_thread_strata(mut parts: Vec<Stage1Strata>, rng: &mut XorShift64) -> Stage1Strata {
    let mut counts = [0usize; NUM_STRATA];
    let mut samples: [Vec<(u32, f32)>; NUM_STRATA] = std::array::from_fn(|_| Vec::new());
    for h in 0..NUM_STRATA {
        let total: usize = parts.iter().map(|p| p.counts[h]).sum();
        counts[h] = total;
        if total == 0 { continue; }
        let want = total.min(RESERVOIR_CAP);
        let mut rem: Vec<usize> = parts.iter().map(|p| p.counts[h]).collect();
        let mut cur = vec![0usize; parts.len()];
        for p in &mut parts {
            rng.shuffle(&mut p.samples[h]);
        }
        let mut rem_sum = total;
        let mut out = Vec::with_capacity(want);
        for _ in 0..want {
            let mut pick = (rng.next_u64() as usize) % rem_sum;
            let mut chosen_t = 0;
            for (t, &r) in rem.iter().enumerate() {
                if pick < r {
                    chosen_t = t;
                    break;
                }
                pick -= r;
            }
            out.push(parts[chosen_t].samples[h][cur[chosen_t]]);
            cur[chosen_t] += 1;
            rem[chosen_t] -= 1;
            rem_sum -= 1;
        }
        samples[h] = out;
    }
    Stage1Strata { counts, samples }
}

#[cold]
#[inline(never)]
fn push_top_k_cold(
    heap: &mut std::collections::BinaryHeap<MinItem>,
    thresh: &mut f32,
    take: usize,
    sc: f32,
    id: u32,
    filter: &Stage1Filter<'_>,
    meta: &[ObjMeta],
) {
    if !filter.allows(id, meta) {
        return;
    }
    if heap.len() < take {
        heap.push(MinItem(sc, id));
        if heap.len() == take {
            *thresh = heap.peek().unwrap().0;
        }
    } else {
        heap.pop();
        heap.push(MinItem(sc, id));
        *thresh = heap.peek().unwrap().0;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw")]
#[allow(clippy::too_many_arguments)]
unsafe fn scan_sq4_chunk_avx512bw(
    codes: &[[u8; SQ4_DIMS / 2]],
    scales: &[f32],
    meta: &[ObjMeta],
    filter: &Stage1Filter<'_>,
    base_id: u32,
    q: &Sq4Query,
    take: usize,
    heap: &mut std::collections::BinaryHeap<MinItem>,
    mut strata: Option<&mut ThreadStrata<'_>>,
) {
    use std::arch::x86_64::*;
    let mask_lo = _mm512_set1_epi8(0x0F);
    let ones = _mm512_set1_epi16(1);
    let qlo0 = unsafe { _mm512_loadu_si512(q.q_lo.as_ptr() as *const __m512i) };
    let qlo1 = unsafe { _mm512_loadu_si512(q.q_lo.as_ptr().add(64) as *const __m512i) };
    let qhi0 = unsafe { _mm512_loadu_si512(q.q_hi.as_ptr() as *const __m512i) };
    let qhi1 = unsafe { _mm512_loadu_si512(q.q_hi.as_ptr().add(64) as *const __m512i) };
    let bias = q.bias7;
    let cut_lo = strata.as_ref().map_or(f32::INFINITY, |s| s.spec.raw_cuts[NUM_STRATA - 1]);
    let mut thresh = f32::NEG_INFINITY;
    for (idx, (packed, &scale)) in codes.iter().zip(scales).enumerate() {
        let dot = unsafe {
            let p0 = _mm512_loadu_si512(packed.as_ptr() as *const __m512i);
            let p1 = _mm512_loadu_si512(packed.as_ptr().add(64) as *const __m512i);
            let lo0 = _mm512_and_si512(p0, mask_lo);
            let hi0 = _mm512_and_si512(_mm512_srli_epi16(p0, 4), mask_lo);
            let lo1 = _mm512_and_si512(p1, mask_lo);
            let hi1 = _mm512_and_si512(_mm512_srli_epi16(p1, 4), mask_lo);
            let s0 = _mm512_add_epi16(_mm512_maddubs_epi16(lo0, qlo0), _mm512_maddubs_epi16(hi0, qhi0));
            let s1 = _mm512_add_epi16(_mm512_maddubs_epi16(lo1, qlo1), _mm512_maddubs_epi16(hi1, qhi1));
            let acc32 = _mm512_madd_epi16(_mm512_add_epi16(s0, s1), ones);
            _mm512_reduce_add_epi32(acc32) - bias
        };
        let sc = (dot as f32) * scale;
        let id = base_id + idx as u32;
        if sc > thresh {
            push_top_k_cold(heap, &mut thresh, take, sc, id, filter, meta);
        }
        if sc >= cut_lo {
            if let Some(st) = strata.as_deref_mut() {
                st.observe(id, sc);
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments)]
unsafe fn scan_sq4_chunk_avx2(
    codes: &[[u8; SQ4_DIMS / 2]],
    scales: &[f32],
    meta: &[ObjMeta],
    filter: &Stage1Filter<'_>,
    base_id: u32,
    q: &Sq4Query,
    take: usize,
    heap: &mut std::collections::BinaryHeap<MinItem>,
    mut strata: Option<&mut ThreadStrata<'_>>,
) {
    use std::arch::x86_64::*;
    let mask_lo = _mm256_set1_epi8(0x0F);
    let ones = _mm256_set1_epi16(1);
    let qlp = q.q_lo.as_ptr();
    let qhp = q.q_hi.as_ptr();
    let bias = q.bias7;
    let cut_lo = strata.as_ref().map_or(f32::INFINITY, |s| s.spec.raw_cuts[NUM_STRATA - 1]);
    let mut thresh = f32::NEG_INFINITY;
    for (idx, (packed, &scale)) in codes.iter().zip(scales).enumerate() {
        let dot = unsafe {
            let rp = packed.as_ptr();
            let mut acc16 = _mm256_setzero_si256();
            for c in (0..SQ4_DIMS / 2).step_by(32) {
                let p = _mm256_loadu_si256(rp.add(c) as *const __m256i);
                let lo = _mm256_and_si256(p, mask_lo);
                let hi = _mm256_and_si256(_mm256_srli_epi16(p, 4), mask_lo);
                let ql = _mm256_loadu_si256(qlp.add(c) as *const __m256i);
                let qh = _mm256_loadu_si256(qhp.add(c) as *const __m256i);
                let s = _mm256_add_epi16(_mm256_maddubs_epi16(lo, ql), _mm256_maddubs_epi16(hi, qh));
                acc16 = _mm256_add_epi16(acc16, s);
            }
            let acc32 = _mm256_madd_epi16(acc16, ones);
            let hi128 = _mm256_extracti128_si256::<1>(acc32);
            let sum128 = _mm_add_epi32(_mm256_castsi256_si128(acc32), hi128);
            let shuf = _mm_add_epi32(sum128, _mm_srli_si128::<8>(sum128));
            let fin = _mm_add_epi32(shuf, _mm_srli_si128::<4>(shuf));
            _mm_cvtsi128_si32(fin) - bias
        };
        let sc = (dot as f32) * scale;
        let id = base_id + idx as u32;
        if sc > thresh {
            push_top_k_cold(heap, &mut thresh, take, sc, id, filter, meta);
        }
        if sc >= cut_lo {
            if let Some(st) = strata.as_deref_mut() {
                st.observe(id, sc);
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn scan_sq4_chunk(
    codes: &[[u8; SQ4_DIMS / 2]],
    scales: &[f32],
    meta: &[ObjMeta],
    filter: &Stage1Filter<'_>,
    base_id: u32,
    q: &Sq4Query,
    take: usize,
    heap: &mut std::collections::BinaryHeap<MinItem>,
    mut strata: Option<&mut ThreadStrata<'_>>,
) {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx512f") && std::arch::is_x86_feature_detected!("avx512bw") {
            unsafe { scan_sq4_chunk_avx512bw(codes, scales, meta, filter, base_id, q, take, heap, strata); }
            return;
        }
        if std::arch::is_x86_feature_detected!("avx2") {
            unsafe { scan_sq4_chunk_avx2(codes, scales, meta, filter, base_id, q, take, heap, strata); }
            return;
        }
    }
    let cut_lo = strata.as_ref().map_or(f32::INFINITY, |s| s.spec.raw_cuts[NUM_STRATA - 1]);
    let mut thresh = f32::NEG_INFINITY;
    for (idx, (packed, &scale)) in codes.iter().zip(scales).enumerate() {
        let sc = (dot_sq4_256(packed, &q.q_i8) as f32) * scale;
        let id = base_id + idx as u32;
        if sc > thresh {
            push_top_k_cold(heap, &mut thresh, take, sc, id, filter, meta);
        }
        if sc >= cut_lo {
            if let Some(st) = strata.as_deref_mut() {
                st.observe(id, sc);
            }
        }
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "dotprod")]
unsafe fn dot_sq4_256_neon(packed: &[u8; SQ4_DIMS / 2], q_i8: &[i8; SQ4_DIMS]) -> i32 {
    use std::arch::aarch64::*;
    let mask_lo = vdupq_n_u8(0x0F);
    let bias7 = vdupq_n_s8(7);
    let mut s0 = vdupq_n_s32(0);
    let mut s1 = vdupq_n_s32(0);
    let rp = packed.as_ptr();
    let qp = q_i8.as_ptr();
    let mut c = 0usize;
    unsafe {
        while c < SQ4_DIMS / 2 {
            let p = vld1q_u8(rp.add(c));
            let lo = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(p, mask_lo)), bias7);
            let hi = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(p, 4)), bias7);
            s0 = vdotq_s32(s0, lo, vld1q_s8(qp.add(c * 2)));
            s1 = vdotq_s32(s1, hi, vld1q_s8(qp.add(c * 2 + 16)));
            c += 16;
        }
        vaddvq_s32(vaddq_s32(s0, s1))
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw")]
unsafe fn dot_sq4_256_avx512bw(packed: &[u8; SQ4_DIMS / 2], q: &Sq4Query) -> i32 {
    use std::arch::x86_64::*;
    let mask_lo = _mm512_set1_epi8(0x0F);
    let ones = _mm512_set1_epi16(1);
    unsafe {
        let p0 = _mm512_loadu_si512(packed.as_ptr() as *const __m512i);
        let p1 = _mm512_loadu_si512(packed.as_ptr().add(64) as *const __m512i);
        let qlo0 = _mm512_loadu_si512(q.q_lo.as_ptr() as *const __m512i);
        let qlo1 = _mm512_loadu_si512(q.q_lo.as_ptr().add(64) as *const __m512i);
        let qhi0 = _mm512_loadu_si512(q.q_hi.as_ptr() as *const __m512i);
        let qhi1 = _mm512_loadu_si512(q.q_hi.as_ptr().add(64) as *const __m512i);
        let lo0 = _mm512_and_si512(p0, mask_lo);
        let hi0 = _mm512_and_si512(_mm512_srli_epi16(p0, 4), mask_lo);
        let lo1 = _mm512_and_si512(p1, mask_lo);
        let hi1 = _mm512_and_si512(_mm512_srli_epi16(p1, 4), mask_lo);
        let s0 = _mm512_add_epi16(_mm512_maddubs_epi16(lo0, qlo0), _mm512_maddubs_epi16(hi0, qhi0));
        let s1 = _mm512_add_epi16(_mm512_maddubs_epi16(lo1, qlo1), _mm512_maddubs_epi16(hi1, qhi1));
        _mm512_reduce_add_epi32(_mm512_madd_epi16(_mm512_add_epi16(s0, s1), ones)) - q.bias7
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn dot_sq4_256_avx2(packed: &[u8; SQ4_DIMS / 2], q: &Sq4Query) -> i32 {
    use std::arch::x86_64::*;
    let mask_lo = _mm256_set1_epi8(0x0F);
    let ones = _mm256_set1_epi16(1);
    let rp = packed.as_ptr();
    let qlp = q.q_lo.as_ptr();
    let qhp = q.q_hi.as_ptr();
    unsafe {
        let mut acc16 = _mm256_setzero_si256();
        for c in (0..SQ4_DIMS / 2).step_by(32) {
            let p = _mm256_loadu_si256(rp.add(c) as *const __m256i);
            let lo = _mm256_and_si256(p, mask_lo);
            let hi = _mm256_and_si256(_mm256_srli_epi16(p, 4), mask_lo);
            let ql = _mm256_loadu_si256(qlp.add(c) as *const __m256i);
            let qh = _mm256_loadu_si256(qhp.add(c) as *const __m256i);
            let s = _mm256_add_epi16(_mm256_maddubs_epi16(lo, ql), _mm256_maddubs_epi16(hi, qh));
            acc16 = _mm256_add_epi16(acc16, s);
        }
        let acc32 = _mm256_madd_epi16(acc16, ones);
        let hi128 = _mm256_extracti128_si256::<1>(acc32);
        let sum128 = _mm_add_epi32(_mm256_castsi256_si128(acc32), hi128);
        let shuf = _mm_add_epi32(sum128, _mm_srli_si128::<8>(sum128));
        let fin = _mm_add_epi32(shuf, _mm_srli_si128::<4>(shuf));
        _mm_cvtsi128_si32(fin) - q.bias7
    }
}

#[inline(always)]
fn dot_sq4_256_scalar(packed: &[u8; SQ4_DIMS / 2], q_i8: &[i8; SQ4_DIMS]) -> i32 {
    let mut acc = 0i32;
    let mut c = 0usize;
    while c < SQ4_DIMS / 2 {
        for k in 0..16 {
            let b = packed[c + k];
            let lo = (b & 0x0F) as i32 - 7;
            let hi = (b >> 4) as i32 - 7;
            acc += lo * (q_i8[c * 2 + k] as i32) + hi * (q_i8[c * 2 + 16 + k] as i32);
        }
        c += 16;
    }
    acc
}

#[inline(always)]
fn dot_sq4_256_fast(packed: &[u8; SQ4_DIMS / 2], q: &Sq4Query) -> i32 {
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("dotprod") {
            return unsafe { dot_sq4_256_neon(packed, &q.q_i8) };
        }
    }
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx512f") && std::arch::is_x86_feature_detected!("avx512bw") {
            return unsafe { dot_sq4_256_avx512bw(packed, q) };
        }
        if std::arch::is_x86_feature_detected!("avx2") {
            return unsafe { dot_sq4_256_avx2(packed, q) };
        }
    }
    dot_sq4_256_scalar(packed, &q.q_i8)
}

#[inline(always)]
fn dot_sq4_256(packed: &[u8; SQ4_DIMS / 2], q_i8: &[i8; SQ4_DIMS]) -> i32 {
    let q = Sq4Query::new(q_i8);
    dot_sq4_256_fast(packed, &q)
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "dotprod")]
unsafe fn dot_i8_512_neon(a: &[i8], b: &[i8]) -> i32 {
    use std::arch::aarch64::*;
    let mut s0 = vdupq_n_s32(0);
    let mut s1 = vdupq_n_s32(0);
    let mut c = 0usize;
    unsafe {
        while c + 32 <= PCA_DIMS {
            s0 = vdotq_s32(s0, vld1q_s8(a.as_ptr().add(c)), vld1q_s8(b.as_ptr().add(c)));
            s1 = vdotq_s32(s1, vld1q_s8(a.as_ptr().add(c + 16)), vld1q_s8(b.as_ptr().add(c + 16)));
            c += 32;
        }
        vaddvq_s32(vaddq_s32(s0, s1))
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw")]
unsafe fn dot_i8_512_avx512bw(a: &[i8], b: &[i8]) -> i32 {
    use std::arch::x86_64::*;
    let mut acc0 = _mm512_setzero_si512();
    let mut acc1 = _mm512_setzero_si512();
    let mut c = 0usize;
    unsafe {
        while c + 64 <= PCA_DIMS {
            let va0 = _mm512_cvtepi8_epi16(_mm256_loadu_si256(a.as_ptr().add(c) as *const __m256i));
            let vb0 = _mm512_cvtepi8_epi16(_mm256_loadu_si256(b.as_ptr().add(c) as *const __m256i));
            let va1 = _mm512_cvtepi8_epi16(_mm256_loadu_si256(a.as_ptr().add(c + 32) as *const __m256i));
            let vb1 = _mm512_cvtepi8_epi16(_mm256_loadu_si256(b.as_ptr().add(c + 32) as *const __m256i));
            acc0 = _mm512_add_epi32(acc0, _mm512_madd_epi16(va0, vb0));
            acc1 = _mm512_add_epi32(acc1, _mm512_madd_epi16(va1, vb1));
            c += 64;
        }
        _mm512_reduce_add_epi32(_mm512_add_epi32(acc0, acc1))
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn dot_i8_512_avx2(a: &[i8], b: &[i8]) -> i32 {
    use std::arch::x86_64::*;
    let ones = _mm256_set1_epi16(1);
    let mut acc = _mm256_setzero_si256();
    let mut c = 0usize;
    unsafe {
        while c + 32 <= PCA_DIMS {
            let va = _mm256_loadu_si256(a.as_ptr().add(c) as *const __m256i);
            let vb = _mm256_loadu_si256(b.as_ptr().add(c) as *const __m256i);
            let prod16 = _mm256_maddubs_epi16(_mm256_abs_epi8(va), _mm256_sign_epi8(vb, va));
            acc = _mm256_add_epi32(acc, _mm256_madd_epi16(prod16, ones));
            c += 32;
        }
        let hi128 = _mm256_extracti128_si256::<1>(acc);
        let sum128 = _mm_add_epi32(_mm256_castsi256_si128(acc), hi128);
        let shuf = _mm_add_epi32(sum128, _mm_srli_si128::<8>(sum128));
        let fin = _mm_add_epi32(shuf, _mm_srli_si128::<4>(shuf));
        _mm_cvtsi128_si32(fin)
    }
}

#[inline(always)]
fn dot_i8_512_scalar(a: &[i8], b: &[i8]) -> i32 {
    let mut acc = 0i32;
    for (ca, cb) in a.as_chunks::<16>().0.iter().zip(b.as_chunks::<16>().0.iter()) {
        let mut s = 0i32;
        for j in 0..16 { s += (ca[j] as i32) * (cb[j] as i32); }
        acc += s;
    }
    acc
}

#[inline(always)]
fn dot_i8_512(a: &[i8], b: &[i8]) -> i32 {
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("dotprod") {
            return unsafe { dot_i8_512_neon(a, b) };
        }
    }
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx512f") && std::arch::is_x86_feature_detected!("avx512bw") {
            return unsafe { dot_i8_512_avx512bw(a, b) };
        }
        if std::arch::is_x86_feature_detected!("avx2") {
            return unsafe { dot_i8_512_avx2(a, b) };
        }
    }
    dot_i8_512_scalar(a, b)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn simd_dot_sq4_256_matches_scalar_exactly() {
        let mut packed = [0u8; SQ4_DIMS / 2];
        let mut q = [0i8; SQ4_DIMS];
        let mut s = 0x9E37_79B9_7F4A_7C15u64;
        for p in &mut packed {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
            let lo = ((s >> 32) % 15) as u8;
            let hi = ((s >> 40) % 15) as u8;
            *p = lo | (hi << 4);
        }
        for v in &mut q {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
            *v = (((s >> 33) % 255) as i32 - 127) as i8;
        }
        assert_eq!(dot_sq4_256(&packed, &q), dot_sq4_256_scalar(&packed, &q));
        #[cfg(target_arch = "x86_64")]
        {
            let sq = Sq4Query::new(&q);
            if std::arch::is_x86_feature_detected!("avx2") {
                assert_eq!(unsafe { dot_sq4_256_avx2(&packed, &sq) }, dot_sq4_256_scalar(&packed, &q));
            }
            if std::arch::is_x86_feature_detected!("avx512f") && std::arch::is_x86_feature_detected!("avx512bw") {
                assert_eq!(unsafe { dot_sq4_256_avx512bw(&packed, &sq) }, dot_sq4_256_scalar(&packed, &q));
            }
        }
    }

    #[test]
    fn simd_dot_i8_512_matches_scalar_exactly() {
        let mut a = [0i8; PCA_DIMS];
        let mut b = [0i8; PCA_DIMS];
        let mut s = 0xD1B5_4A32_D192_ED03u64;
        for (x, y) in a.iter_mut().zip(b.iter_mut()) {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
            *x = (((s >> 33) % 255) as i32 - 127) as i8;
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
            *y = (((s >> 33) % 255) as i32 - 127) as i8;
        }
        assert_eq!(dot_i8_512(&a, &b), dot_i8_512_scalar(&a, &b));
    }

    #[test]
    fn merge_thread_strata_exact_counts_and_uniform_without_replacement() {
        let chunk_sizes = [15usize, 0, 1200, 385]; // total = 1600
        let total: usize = chunk_sizes.iter().sum();
        let mut chunk_hits = [0usize; 4];
        let trials = 400;
        let mut rng = XorShift64::from_seed(42);

        for t in 0..trials {
            let mut base = 0u32;
            let mut parts = Vec::new();
            for (ci, &sz) in chunk_sizes.iter().enumerate() {
                let mut ts = ThreadStrata::new(
                    StrataSpec {
                        raw_cuts: [3.0, 2.0, 1.0, 0.0],
                        score_a: 1.0,
                        score_b: 0.0,
                        apply_sigmoid: false,
                    },
                    &Stage1Filter::NONE,
                    &[],
                    (t as u64 + 1) * 1009 + ci as u64,
                );
                for k in 0..sz {
                    ts.observe(base + k as u32, 3.5);
                }
                base += sz as u32;
                parts.push(Stage1Strata { counts: ts.counts, samples: ts.samples });
            }
            let merged = merge_thread_strata(parts, &mut rng);
            assert_eq!(merged.counts[0], total);
            assert_eq!(merged.samples[0].len(), RESERVOIR_CAP);

            let mut uniq = std::collections::HashSet::new();
            for &(id, _) in &merged.samples[0] {
                assert!(uniq.insert(id), "duplicate ID {id} in without-replacement sample");
                if id < 15 { chunk_hits[0] += 1; }
                else if id < 15 + 1200 { chunk_hits[2] += 1; }
                else { chunk_hits[3] += 1; }
            }
        }
        assert_eq!(chunk_hits[1], 0);
        let draws = (trials * RESERVOIR_CAP) as f64;
        for ci in [0usize, 2, 3] {
            let expected = (chunk_sizes[ci] as f64) / (total as f64);
            let observed = (chunk_hits[ci] as f64) / draws;
            assert!(
                (observed - expected).abs() < 0.008,
                "chunk {ci}: expected {expected:.4}, got {observed:.4}"
            );
        }
    }

    #[test]
    fn thread_strata_respects_filter_and_band_cuts() {
        let meta: Vec<ObjMeta> = (0..6)
            .map(|i| ObjMeta {
                bbox_tm35: [0.0, 0.0, 4.0, 4.0],
                area_m2: (i as f32 + 1.0) * 10.0, // 10, 20, 30, 40, 50, 60
                rarity_x100: 100,
                sam_iou_u8: 220,
                flags: 0,
            })
            .collect();
        let border = [true, false, true, true, true, true];
        let exclude = [4u32];
        let filter = Stage1Filter {
            in_border: &border,
            min_area: 15.0,
            max_area: 55.0,
            exclude: &exclude,
        };
        let mut ts = ThreadStrata::new(
            StrataSpec {
                raw_cuts: [1.386, 0.0, -1.099, -1.992],
                score_a: 1.0,
                score_b: 0.0,
                apply_sigmoid: true,
            },
            &filter,
            &meta,
            7,
        );
        // id 0: area 10 (<15, filtered); id 1: out of border; id 2: area 30 -> S1;
        // id 3: area 40 -> S2; id 4: excluded; id 5: area 60 (>55, filtered)
        for (id, sc) in [(0, 2.0), (1, 2.0), (2, 2.0), (3, 0.5), (4, 2.0), (5, 2.0)] {
            ts.observe(id, sc);
        }
        assert_eq!(ts.counts, [1, 1, 0, 0]);
        assert_eq!(ts.samples[0][0].0, 2);
        assert!(ts.samples[0][0].1 > 0.80);
        assert_eq!(ts.samples[1][0].0, 3);
        assert!(ts.samples[1][0].1 > 0.50 && ts.samples[1][0].1 < 0.80);
    }
}
