//! Neyman-stratified human-in-the-loop object counting (zero VLM, exact 95% CIs).
//!
//! Owns the stratified sampling sessions (`CountStore`) and deterministic PRNG (`XorShift64`),
//! reading finished query rankings without coupling to vector retrieval or HTTP serialization.

use crate::cfobj::{NUM_STRATA, ObjMeta, Stage1Strata};
use std::collections::{HashMap, VecDeque};
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};

pub const PROB_STRATA_META: [(&str, &str, f32, f32, usize); NUM_STRATA] = [
    ("S1", "≥80%", 0.80, 1.01, 5),
    ("S2", "50–80%", 0.50, 0.80, 5),
    ("S3", "25–50%", 0.25, 0.50, 5),
    ("S4", "12–25%", 0.12, 0.25, 5),
];

pub const Z_STRATA_META: [(&str, &str, f32, usize); NUM_STRATA] = [
    ("S1", "≥5.5σ", 5.5, 5),
    ("S2", "4.5–5.5σ", 4.5, 5),
    ("S3", "3.8–4.5σ", 3.8, 5),
    ("S4", "3.2–3.8σ", 3.2, 5),
];

#[derive(Clone, Debug)]
pub struct StratumInfo {
    pub name: String,
    pub label: String,
    pub n_total: usize,
    pub remaining: usize,
}

#[derive(Clone, Debug)]
pub struct CountDrawnItem {
    pub stratum: String,
    pub id: usize,
    pub area: f32,
    pub score: f32,
    pub prob: Option<f32>,
}

#[derive(Clone, Debug)]
pub struct CountInitResponse {
    pub sid: String,
    pub query: String,
    pub n_objects: usize,
    pub pool_total: usize,
    pub pool_kind: String,
    pub is_prob: bool,
    pub strata: Vec<StratumInfo>,
    pub drawn: Vec<CountDrawnItem>,
}

#[derive(Clone, Debug)]
pub struct CountDrawResponse {
    pub drawn: Vec<CountDrawnItem>,
    pub remaining: Vec<(String, usize)>,
}

struct CountStratum {
    name: String,
    label: String,
    n_total: usize,           // exact population N_h (can exceed samples.len() for Stage-1 reservoirs)
    samples: Vec<(u32, f32)>, // uniform without-replacement shuffled draw pool
    cursor: usize,
}

struct CountSession {
    csid: String,
    is_prob: bool,
    strata: Vec<CountStratum>,
}

/// Thread-safe ring buffer of active stratified counting sessions.
pub struct CountStore {
    sessions: Mutex<VecDeque<CountSession>>,
    seq: AtomicU64,
}

impl Default for CountStore {
    fn default() -> Self {
        Self::new()
    }
}

impl CountStore {
    pub fn new() -> Self {
        Self {
            sessions: Mutex::new(VecDeque::new()),
            seq: AtomicU64::new(1),
        }
    }

    pub fn init(
        &self,
        label: String,
        is_prob: bool,
        ids: &[u32],
        scores: &[f32],
        s1_strata: Option<&Stage1Strata>,
        meta: &[ObjMeta],
    ) -> CountInitResponse {
        let mut rng = XorShift64::from_clock();
        let mut strata = Vec::new();
        let mut draw_plan = Vec::new();

        if let Some(s1) = s1_strata {
            // Uncapped Stage-1 streaming reservoir strata (exact N_h across all objects in RAM).
            for h in 0..NUM_STRATA {
                let n_total = s1.counts[h];
                if n_total == 0 || s1.samples[h].is_empty() { continue; }
                let (name, lbl, dn) = if is_prob {
                    let (nm, lb, _, _, d) = PROB_STRATA_META[h];
                    (nm, lb, d)
                } else {
                    let (nm, lb, _, d) = Z_STRATA_META[h];
                    (nm, lb, d)
                };
                let mut samples = s1.samples[h].clone();
                rng.shuffle(&mut samples);
                strata.push(CountStratum {
                    name: name.into(),
                    label: lbl.into(),
                    n_total,
                    samples,
                    cursor: 0,
                });
                draw_plan.push(dn);
            }
        } else if is_prob {
            for (name, lbl, lo, hi, dn) in PROB_STRATA_META {
                let mut samples: Vec<(u32, f32)> = ids
                    .iter()
                    .zip(scores)
                    .filter(|&(_, &s)| s >= lo && s < hi)
                    .map(|(&id, &s)| (id, s))
                    .collect();
                if samples.is_empty() { continue; }
                let n_total = samples.len();
                rng.shuffle(&mut samples);
                strata.push(CountStratum { name: name.into(), label: lbl.into(), n_total, samples, cursor: 0 });
                draw_plan.push(dn);
            }
        } else {
            let mut pos = 0usize;
            for (si, (bsz, dn)) in [(200usize, 6usize), (600, 6), (1800, 5), (4000, 3)].iter().enumerate() {
                if pos >= ids.len() { break; }
                let end = (pos + bsz).min(ids.len());
                let mut samples: Vec<(u32, f32)> = ids[pos..end].iter().copied().zip(scores[pos..end].iter().copied()).collect();
                let n_total = samples.len();
                let lbl = format!("{:.1}–{:.1}σ", scores[end - 1], scores[pos]);
                rng.shuffle(&mut samples);
                strata.push(CountStratum { name: format!("S{}", si + 1), label: lbl, n_total, samples, cursor: 0 });
                draw_plan.push(*dn);
                pos = end;
            }
        }

        let mut drawn = Vec::new();
        for (st, &dn) in strata.iter_mut().zip(&draw_plan) {
            let c1 = st.samples.len().min(dn);
            st.cursor = c1;
            for &(id, sv) in &st.samples[..c1] {
                let oi = id as usize;
                drawn.push(CountDrawnItem {
                    stratum: st.name.clone(),
                    id: oi,
                    area: (meta[oi].area_m2 * 10.0).round() * 0.1,
                    score: sv,
                    prob: if is_prob { Some(sv) } else { None },
                });
            }
        }

        let strata_info: Vec<StratumInfo> = strata
            .iter()
            .map(|s| StratumInfo {
                name: s.name.clone(),
                label: s.label.clone(),
                n_total: s.n_total,
                remaining: s.samples.len() - s.cursor,
            })
            .collect();

        let pool_total: usize = strata_info.iter().map(|s| s.n_total).sum();
        let pool_kind = if s1_strata.is_some() { "stage1" } else { "stage2" }.to_string();
        let csid = format!("oc_{}", self.seq.fetch_add(1, Ordering::Relaxed));
        let resp = CountInitResponse {
            sid: csid.clone(),
            query: label,
            n_objects: meta.len(),
            pool_total,
            pool_kind,
            is_prob,
            strata: strata_info,
            drawn,
        };
        let mut cs = self.sessions.lock().unwrap();
        cs.push_back(CountSession { csid, is_prob, strata });
        while cs.len() > 16 { cs.pop_front(); }
        resp
    }

    pub fn draw(&self, csid: &str, alloc: &HashMap<String, usize>, meta: &[ObjMeta]) -> Option<CountDrawResponse> {
        let mut cs = self.sessions.lock().unwrap();
        let sess = cs.iter_mut().find(|s| s.csid == csid)?;
        let mut drawn = Vec::new();
        for st in &mut sess.strata {
            let want = alloc.get(&st.name).copied().unwrap_or(0);
            let c0 = st.cursor;
            let c1 = (c0 + want).min(st.samples.len());
            st.cursor = c1;
            for &(id, sv) in &st.samples[c0..c1] {
                let oi = id as usize;
                drawn.push(CountDrawnItem {
                    stratum: st.name.clone(),
                    id: oi,
                    area: (meta[oi].area_m2 * 10.0).round() * 0.1,
                    score: sv,
                    prob: if sess.is_prob { Some(sv) } else { None },
                });
            }
        }
        let remaining = sess.strata.iter().map(|s| (s.name.clone(), s.samples.len() - s.cursor)).collect();
        Some(CountDrawResponse { drawn, remaining })
    }
}

/// Fast non-cryptographic PRNG used for stratified sampling and active-learning tile draws.
pub struct XorShift64(u64);

impl XorShift64 {
    pub fn from_clock() -> Self {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos() as u64)
            .unwrap_or(0x9E37_79B9_7F4A_7C15);
        Self::from_seed(nanos)
    }

    pub fn from_seed(seed: u64) -> Self {
        // SplitMix64 finalizer so sequential thread seeds never correlate and state is never 0.
        let mut z = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        Self(if z == 0 { 0xA076_1D64_78BD_642F } else { z })
    }

    pub fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }

    pub fn shuffle<T>(&mut self, slice: &mut [T]) {
        for i in (1..slice.len()).rev() {
            let j = (self.next_u64() as usize) % (i + 1);
            slice.swap(i, j);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn dummy_meta(n: usize) -> Vec<ObjMeta> {
        (0..n)
            .map(|i| ObjMeta {
                bbox_tm35: [0.0, 0.0, 4.0, 3.0],
                area_m2: 12.0 + (i % 5) as f32,
                rarity_x100: 100,
                sam_iou_u8: 220,
                flags: 0,
            })
            .collect()
    }

    #[test]
    fn count_store_uses_exact_stage1_population_and_reservoir_draws() {
        let meta = dummy_meta(100);
        let store = CountStore::new();
        let s1 = Stage1Strata {
            counts: [1_200, 8_400, 22_000, 0],
            samples: [
                (0..20).map(|i| (i as u32, 0.90)).collect(),
                (20..40).map(|i| (i as u32, 0.65)).collect(),
                (40..50).map(|i| (i as u32, 0.35)).collect(),
                Vec::new(),
            ],
        };
        let init = store.init("bright red car".into(), true, &[], &[], Some(&s1), &meta);
        assert_eq!(init.strata.len(), 3);
        assert_eq!(init.pool_total, 1_200 + 8_400 + 22_000);
        assert_eq!(init.pool_kind, "stage1");
        assert_eq!(init.strata[0].n_total, 1_200);
        assert_eq!(init.strata[0].remaining, 20 - 5);
        assert_eq!(init.strata[1].n_total, 8_400);
        assert_eq!(init.strata[1].remaining, 20 - 5);
        assert_eq!(init.strata[2].n_total, 22_000);
        assert_eq!(init.strata[2].remaining, 10 - 5);
        assert_eq!(init.drawn.len(), 5 + 5 + 5);

        let mut alloc = HashMap::new();
        alloc.insert("S3".to_string(), 10); // request more than remaining (5)
        let draw = store.draw(&init.sid, &alloc, &meta).unwrap();
        assert_eq!(draw.drawn.len(), 5);
        assert_eq!(draw.remaining.iter().find(|(k, _)| k == "S3").unwrap().1, 0);
    }
}
