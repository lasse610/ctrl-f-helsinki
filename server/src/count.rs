//! Neyman-stratified human-in-the-loop object counting (zero VLM, exact 95% CIs).
//!
//! Owns the stratified sampling sessions (`CountStore`) and deterministic PRNG (`XorShift64`),
//! reading finished query rankings without coupling to vector retrieval or HTTP serialization.

use crate::cfobj::ObjMeta;
use std::collections::{HashMap, VecDeque};
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};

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
    perm: Vec<usize>, // indices into CountSession.ids
    cursor: usize,
}

struct CountSession {
    csid: String,
    is_prob: bool,
    ids: Vec<u32>,
    scores: Vec<f32>,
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
        ids: Vec<u32>,
        scores: Vec<f32>,
        meta: &[ObjMeta],
    ) -> CountInitResponse {
        let mut rng = XorShift64::from_clock();
        let mut strata = Vec::new();
        let mut draw_plan = Vec::new();

        if is_prob {
            for (name, lbl, lo, hi, dn) in [
                ("S1", "≥80%", 0.80f32, 1.01f32, 6usize),
                ("S2", "50–80%", 0.50, 0.80, 6),
                ("S3", "25–50%", 0.25, 0.50, 5),
                ("S4", "12–25%", 0.12, 0.25, 3),
            ] {
                let mut perm: Vec<usize> = scores
                    .iter()
                    .enumerate()
                    .filter(|&(_, &s)| s >= lo && s < hi)
                    .map(|(k, _)| k)
                    .collect();
                if perm.is_empty() { continue; }
                rng.shuffle(&mut perm);
                strata.push(CountStratum { name: name.into(), label: lbl.into(), perm, cursor: 0 });
                draw_plan.push(dn);
            }
        } else {
            let mut pos = 0usize;
            for (si, (bsz, dn)) in [(200usize, 6usize), (600, 6), (1800, 5), (4000, 3)].iter().enumerate() {
                if pos >= ids.len() { break; }
                let end = (pos + bsz).min(ids.len());
                let mut perm: Vec<usize> = (pos..end).collect();
                let lbl = format!("{:.1}–{:.1}σ", scores[end - 1], scores[pos]);
                rng.shuffle(&mut perm);
                strata.push(CountStratum { name: format!("S{}", si + 1), label: lbl, perm, cursor: 0 });
                draw_plan.push(*dn);
                pos = end;
            }
        }

        let mut drawn = Vec::new();
        for (st, &dn) in strata.iter_mut().zip(&draw_plan) {
            let c1 = st.perm.len().min(dn);
            st.cursor = c1;
            for &k in &st.perm[..c1] {
                let oi = ids[k] as usize;
                let sv = scores[k];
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
                n_total: s.perm.len(),
                remaining: s.perm.len() - s.cursor,
            })
            .collect();

        let csid = format!("oc_{}", self.seq.fetch_add(1, Ordering::Relaxed));
        let resp = CountInitResponse {
            sid: csid.clone(),
            query: label,
            n_objects: meta.len(),
            strata: strata_info,
            drawn,
        };
        let mut cs = self.sessions.lock().unwrap();
        cs.push_back(CountSession { csid, is_prob, ids, scores, strata });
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
            let c1 = (c0 + want).min(st.perm.len());
            st.cursor = c1;
            for &k in &st.perm[c0..c1] {
                let oi = sess.ids[k] as usize;
                let sv = sess.scores[k];
                drawn.push(CountDrawnItem {
                    stratum: st.name.clone(),
                    id: oi,
                    area: (meta[oi].area_m2 * 10.0).round() * 0.1,
                    score: sv,
                    prob: if sess.is_prob { Some(sv) } else { None },
                });
            }
        }
        let remaining = sess.strata.iter().map(|s| (s.name.clone(), s.perm.len() - s.cursor)).collect();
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
        Self(nanos ^ 0xA076_1D64_78BD_642F)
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
