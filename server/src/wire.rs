//! HTTP wire serialization & lightweight request parsing (zero `serde_json`).
//!
//! Owns all JSON and compact binary wire formats (`specs/FORMATS.md` Section 5) so `main.rs`
//! stays a thin router and `engine.rs` stays completely unaware of HTTP framing.

use crate::count::{CountDrawResponse, CountDrawnItem, CountInitResponse};
use crate::engine::{EngineConfigInfo, MatchItem, SearchRequest, SearchResponse};
use crate::http::{JsonBuf, Request};
use std::collections::HashMap;
use std::fmt::Write as _;

pub fn parse_search_req(req: &Request) -> SearchRequest {
    SearchRequest {
        text: req.get("text").unwrap_or("").to_string(),
        pos_ids: req.get_all_usize("p"),
        neg_ids: req.get_all_usize("n"),
        use_qe: req.get("qe").unwrap_or("1") != "0",
        rare: req.get("rare").unwrap_or("0") == "1",
        min_area: req.get_f32("minA").unwrap_or(0.0),
        max_area: req.get_f32("maxA").unwrap_or(1e9),
    }
}

/// Parse `[[lon,lat],[lon,lat],...]` polygon JSON without external dependencies.
pub fn parse_border_json(raw: &str) -> Vec<[f64; 2]> {
    let mut nums = Vec::new();
    let mut cur = String::new();
    for ch in raw.chars() {
        if ch.is_ascii_digit() || ch == '.' || ch == '-' || ch == 'e' || ch == 'E' || ch == '+' {
            cur.push(ch);
        } else if !cur.is_empty() {
            if let Ok(v) = cur.parse::<f64>() { nums.push(v); }
            cur.clear();
        }
    }
    if !cur.is_empty() {
        if let Ok(v) = cur.parse::<f64>() { nums.push(v); }
    }
    nums.as_chunks::<2>().0.iter().map(|&[a, b]| [a, b]).collect()
}

/// Parse tiny flat JSON object like `{"S1":4,"S2":6}` for `/count_draw`.
pub fn parse_simple_alloc(raw: &str) -> HashMap<String, usize> {
    let mut out = HashMap::new();
    let trimmed = raw.trim().trim_start_matches('{').trim_end_matches('}');
    for entry in trimmed.split(',') {
        if let Some((k, v)) = entry.split_once(':') {
            let key = k.trim().trim_matches('"').to_string();
            if let Ok(val) = v.trim().parse::<usize>() {
                out.insert(key, val);
            }
        }
    }
    out
}

pub fn serialize_config(cfg: &EngineConfigInfo, self_hosted_max_z: u32, border_raw: Option<&str>) -> String {
    let b = cfg.bounds_wgs;
    let mut jb = JsonBuf::with_capacity(border_raw.map_or(256, |s| s.len() + 256));
    let _ = write!(
        jb.0,
        "{{\"bounds\":[{:.6},{:.6},{:.6},{:.6}],\"nObjects\":{},\"nCoarse\":{},\"hasPoly\":true,\"year\":{},\"border\":",
        b[0], b[1], b[2], b[3], cfg.n_objects, cfg.n_coarse, cfg.year
    );
    match border_raw { Some(s) => jb.raw(s.trim()), None => jb.raw("null") }
    let _ = write!(
        jb.0,
        ",\"selfHostedMaxZ\":{self_hosted_max_z},\"model\":\"siglip2-large-pure-rust\",\"device\":\"rust-0crate-cpu\"}}"
    );
    jb.finish()
}

pub fn serialize_match_item(it: &MatchItem) -> String {
    let mut jb = JsonBuf::with_capacity(512);
    write_match_item(&mut jb, it, true);
    jb.finish()
}

pub fn serialize_viewport_polys(objs: &[MatchItem]) -> String {
    let mut jb = JsonBuf::with_capacity(objs.len() * 320 + 16);
    jb.raw("{\"objects\":[");
    for (i, o) in objs.iter().enumerate() {
        if i > 0 { jb.raw(","); }
        write_match_item(&mut jb, o, true);
    }
    jb.raw("]}");
    jb.finish()
}

/// Pure binary `/viewport_polys.bin` (`~60 B/obj`, 7.7x smaller than JSON):
/// repeated `[id:u32, lon:f32, lat:f32, area:f32, x0:f32, y0:f32, x1:f32, y1:f32, nv:u8, poly_q:u8[2*nv]]`.
pub fn serialize_viewport_polys_bin(objs: &[MatchItem]) -> Vec<u8> {
    let mut out = Vec::with_capacity(objs.len() * 64);
    for o in objs {
        out.extend_from_slice(&(o.id as u32).to_le_bytes());
        out.extend_from_slice(&(o.lon as f32).to_le_bytes());
        out.extend_from_slice(&(o.lat as f32).to_le_bytes());
        out.extend_from_slice(&o.area.to_le_bytes());
        for &v in &o.bbox_wgs {
            out.extend_from_slice(&(v as f32).to_le_bytes());
        }
        push_quant_poly(&mut out, o);
    }
    out
}

/// Pure binary `/view_matches_bin` (`~68 B/obj`, 7.2x smaller than JSON):
/// repeated `[id:u32, lon:f32, lat:f32, area:f32, score:f32, prob:f32 (NaN=None), x0:f32, y0:f32, x1:f32, y1:f32, nv:u8, poly_q:u8[2*nv]]`.
pub fn serialize_view_matches_bin(items: &[MatchItem]) -> Vec<u8> {
    let mut out = Vec::with_capacity(items.len() * 72);
    for o in items {
        out.extend_from_slice(&(o.id as u32).to_le_bytes());
        out.extend_from_slice(&(o.lon as f32).to_le_bytes());
        out.extend_from_slice(&(o.lat as f32).to_le_bytes());
        out.extend_from_slice(&o.area.to_le_bytes());
        out.extend_from_slice(&o.score.to_le_bytes());
        out.extend_from_slice(&o.prob.unwrap_or(f32::NAN).to_le_bytes());
        for &v in &o.bbox_wgs {
            out.extend_from_slice(&(v as f32).to_le_bytes());
        }
        push_quant_poly(&mut out, o);
    }
    out
}

pub fn serialize_search(r: &SearchResponse) -> String {
    let mut jb = JsonBuf::with_capacity(r.candidates.len() * 340 + r.heat.len() * 24 + 512);
    write_search_json(&mut jb, r, true, true);
    jb.finish()
}

/// Hybrid binary `/search_bin` (3.4x smaller raw, zero float inflation for heat & polygons):
/// `[meta_len:u32, n_heat:u32, poly_len:u32][meta_json][heat_hdr:6*f32 (if n_heat>0)][heat:n_heat*5B][poly_bytes]`.
pub fn serialize_search_bin(r: &SearchResponse) -> Vec<u8> {
    let mut jb = JsonBuf::with_capacity(r.candidates.len() * 140 + 512);
    write_search_json(&mut jb, r, false, false);
    let meta = jb.finish();

    let mut poly_buf = Vec::with_capacity(r.candidates.len() * 28);
    for c in &r.candidates {
        push_quant_poly(&mut poly_buf, c);
    }

    let n_heat = r.heat.len();
    let heat_bytes = if n_heat > 0 { 24 + n_heat * 5 } else { 0 };
    let mut out = Vec::with_capacity(12 + meta.len() + heat_bytes + poly_buf.len());
    out.extend_from_slice(&(meta.len() as u32).to_le_bytes());
    out.extend_from_slice(&(n_heat as u32).to_le_bytes());
    out.extend_from_slice(&(poly_buf.len() as u32).to_le_bytes());
    out.extend_from_slice(meta.as_bytes());

    if n_heat > 0 {
        let (mut l0, mut l1) = (f32::INFINITY, f32::NEG_INFINITY);
        let (mut a0, mut a1) = (f32::INFINITY, f32::NEG_INFINITY);
        let (mut s0, mut s1) = (f32::INFINITY, f32::NEG_INFINITY);
        for &[lo, la, sc] in &r.heat {
            l0 = l0.min(lo); l1 = l1.max(lo);
            a0 = a0.min(la); a1 = a1.max(la);
            s0 = s0.min(sc); s1 = s1.max(sc);
        }
        for v in [l0, a0, l1, a1, s0, s1] {
            out.extend_from_slice(&v.to_le_bytes());
        }
        let inv_l = 65535.0 / (l1 - l0).max(1e-9);
        let inv_a = 65535.0 / (a1 - a0).max(1e-9);
        let inv_s = 255.0 / (s1 - s0).max(1e-9);
        for &[lo, la, sc] in &r.heat {
            let qx = ((lo - l0) * inv_l).round().clamp(0.0, 65535.0) as u16;
            let qy = ((la - a0) * inv_a).round().clamp(0.0, 65535.0) as u16;
            let qs = ((sc - s0) * inv_s).round().clamp(0.0, 255.0) as u8;
            out.extend_from_slice(&qx.to_le_bytes());
            out.extend_from_slice(&qy.to_le_bytes());
            out.push(qs);
        }
    }
    out.extend_from_slice(&poly_buf);
    out
}

pub fn serialize_view_matches(items: &[MatchItem], elapsed_ms: f64) -> String {
    let mut jb = JsonBuf::with_capacity(items.len() * 320 + 64);
    jb.raw("{\"candidates\":[");
    for (i, it) in items.iter().enumerate() {
        if i > 0 { jb.raw(","); }
        write_match_item(&mut jb, it, true);
    }
    let _ = write!(jb.0, "],\"ms\":{elapsed_ms:.2}}}");
    jb.finish()
}

pub fn serialize_count_init(ci: &CountInitResponse) -> String {
    let mut jb = JsonBuf::with_capacity(4096);
    jb.raw("{\"sid\":"); jb.str(&ci.sid);
    jb.raw(",\"query\":"); jb.str(&ci.query);
    let _ = write!(
        jb.0,
        ",\"n_objects\":{},\"pool_total\":{},\"is_prob\":{},\"pool_kind\":",
        ci.n_objects, ci.pool_total, ci.is_prob
    );
    jb.str(&ci.pool_kind);
    jb.raw(",\"strata\":[");
    for (i, s) in ci.strata.iter().enumerate() {
        if i > 0 { jb.raw(","); }
        jb.raw("{\"name\":"); jb.str(&s.name);
        jb.raw(",\"label\":"); jb.str(&s.label);
        let _ = write!(jb.0, ",\"N\":{},\"remaining\":{}}}", s.n_total, s.remaining);
    }
    jb.raw("],\"drawn\":[");
    for (i, d) in ci.drawn.iter().enumerate() {
        if i > 0 { jb.raw(","); }
        write_drawn_item(&mut jb, d);
    }
    jb.raw("]}");
    jb.finish()
}

pub fn serialize_count_draw(cd: &CountDrawResponse) -> String {
    let mut jb = JsonBuf::with_capacity(2048);
    jb.raw("{\"drawn\":[");
    for (i, d) in cd.drawn.iter().enumerate() {
        if i > 0 { jb.raw(","); }
        write_drawn_item(&mut jb, d);
    }
    jb.raw("],\"remaining\":{");
    for (i, (k, v)) in cd.remaining.iter().enumerate() {
        if i > 0 { jb.raw(","); }
        jb.str(k);
        let _ = write!(jb.0, ":{v}");
    }
    jb.raw("}}");
    jb.finish()
}

fn write_search_json(jb: &mut JsonBuf, r: &SearchResponse, include_poly: bool, include_heat: bool) {
    jb.raw("{\"sid\":"); jb.str(&r.sid);
    jb.raw(",\"mode\":"); jb.str(&r.mode);
    let _ = write!(
        jb.0,
        ",\"year\":{},\"is_prob\":{},\"ms\":{:.1},\"n_objects\":{},\"total_matches\":{},\"suggested_th\":{:.2},\"min_score\":{:.3},\"max_score\":{:.3},\"candidates\":[",
        r.year, r.is_prob, r.ms, r.n_objects, r.total_matches, r.suggested_th, r.min_score, r.max_score
    );
    for (i, c) in r.candidates.iter().enumerate() {
        if i > 0 { jb.raw(","); }
        write_match_item(jb, c, include_poly);
    }
    jb.raw("],\"anchors\":[");
    for (i, a) in r.anchors.iter().enumerate() {
        if i > 0 { jb.raw(","); }
        write_match_item(jb, a, true);
    }
    jb.raw("],\"join\":");
    match &r.join {
        Some(j) => {
            jb.raw("{\"rel\":"); jb.str(j.rel);
            let _ = write!(jb.0, ",\"dist_m\":{:.1},\"lhs\":", j.dist_m);
            jb.str(&j.lhs); jb.raw(",\"rhs\":"); jb.str(&j.rhs); jb.raw("}");
        }
        None => jb.raw("null"),
    }
    if include_heat {
        jb.raw(",\"heat\":[");
        for (i, h) in r.heat.iter().enumerate() {
            if i > 0 { jb.raw(","); }
            let _ = write!(jb.0, "[{:.4},{:.4},{:.2}]", h[0], h[1], h[2]);
        }
        jb.raw("]");
    }
    jb.raw("}");
}

fn write_match_item(jb: &mut JsonBuf, it: &MatchItem, include_poly: bool) {
    let _ = write!(
        jb.0,
        "{{\"id\":{},\"lon\":{:.6},\"lat\":{:.6},\"bbox_wgs\":[{:.6},{:.6},{:.6},{:.6}],\"area\":{:.1},\"scale\":{},\"score\":{:.3},\"prob\":",
        it.id, it.lon, it.lat, it.bbox_wgs[0], it.bbox_wgs[1], it.bbox_wgs[2], it.bbox_wgs[3], it.area, it.scale, it.score
    );
    match it.prob { Some(v) => { let _ = write!(jb.0, "{v:.3}"); } None => jb.raw("null") }
    if include_poly {
        jb.raw(",\"poly\":[");
        for (i, &[lon, lat]) in it.poly.iter().enumerate() {
            if i > 0 { jb.raw(","); }
            let _ = write!(jb.0, "[{lon:.6},{lat:.6}]");
        }
        jb.raw("]");
    }
    jb.raw("}");
}

fn write_drawn_item(jb: &mut JsonBuf, d: &CountDrawnItem) {
    jb.raw("{\"stratum\":"); jb.str(&d.stratum);
    let _ = write!(jb.0, ",\"id\":{},\"area\":{:.1},\"score\":{:.3},\"prob\":", d.id, d.area, d.score);
    match d.prob { Some(v) => { let _ = write!(jb.0, "{v:.3}"); } None => jb.raw("null") }
    jb.raw(",\"hit\":0}");
}

fn push_quant_poly(out: &mut Vec<u8>, it: &MatchItem) {
    let nv = it.poly.len().min(16);
    out.push(nv as u8);
    let [x0, y0, x1, y1] = it.bbox_wgs;
    let inv_x = 255.0 / (x1 - x0).max(1e-9);
    let inv_y = 255.0 / (y1 - y0).max(1e-9);
    for &[px, py] in &it.poly[..nv] {
        out.push(((px - x0) * inv_x).round().clamp(0.0, 255.0) as u8);
        out.push(((py - y0) * inv_y).round().clamp(0.0, 255.0) as u8);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_border_and_alloc_roundtrip() {
        let pts = parse_border_json("[[24.8, 60.1], [25.2, 60.3]]");
        assert_eq!(pts, vec![[24.8, 60.1], [25.2, 60.3]]);

        let alloc = parse_simple_alloc("{\"S1\": 4, \"S2\": 6}");
        assert_eq!(alloc.get("S1"), Some(&4));
        assert_eq!(alloc.get("S2"), Some(&6));
    }

    #[test]
    fn viewport_polys_bin_header_and_quantization() {
        let item = MatchItem {
            id: 42,
            lon: 24.94,
            lat: 60.17,
            bbox_wgs: [24.93, 60.16, 24.95, 60.18],
            area: 18.5,
            scale: 0,
            score: 0.91,
            prob: Some(0.91),
            poly: vec![[24.93, 60.16], [24.95, 60.18]],
        };
        let bytes = serialize_viewport_polys_bin(&[item]);
        // 8 * 4-byte fields + 1-byte nv + 2*2 polygon bytes = 37 bytes
        assert_eq!(bytes.len(), 37);
        assert_eq!(u32::from_le_bytes(bytes[0..4].try_into().unwrap()), 42);
        assert_eq!(bytes[32], 2);
        assert_eq!(&bytes[33..37], &[0, 0, 255, 255]);
    }

    #[test]
    fn view_matches_bin_header_and_none_prob() {
        let with_prob = MatchItem {
            id: 7,
            lon: 24.94,
            lat: 60.17,
            bbox_wgs: [24.93, 60.16, 24.95, 60.18],
            area: 12.0,
            scale: 0,
            score: 0.88,
            prob: Some(0.88),
            poly: vec![[24.93, 60.16], [24.95, 60.18]],
        };
        let without_prob = MatchItem { prob: None, score: 5.5, id: 8, ..with_prob.clone() };
        let bytes = serialize_view_matches_bin(&[with_prob, without_prob]);
        // Each item: 10 * 4-byte fields + 1-byte nv + 4 polygon bytes = 45 bytes
        assert_eq!(bytes.len(), 90);
        assert_eq!(u32::from_le_bytes(bytes[0..4].try_into().unwrap()), 7);
        assert!((f32::from_le_bytes(bytes[20..24].try_into().unwrap()) - 0.88).abs() < 1e-6);
        assert_eq!(bytes[40], 2);
        assert_eq!(u32::from_le_bytes(bytes[45..49].try_into().unwrap()), 8);
        assert!(f32::from_le_bytes(bytes[65..69].try_into().unwrap()).is_nan());
    }
}
