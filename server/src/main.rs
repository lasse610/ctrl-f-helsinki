//! Zero-dependency production Rust HTTP server for Ctrl+F Helsinki.
//!
//! Serves all four flat `mmap` engines (`.cfobj`, `.cftil`, `.cfthm`, `.cftxt`) from a single
//! static binary with zero external crates, zero Python, zero GPU, and zero outgoing WMS calls.
//!
//! Usage:
//!   ctrl-f-server --cfobj data/bundle/metro-5cm-v3.cfobj \
//!                 --text data/bundle/siglip2-text.cftxt \
//!                 --tiles data/bundle/metro-5cm.cftil \
//!                 --thumbs data/bundle/metro-5cm-v3.cfthm \
//!                 --port 8765

use ctrl_f_server::cfobj::CfObj;
use ctrl_f_server::cftxt::Siglip2Text;
use ctrl_f_server::engine::QueryEngine;
use ctrl_f_server::http::{Request, Response, serve};
use ctrl_f_server::media::{ThumbArchive, TileArchive};
use ctrl_f_server::pool::ThreadPool;
use ctrl_f_server::wire;
use std::collections::HashMap;
use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::thread;
use std::time::Instant;

struct Config {
    cfobj: PathBuf,
    text: PathBuf,
    tiles: Option<PathBuf>,
    thumbs: Option<PathBuf>,
    ui_html: PathBuf,
    border_json: PathBuf,
    exclude_mask: Option<PathBuf>,
    query_cache: Option<PathBuf>,
    year: u32,
    host: String,
    port: u16,
}

fn parse_args() -> Config {
    let args: Vec<String> = env::args().collect();
    let mut cfobj = PathBuf::new();
    let mut text = PathBuf::from("data/bundle/siglip2-text.cftxt");
    let mut tiles = None;
    let mut thumbs = None;
    let mut ui_html = PathBuf::from("web/index.html");
    let mut border_json = PathBuf::from("specs/metro_5cm_border.json");
    let mut exclude_mask = None;
    let mut query_cache = None;
    let mut year = 2026u32;
    let mut host = "127.0.0.1".to_string();
    let mut port = 8765u16;

    let mut i = 1;
    while i < args.len() {
        let next = |idx: &mut usize| -> String {
            *idx += 1;
            args.get(*idx).cloned().expect("missing flag value")
        };
        match args[i].as_str() {
            "--cfobj" => cfobj = PathBuf::from(next(&mut i)),
            "--text" => text = PathBuf::from(next(&mut i)),
            "--tiles" => tiles = Some(PathBuf::from(next(&mut i))),
            "--thumbs" => thumbs = Some(PathBuf::from(next(&mut i))),
            "--ui" => ui_html = PathBuf::from(next(&mut i)),
            "--border" => border_json = PathBuf::from(next(&mut i)),
            "--exclude-mask" => exclude_mask = Some(PathBuf::from(next(&mut i))),
            "--query-cache" => query_cache = Some(PathBuf::from(next(&mut i))),
            "--year" => year = next(&mut i).parse().expect("bad --year"),
            "--host" => host = next(&mut i),
            "--port" => port = next(&mut i).parse().expect("bad --port"),
            s if !s.starts_with('-') && cfobj.as_os_str().is_empty() => cfobj = PathBuf::from(s),
            other => {
                eprintln!("Unknown argument: {other}");
                std::process::exit(1);
            }
        }
        i += 1;
    }
    if cfobj.as_os_str().is_empty() {
        eprintln!("Usage: ctrl-f-server --cfobj <file.cfobj> --text <siglip2-text.cftxt> [--tiles <.cftil>] [--thumbs <.cfthm>] [--port 8765]");
        std::process::exit(1);
    }
    Config { cfobj, text, tiles, thumbs, ui_html, border_json, exclude_mask, query_cache, year, host, port }
}

struct AppState {
    engine: QueryEngine,
    tiles: Option<TileArchive>,
    thumbs: Option<ThumbArchive>,
    ui_html: Vec<u8>,
    web_assets: HashMap<String, (&'static str, Vec<u8>)>,
}

fn load_web_assets(ui_html_path: &Path) -> HashMap<String, (&'static str, Vec<u8>)> {
    let mut assets = HashMap::new();
    let web_dir = ui_html_path.parent().unwrap_or_else(|| Path::new("."));
    if let Ok(css) = fs::read(web_dir.join("styles.css")) {
        assets.insert("styles.css".to_string(), ("text/css; charset=utf-8", css));
    }
    if let Ok(entries) = fs::read_dir(web_dir.join("dist")) {
        for entry in entries.flatten() {
            let path = entry.path();
            if path.extension().and_then(|e| e.to_str()) == Some("js") {
                if let (Some(name), Ok(bytes)) = (path.file_name().and_then(|n| n.to_str()), fs::read(&path)) {
                    assets.insert(format!("dist/{name}"), ("text/javascript; charset=utf-8", bytes));
                }
            }
        }
    }
    assets
}

fn main() {
    let cfg = parse_args();
    let t0 = Instant::now();
    let n_threads = thread::available_parallelism().map(|n| n.get()).unwrap_or(4);
    let pool = ThreadPool::new(n_threads);

    let db = CfObj::open(&cfg.cfobj).expect("open --cfobj");
    println!(
        "Loaded {} objects from {} ({} fine + {} coarse)",
        db.n(), cfg.cfobj.display(), db.hdr.n_fine, db.hdr.n_coarse
    );
    let text = Siglip2Text::open(&cfg.text).expect("open --text .cftxt");
    println!("Mounted pure-Rust SigLIP 2 text tower ({} vocab cold mmap)", text.vocab_size);

    let tiles = cfg.tiles.as_ref().filter(|p| p.exists()).map(|p| {
        let a = TileArchive::open(p).expect("open --tiles");
        println!("Mounted {} ({} WebP tiles, z={}..{})", p.display(), a.n_tiles, a.z_min, a.z_max);
        a
    });
    let thumbs = cfg.thumbs.as_ref().filter(|p| p.exists()).map(|p| {
        let a = ThumbArchive::open(p).expect("open --thumbs");
        println!("Mounted {} ({} WebP thumbnails, {}px)", p.display(), a.n_objects, a.thumb_px);
        a
    });

    let border_raw = fs::read_to_string(&cfg.border_json).ok();
    let border_pts = border_raw.as_deref().map(wire::parse_border_json);
    let mut engine = QueryEngine::new(db, cfg.year, text, pool, border_pts.as_deref());
    if let Some(mask_path) = &cfg.exclude_mask {
        let n_ex = engine.apply_exclude_mask(mask_path);
        if n_ex > 0 {
            println!("Applied exclude mask {} (filtered {} overlap objects)", mask_path.display(), n_ex);
        }
    }
    if let Some(qc_path) = &cfg.query_cache {
        let n_q = engine.load_query_cache(qc_path);
        if n_q > 0 { println!("Loaded {n_q} cached query vectors from {} (0 ms lookup)", qc_path.display()); }
    }
    let conf_json = wire::serialize_config(
        &engine.config_info(),
        tiles.as_ref().map_or(0, |t| t.z_max),
        border_raw.as_deref(),
    );
    let ui_html = fs::read_to_string(&cfg.ui_html)
        .unwrap_or_else(|e| format!("UI missing: {e}"))
        .replace("__CONF__", &conf_json)
        .into_bytes();
    let web_assets = load_web_assets(&cfg.ui_html);

    let state = Arc::new(AppState { engine, tiles, thumbs, ui_html, web_assets });
    // Quietly pre-fault ONLY hot compact sections (Stage-1 codes + 305 MB text layers) and common queries
    // on a background thread so visitor #1 never pays a cold-boot stall while multi-GB PCA/vocab stays on SSD.
    let bg = Arc::clone(&state);
    let qc_save = cfg.query_cache.clone();
    thread::spawn(move || {
        let tw = Instant::now();
        bg.engine.warm_hot_memory();
        const COMMON_QUERIES: &[&str] = &[
            "airplane", "plane", "commercial passenger airplane parked at airport gate", "helicopter", "helipad",
            "car", "red car", "bright red car", "blue car", "yellow car", "white car", "black car", "green car", "orange car",
            "bus", "tram", "train", "metro", "truck", "van", "camper", "trailer", "excavator", "construction crane", "crane",
            "boat", "sailboat", "boat or sailboat", "yacht", "ship", "ferry", "cruise ship", "barge", "kayak", "marina", "harbor",
            "pier", "wooden pier", "dock", "wooden dock", "bridge", "lighthouse", "island", "beach", "lake", "pond", "fountain",
            "trampoline", "backyard trampoline", "round black backyard trampoline", "swimming pool", "pool", "hot tub", "sauna",
            "tennis court", "red clay", "basketball court", "football field", "soccer field", "stadium", "running track",
            "baseball field", "golf course", "playground", "skatepark", "ice rink", "park", "garden", "greenhouse",
            "solar panel", "solar panels", "solar panels on building roof", "wind turbine", "water tower", "chimney", "tower",
            "church", "cathedral", "school", "hospital", "factory", "warehouse", "barn", "shed", "gazebo", "tent", "house",
            "red roof", "blue roof", "green roof", "copper roof", "flat roof", "glass roof", "rooftop", "courtyard", "balcony",
            "parking lot", "parking", "roundabout", "roundabout intersection", "crosswalk", "zebra crossing", "gas station",
            "shipping container", "container", "cemetery", "statue", "flagpole", "construction site",
        ];
        for q in COMMON_QUERIES {
            let _ = bg.engine.embed_text(q);
        }
        if let Some(p) = qc_save { bg.engine.save_query_cache(&p); }
        println!("Background warmup complete in {:.0} ms (cold PCA & 263 MB vocab remain on SSD)", tw.elapsed().as_secs_f64() * 1000.0);
    });
    let addr = format!("{}:{}", cfg.host, cfg.port);
    println!("Booted in {:.0} ms ({} threads, 0 crates). Serving http://{addr}", t0.elapsed().as_secs_f64() * 1000.0, n_threads);

    serve(&addr, move |req| route(&state, req)).expect("HTTP server failed");
}

fn route(st: &AppState, req: &Request) -> Response {
    let p = req.path.as_str();
    if p == "/" {
        return Response::ok("text/html; charset=utf-8", st.ui_html.clone());
    }
    if let Some(rest) = p.strip_prefix("/web/") {
        // Strip optional version prefix like `/web/v2/...` so asset deploys bypass CDN cache.
        let asset = match rest.split_once('/') {
            Some((seg, tail)) if seg.starts_with('v') && seg[1..].bytes().all(|b| b.is_ascii_digit()) => tail,
            _ => rest,
        };
        if let Some((ct, bytes)) = st.web_assets.get(asset) {
            return Response::cached(ct, "public, max-age=300", bytes.clone());
        }
        return Response::status(404, "");
    }
    if let Some(rest) = p.strip_prefix("/tile_block2/") {
        let parts: Vec<&str> = rest.split('/').collect();
        if parts.len() == 4 {
            if let (Ok(z), Ok(bx), Ok(by)) = (
                parts[1].parse::<u32>(), parts[2].parse::<u32>(), parts[3].parse::<u32>(),
            ) {
                if let Some(arc) = st.tiles.as_ref() {
                    return Response::cached(
                        "application/octet-stream",
                        "public, max-age=31536000, immutable",
                        arc.pack_hilbert_block2(z, bx, by),
                    );
                }
            }
        }
        return Response::status(404, "");
    }
    if let Some(rest) = p.strip_prefix("/tile_pyramid/") {
        let parts: Vec<&str> = rest.split('/').collect();
        if parts.len() == 3 {
            if let (Ok(z0), Ok(z1)) = (parts[1].parse::<u32>(), parts[2].parse::<u32>()) {
                if let Some(arc) = st.tiles.as_ref() {
                    return Response::cached(
                        "application/octet-stream",
                        "public, max-age=31536000, immutable",
                        arc.pack_zoom_range(z0, z1),
                    );
                }
            }
        }
        return Response::status(404, "");
    }
    if p == "/tile_shaft" {
        if let (Some(z0), Some(z1), Some(lon), Some(lat)) = (req.get_u32("z0"), req.get_u32("z1"), req.get_f64("lon"), req.get_f64("lat")) {
            if let Some(arc) = st.tiles.as_ref() {
                return Response::cached(
                    "application/octet-stream",
                    "public, max-age=86400",
                    arc.pack_zoom_shaft(z0, z1, lon, lat),
                );
            }
        }
        return Response::status(400, "");
    }
    if let Some(rest) = p.strip_prefix("/tile/") {
        let parts: Vec<&str> = rest.split('/').collect();
        if parts.len() == 3 {
            let stem = parts[2].split('.').next().unwrap_or("");
            if let (Ok(z), Ok(tx), Ok(ty)) = (parts[0].parse(), parts[1].parse(), stem.parse()) {
                if let Some(blob) = st.tiles.as_ref().and_then(|a| a.get(z, tx, ty)) {
                    return Response::cached("image/webp", "public, max-age=31536000, immutable", blob.to_vec());
                }
            }
        }
        return Response::status(404, "");
    }
    if p == "/thumbs_batch" {
        let ids: Vec<usize> = req.get("ids").unwrap_or("").split(',').take(120).filter_map(|s| s.parse().ok()).collect();
        let Some(thm) = st.thumbs.as_ref() else {
            return Response::ok("application/octet-stream", Vec::new());
        };
        return Response::cached("application/octet-stream", "public, max-age=31536000, immutable", thm.pack_batch(&ids));
    }
    if p == "/obj_crop" {
        let Some(oid) = req.get("id").and_then(|s| s.parse::<usize>().ok()) else {
            return Response::status(400, "bad id");
        };
        if let Some(blob) = st.thumbs.as_ref().and_then(|t| t.get(oid)) {
            return Response::cached("image/webp", "public, max-age=31536000, immutable", blob.to_vec());
        }
        return Response::status(404, "");
    }
    if p == "/pick" {
        let (Some(lon), Some(lat)) = (req.get_f64("lon"), req.get_f64("lat")) else {
            return Response::status(400, "{}");
        };
        let item = st.engine.pick_object(lon, lat);
        return Response::json(wire::serialize_match_item(&item));
    }
    if p == "/viewport_polys.bin" {
        let (Some(l0), Some(a0), Some(l1), Some(a1)) = (req.get_f64("lon0"), req.get_f64("lat0"), req.get_f64("lon1"), req.get_f64("lat1")) else {
            return Response::status(400, "");
        };
        let objs = st.engine.viewport_objects(l0, a0, l1, a1, 450);
        return Response::ok("application/octet-stream", wire::serialize_viewport_polys_bin(&objs));
    }
    if p == "/viewport_polys" {
        let (Some(l0), Some(a0), Some(l1), Some(a1)) = (req.get_f64("lon0"), req.get_f64("lat0"), req.get_f64("lon1"), req.get_f64("lat1")) else {
            return Response::status(400, "[]");
        };
        let objs = st.engine.viewport_objects(l0, a0, l1, a1, 450);
        return Response::json(wire::serialize_viewport_polys(&objs));
    }
    if p == "/search_bin" || p == "/search" {
        let sreq = wire::parse_search_req(req);
        if sreq.text.trim().is_empty() && sreq.pos_ids.is_empty() && !sreq.rare {
            return if p == "/search_bin" {
                Response::status(400, "")
            } else {
                Response::status(400, "{\"error\":\"empty query\"}")
            };
        }
        let resp = st.engine.search(&sreq);
        return if p == "/search_bin" {
            Response::ok("application/octet-stream", wire::serialize_search_bin(&resp))
        } else {
            Response::json(wire::serialize_search(&resp))
        };
    }
    if p == "/view_matches" {
        let t0 = Instant::now();
        let sid = req.get("sid").unwrap_or("");
        let (Some(l0), Some(a0), Some(l1), Some(a1)) = (req.get_f64("lon0"), req.get_f64("lat0"), req.get_f64("lon1"), req.get_f64("lat1")) else {
            return Response::status(400, "{}");
        };
        let items = st.engine.view_matches(sid, l0, a0, l1, a1, req.get_f32("th"));
        return Response::json(wire::serialize_view_matches(&items, t0.elapsed().as_secs_f64() * 1000.0));
    }
    if p == "/sample_refine" {
        let mut sid = req.get("sid").unwrap_or("").to_string();
        if sid.is_empty() {
            sid = st.engine.search(&wire::parse_search_req(req)).sid;
        }
        let mut seen = req.get_all_usize("seen");
        seen.extend(req.get_all_usize("p"));
        seen.extend(req.get_all_usize("n"));
        let tiles = st.engine.sample_refine(&sid, &seen);
        return Response::json(wire::serialize_refine_tiles(&tiles));
    }
    if p == "/count_init" {
        let mut sid = req.get("sid").unwrap_or("").to_string();
        if sid.is_empty() {
            sid = st.engine.search(&wire::parse_search_req(req)).sid;
        }
        return match st.engine.count_init(&sid) {
            Some(ci) => Response::json(wire::serialize_count_init(&ci)),
            None => Response::status(404, "{\"error\":\"session not found\"}"),
        };
    }
    if p == "/count_draw" {
        let csid = req.get("sid").unwrap_or("");
        let alloc = wire::parse_simple_alloc(req.get("alloc").unwrap_or("{}"));
        return match st.engine.count_draw(csid, &alloc) {
            Some(cd) => Response::json(wire::serialize_count_draw(&cd)),
            None => Response::status(404, "{\"error\":\"session expired\"}"),
        };
    }
    Response::status(404, "not found")
}
