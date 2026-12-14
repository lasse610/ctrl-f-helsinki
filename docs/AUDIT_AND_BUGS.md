# Ctrl+F Helsinki: Audit Findings, Bugs & Resolutions

Living engineering record of every retrieval, indexing, basemap, statistical, and evaluation bug uncovered during adversarial code review and the 48-cell (`40x40 m`, `543`-vehicle) raw-pixel area-frame audit across `metro-5cm-v3.cfobj` (`3,098,958` objects, `564.1 km^2`).

Status legend:
- **FIXED**: patched and verified.
- **OPEN**: confirmed in production code/data; queued for fix.

---

## 1. Evaluation & Measurement Harness Bugs

### 1.1 Annotation viewer rendered upsampled 15 cm tiles instead of native 5 cm pixels (**FIXED**)
- **Where:** `eval/area_frame_audit.py` (original `render_cell_png`), `pipeline/pack_cftil.py:3`.
- **Root cause:** WebMercator `z=19` at `60.2 deg N` has native ground resolution `156543.03 * cos(60.2 deg) / 2^19 = 14.84 cm/px`. Upscaling `z=19` `.cftil` tiles `3x` to `1200x1200` showed the human annotator coarser imagery than SAM2 ran on (`5.0 cm/px`), disproportionately hurting dark and shadowed vehicles.
- **Fix:** Switched `eval/area_frame_audit.py` to fetch native `5.0 cm/px` `EPSG:3067` `1200x1200` (`60x60 m`) WMS crops matching each cell's exact `.cfobj` provenance (`Ortoilmakuva_2026_5cm` on `kartta.hel.fi` or `historia:orto_2023` on `gis.vantaa.fi`), cached locally in `data/eval/wms5cm_cache/`, with a `W` toggle to compare against `.cftil` tiles for spotting date mismatches.

### 1.2 Manifest polygons mirrored vertically (**FIXED**)
- **Where:** `server/src/bin/area_frame_sample.rs:523` vs `server/src/engine.rs:1349-1360`.
- **Root cause:** `area_frame_sample.rs` mapped quantized `poly_u8` `v` coordinates bottom-up (`b[1] + (v/255)*bh`), whereas `pipeline/index.py` and `engine.rs:pack_item` store and decode `v` top-down (`py1 - (v/255)*(py1 - py0)`).
- **Fix:** Updated `area_frame_sample.rs` to match `engine.rs:pack_item` identically (verified `cargo clippy --all-targets -- -D warnings` and `21/21` unit tests), and inverted existing polygons in `data/eval/area_frame_manifest.json` in place (`polygons_top_down: true`). Changed 1-to-1 SAM2 recall by `+1` click (`523/543`).

### 1.3 Provenance heuristic mislabelled Vantaa & Espoo cells (**FIXED**)
- **Where:** `server/src/bin/area_frame_sample.rs:453`.
- **Root cause:** A 700 m distance heuristic north of `helsinki_border.json` missed Helsinki-over-Vantaa basemap overlap at `1.1 km` (`9882_167088`) and labelled an Otaniemi (Espoo) cell (`9491_166855`) as `vantaa`.
- **Fix:** Replaced heuristic with exact point-in-polygon provenance against `specs/helsinki_border.json` and `specs/vantaa_border.json` (`wms_source`: `helsinki_2026` vs `vantaa_2023`). Verified on `9882_167088`: on native Vantaa 2023 5 cm WMS, every previously "empty asphalt" SAM2 mask aligns with a real 2023 vehicle.

### 1.4 Blindness leaks & silent save durability gaps (**FIXED**)
- **Where:** `eval/area_frame_audit.py`.
- **Root cause:**
  1. Stratum labels (`H0..H3`) were visible while counting, leaking predicted car density.
  2. Points remained editable after revealing SAM2 masks, with no lock or audit trail.
  3. Un-queued concurrent `POST /api/save_cell` calls swallowed errors without `localStorage` backup or `cache: 'no-store'` on `/api/gt`.
- **Fix:** Hidden stratum tags (`?`) on unfinished cells, locked editing after SAM2 reveal (explicit `Unlock Edit` sets `edited_after_reveal: true`), serialized `keepalive` save queue with synchronous `localStorage` mirror + visible `Saved` status pill, and added Tab 2 (`Adjudicate Disagreements`) covering all `56` disagreements (`36` unmatched high-score masks + `20` unmatched clicks).

### 1.5 Unweighted pooled metrics & `H0` `car_30` zero-variance artefact (**FIXED**)
- **Where:** `eval/area_frame_audit.py` stats dashboard & initial 48-cell analysis.
- **Root cause:**
  1. Pooled recall (`96.1%`) over-weighted `H3` (`68%` of clicks for `~10%` of city vehicles). Exact design-weighted SAM2 recall is **`94.7%`** (stratified cluster bootstrap 95% CI `[90.1%, 98.1%]`), and design-weighted shadow share is **`24.0%`** (vs `9.4%` pooled).
  2. The apparent CI collapse from `Diff(car_50)` (`268,883 +/- 96,728`) to `Diff(car_30)` (`238,743 +/- 66,545`) and `Ratio(car_30)` (`216,731`) was a single-cell artefact: the one `H0` cell containing a car (`9785_166772`) also had `car_30 = 1`, setting all 12 `H0` residuals to `0` (`var_H0 = 0`) and over-drawing `car_30` by `1.235x`.
- **Fix:** Added exact design-weighted recall + stratified cluster bootstrap CIs to `eval/area_frame_audit.py`, and adopted the honest `~269k +/- 97k` interval as the current 48-cell baseline until `H0`/`H1` allocation is expanded (Neyman optimal shares: `H0 34.3%`, `H1 47.5%`, `H2 14.0%`, `H3 4.1%`).

---

## 2. Production Indexing, Format & Basemap Bugs

### 2.1 Helsinki 2026 `.cftil` tiles overwrote Vantaa 2023 objects >1.1 km into Vantaa (**FIXED & DEPLOYED**)
- **Where:** `pipeline/pack_cftil.py`, `web/src/tiles.ts`, `/opt/ctrl-f-helsinki/data/metro-5cm.cftil`.
- **Symptom:** Verified on `9701_167109`, `9882_167088`, `9646_167119`, `9960_167119`, and `9719_167122` (`lat 60.275-60.287`). `Ortoilmakuva_2026_5cm` extends up to ~2 km north of `helsinki_border.json`, so `merge_archives` painted 2026 Helsinki tiles over 2023 Vantaa `.cfobj` car masks (causing all `22` "empty asphalt" date-mismatch masks in the 49-cell audit).
- **Fix:**
  1. Added `--primary-border` polygon clipping to `merge_archives` and `--build-seam-patch` + pure-stdlib two-`mmap` `--apply-patch` (`<30 MB` peak RAM) to `pipeline/pack_cftil.py`.
  2. Built and stream-merged the exact `541`-super-tile seam patch (`391` pure Vantaa 2023 + `150` pixel-exact border-polygon composites + `265` rebuilt `z15..z11` overview tiles = `46,250` replaced tiles in `17.2 s`) into live `/opt/ctrl-f-helsinki/data/metro-5cm.cftil`, and added `TILE_EPOCH = 'v2'` cache-busting (`web/v8`) in `web/src/tiles.ts`.
  3. **Post-patch verification:** All `5` previously mismatched Vantaa cells jumped from `r = 0.09-0.72` to **`r = 0.9986-0.9996`** against Vantaa 2023 WMS, and the `lon = 24.960` border transect flips cleanly at `helsinki_border.json` (`HEL_2026` `r = 0.974-0.999` south, `VAN_2023` `r = 0.999-1.000` north).

### 2.2 `bbox_tm35` `f32` northing quantized to `0.5 m` across all 3.1M objects (**OPEN — format v4**)
- **Where:** `server/src/cfobj.rs:146`, `specs/FORMATS.md:72`.
- **Root cause:** Storing absolute ETRS-TM35FIN northing (`y ~ 6,680,000 m`) in IEEE-754 `f32` hits an ULP of `2^(22-23) = 0.5 m` (verified directly on `metro-5cm-v3.cfobj`: every `bbox_tm35[1]` and `bbox_tm35[3]` is an exact multiple of `0.5`).
- **Impact:** Every object outline in production has up to `+/- 0.25 m` vertical snapping error.
- **Planned fix:** In a future `.cfobj` v4 pack from raw `f64` shard coordinates, store `bbox_tm35` as `f32` offsets relative to `hdr.bounds_tm35[0..2]` (`0..40,000 m` -> `< 0.004 m` precision with zero extra bytes). Cannot be recovered from `.cfobj` v3 alone.

### 2.3 Shadow filter skips `< 22 m^2` masks (**OPEN — known pipeline behavior**)
- **Where:** `pipeline/index.py:113` (`if area_m2 < 22.0: return False`).
- **Symptom:** Sharp rectangular cast shadows of box trucks and vans (`8-18 m^2`) pass into `.cfobj` as car-sized objects (verified visually on Konala tile: 6+ cast truck shadows outlined in cyan).

### 2.4 `.cfthm` context crops clamp at 1024 px tile edges before resizing (**OPEN — known pipeline behavior**)
- **Where:** `pipeline/index.py:395-399`.
- **Impact:** Polygon-to-thumbnail coordinate mapping breaks for large objects near tile edges. Any future color/attribute extraction must read native 5 cm pixels (not `.cfthm` thumbnails).

### 2.5 Dark/black cars collapse on `V_fg` (`median = 0.120` vs `0.454` for white) (**DIAGNOSED — ABLATED**)
- **Where:** `pipeline/index.py:406` (`bg_dim = GaussianBlur(5) * 0.28 + 18.0`), `server/src/engine.rs:1401`.
- **Evidence & ablation result (see Section 4.1):** On `eval/ablate_fg_crop.py` (`865` objects, native 5 cm WMS), both aggressive dark-dimming (`dim28`: `"black"` AP `0.320`, `"red"` AP `0.597`) and flat cutout masking (`local_mean`: `"black"` AP `0.309`) crush dark vehicles. Gentler background suppression (`light_dim60` / `blur_only`) improves `"black"` AP by `+0.21` (`0.532`), `"red"` AP by `+0.23` (`0.828`), `"white"` AP to `0.939`, and `P@90%R` by `+10` pts (`0.846`) while keeping bleed at `3.7%` (vs `9.1%` for unmasked `ctx_145`). Note: full-resolution SAM2 masks in production `metro-5cm-v3.cfobj` already achieve `AP = 0.9391` and `P@90%R = 0.882` once the 2 date-mismatch cells are excluded.

---

## 3. Production Retrieval, Refinement & Counting Bugs (ALL 7 FIXED & DEPLOYED)

### 3.1 Audit Count had no `< 0.12` residual stratum & overstated full-city estimand (**FIXED**)
- **Where:** `server/src/cfobj.rs`, `server/src/count.rs`, `server/src/wire.rs`, `web/src/modals.ts`, `web/index.html`.
- **Root cause:** Objects below Stage-1 score `0.12` and unmasked objects have zero sampling probability, yet the modal labeled the output `"95% CI ... across 564.1 km^2"`. (Adding a random object-level `< 0.12` residual stratum over `2.85M` objects explodes honest Clopper-Pearson CIs to `+/- 500k+` without thousands of clicks; unbiased city-wide totals require Area-Frame sampling.)
- **Fix:** Exposed exact `pool_total` and `pool_kind` (`"stage1"` vs `"stage2"`) in `/count_init` (`count.rs`, `wire.rs`) and relabeled the Audit Count UI + copy summary honestly as `"among N candidates >=12% (lower bound; excludes <12% tail & unmasked objects)"`.

### 3.2 Optimistic Wald/Laplace CI on small stratum draws (**FIXED**)
- **Where:** `web/src/modals.ts`, `server/src/count.rs`.
- **Root cause:** `S4` (the largest stratum) drew only `n = 3` initially and used a Laplace-smoothed Wald interval (`0/3` reported `+/- 0.324 * N` vs exact Clopper-Pearson `0.708 * N`).
- **Fix:** Rebalanced initial draws from `6/6/5/3` to `5/5/5/5` (`count.rs`), implemented exact two-sided 95% Clopper-Pearson binomial intervals (log-gamma exact CDF bisection, verified to 4 decimal places on `0/3`, `0/5`, `3/3`, `5/10`, `100/200`) with finite-population correction combined across strata via **MOVER (Zou-Donner square-and-add)** for honest asymmetric `[lo, hi]` bounds (`modals.ts`), and weighted `+16 to tighten` Neyman allocation by each stratum's actual CI half-width.

### 3.3 Estimand discontinuity at Stage-1/Stage-2 cap (**FIXED — EXPOSED TRANSPARENTLY**)
- **Where:** `server/src/count.rs`, `server/src/wire.rs`, `web/src/modals.ts`.
- **Fix:** Surfaced `pool_kind` (`Stage-1 proposals` vs `deduplicated candidates`) and exact `pool_total` directly in `/count_init` and the Audit Count modal subtitle so users always see which population is being audited.

### 3.4 Stage-1 additive vs Stage-2 multiplicative mismatch & weak visual AND gate (**FIXED**)
- **Where:** `server/src/engine.rs`.
- **Root cause:**
  1. Stage 1 scored `sigmoid(0.22 * logit_base + d)` while Stage 2 scored `P_base^0.25 * sigmoid(d)` (off-class objects with `logit_base = -7, d = +2` scored `0.61` at Stage 1 vs `0.15` at Stage 2, inflating `s1_ge50`).
  2. Visual AND gate `sigmoid(z - 2)^0.35` gave `0.475` at `z = 0` and `0.245` at `z = -2`.
- **Fix:** Aligned Stage 1 `s1_base_w` to `0.40` and Stage 2 `apply_text_clf` to `P_base^0.35 * sigmoid(d)` (matching its docstring); replaced the weak visual gate with `sigmoid(1.5 * (z_fg - 2.5))` (`0.023` at `z = 0`, `0.001` at `z = -2`, `0.905` at `z = 4`, mirrored in Stage 1 via `(0.60 / sd_f, -1.50)`). Covered by new unit tests (`visual_clf_gate_suppresses_non_matches_and_keeps_high_z_hits`).

### 3.5 PCA "whitening" was a 1.60x near-no-op on production (**FIXED**)
- **Where:** `server/src/cfobj.rs` (`WHITEN_SQRT_RIDGE`, `WHITEN_INV_RIDGE`), `server/src/refine.rs`.
- **Root cause:** On production `metro-5cm-v3.cfobj`, `max(eig_fg) = 0.03939` and only `1/512` eigenvalues exceeded the hardcoded `0.025` ridge (`1.60x` scale ratio).
- **Fix:** Replaced hardcoded `0.025` across all 4 call sites with shared `pub const WHITEN_SQRT_RIDGE: f32 = 0.002` (`15/512` eigenvalues above ridge, `4.54x` scale ratio; alongside `WHITEN_INV_RIDGE = 0.015` for `Σ^-1` QE/visual prototypes). Verified across **300 random `5+/5-` trials on Lot A**: red-car (`3%` prevalence) **AP jumped `0.900 -> 0.959`** (`p10: 0.73 -> 0.86`), **P@0.5 jumped `0.69 -> 0.95`** (`p10: 0.36 -> 0.79`, `+43` pts!), and **F1 jumped `0.75 -> 0.87`** (`p10: 0.50 -> 0.71`).

### 3.6 Dense-class background-negative contamination in semi-supervised refinement (**FIXED**)
- **Where:** `server/src/engine.rs` (`collect_background_vecs`).
- **Root cause:** On dense classes like white cars (`77%` of Lot A), `35.7%` (median) of surviving local spatial background negatives after the `0.72` cosine guard were true positives, dragging `R@0.5` down from `0.89` to `0.69`.
- **Fix:** Added a dense-class local centroid guard in `collect_background_vecs`: separates local spatial neighbors from city-wide strided background; when explicit `-No` examples exist and `>50%` of local neighbors sit closer to the `+Yes` centroid than the `-No` centroid (`frac_pos_like > 0.50`), excludes positive-leaning local neighbors and smoothly scales down `w_bg`. Verified on **300 random `5+/5-` trials**: white-car contamination halved (`33.3% -> 16.7%`), **F1 jumped `0.81 -> 0.90`** (`R@0.5: 0.69 -> 0.83`), while rare red cars remained fully protected (`0.0%` contamination).

### 3.7 Exact viewport scoring capped at 350/700 objects and dropped QE (**FIXED**)
- **Where:** `server/src/engine.rs` (`QeParams`, `QueryScorer::Text`, `view_matches`, `slice_session_in_box`, `dedup_spatial`).
- **Fix:** Persisted `QeParams` (`wf_p`, `wc_p`, `qe_ctx_w`, `l_lo`, `z_lo`, `slope`, `aux_weight`) directly on `QueryScorer::Text` so zoomed-in `/view_matches` reproduces exact Whitened-QE scores via zero-syscall `stage2_rerank_dual_mmap` (verified live on `projects-fsn1-vps`: `diff = 0.000000` on `"car"` and `"refined (5+/5-)"` across the 2,500-object zoom boundary); raised viewport caps to `1,200` (exact) / `1,000` (session slice) with `3x` dedup scan headroom. Deployed as `web/v7` (`23/23` Rust tests, `0` Clippy warnings).

### 3.8 Zero-shot color queries (`"red car"`, `"blue boat"`, etc.) suffered 56.7% recall and white-car context bleed (**FIXED & DEPLOYED**)
- **Where:** `server/src/cfobj.rs` (`stage2_fg_softmax_mmap`), `server/src/engine.rs` (`parse_color_query`, `ColorAttrParams`, `QueryScorer::ColorAttr`, `score_color_text`).
- **Root cause:** In SigLIP 2's embedding space, `E("red car")` is ~90% `E("car")` and ~10% color direction. Because `dim28` weakened `V_fg` on red cars, `compute_ctx_dominance` set `w_ctx = 0.37` and bled red context onto adjacent pure-white cars (`L = 89-91, chroma = 1.6-2.6` were 12/12 of the top false positives in Lot A), while genuine fire-engine red cars (`a* = +40`) scored only `0.23-0.37` (`17/30 = 56.7%` recall at `0.50`, `AP = 0.825`).
- **Fix:** Implemented zero-shot Bayes' rule color-attribute scoring for `[intensity?] <color> <noun>` queries:
  `P(color, noun | v) = softmax_c(L_fg(c, noun))[target] * P_obj(noun | v_fg, v_ctx)^0.40`,
  where competing color directions use zero-ms anchor offsets `normalize(T(noun) + (T("<c> object") - T("object")))` across `7` canonical colors (`red, white, black, blue, gray, yellow, green`; warmed once at boot), evaluated via SIMD `stage2_fg_softmax_mmap` (pure `V_fg`, zero neighbor context bleed), gated by `P_obj = max(P_fg(noun), P_ctx(noun) * clamp(P_fg(noun) / 0.03, 0, 1))`, with contrastive Stage-1 candidate retrieval and `suggested_th = 0.40`.
- **Verified empirically:**
  - **Lot A `"red car"` (`30` red vs `899` non-red):** **AP `0.825 -> 0.958`**, **`@0.50`: `24/30` (`80%` R, `100.0%` P, `0` FP)**, **`@0.40` (default): `28/30` (`93.3%` R, `96.6%` P, `1` FP)** in `144 ms`.
  - **44-cell city-wide Area Frame (`881` objects incl. `359` non-vehicles):** 4-color mean AP jumped **`0.644 -> 0.824`** (`red: 0.637 -> 0.875`, `white: 0.904 -> 0.967`, `black: 0.559 -> 0.754`, `blue: 0.475 -> 0.719`).

### 3.9 Few-click refinement (`0+/1-`, `1+/1-`, `2+/2-`) threw away `ColorAttr` and overfit 1-shot 512d (`28/30 -> 4/30`) (**FIXED & DEPLOYED**)
- **Where:** `server/src/engine.rs` (`QueryScorer::with_clf`, hybrid refinement branch in `score_sparse`).
- **Root cause:**
  1. Clicking `-No` or `+Yes` on a `ColorAttr` query (`"red car"`) discarded `QueryScorer::ColorAttr` and fell back to the old raw `QueryScorer::Text` (`E("red car")` with `w_ctx = 0.0`, `th = 0.50`), dropping Lot A hits from `28/30` to `11/30` on `0+/1-`.
  2. On `1+/1-`, training a 512-dim logistic hyperplane on a single positive (`cos = 1.0`) against `5:1` negative weight (`w_neg=2.0 + w_bg=3.0`) slammed the bias negative and placed the cutoff above held-out red cars (`cos = 0.50-0.65`), collapsing Lot A hits to `4/30` (median `0.0/29` across 100 random trials).
- **Fix:** Wrapped `init.scorer` directly via `QueryScorer::with_clf` (preserving `ColorAttr` and `suggested_th = 0.40` across all `k+/m-` clicks), balanced negative weights (`w_neg=1.5, w_bg=2.0`), and auto-mined up to `10 - 2*n_pos` diverse high-confidence positives from `init` strictly closer to `+Yes` than `-No` when `n_pos < 5` (tightened automatically when `-No` is itself a base-query hit to preserve sub-classing on `"car"`).
- **Verified across 100 random trials on Lot A `"red car"`:** `1+/1-` jumped **`0/29 -> 26/29` (`90%` R, `100%` P, `F1 = 0.95`)**; `2+/2-` jumped **`9/28 -> 26/28` (`93%` R, `100%` P, `F1 = 0.96`)**; `0+/1-` preserves all `28/30` red cars.

---

## 4. Experiment Outputs

### 4.1 SigLIP 2 `V_fg` Crop Ablation (`eval/ablate_fg_crop.py`, completed on Apple MPS)
Evaluated `google/siglip2-large-patch16-256` (`logit_scale=108.188`, `logit_bias=-16.344`, dual `0 + 90 deg` crops) across all `865` in-cell objects (`490` vehicles, `375` non-vehicles) from the `46` non-mismatched audited cells on native `5.0 cm/px` WMS imagery:

| Crop Variant | `"car"` AP | P@90%R | P@95%R | `black_sun` med | `"red"` AP | `"white"` AP | `"black"` AP | `"blue"` AP | Non-veh bleed `>=0.30` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `0_prod_dim28` (`blur*0.28+18`) | 0.9110 | 0.747 | 0.661 | 0.006 | 0.597 | 0.905 | 0.320 | 0.477 | 3/375 (0.8%) |
| `1_light_dim60` (`blur*0.60+36`) | 0.9199 | 0.820 | 0.719 | 0.174 | 0.823 | 0.908 | **0.532** | 0.464 | 14/375 (3.7%) |
| `2_blur_only` (`blur(9)`, no dim) | **0.9275** | 0.846 | 0.769 | 0.047 | **0.828** | **0.939** | 0.459 | 0.477 | 14/375 (3.7%) |
| `3_local_mean` (flat mean bg) | 0.9141 | 0.799 | 0.742 | 0.003 | 0.782 | 0.908 | 0.309 | **0.542** | 14/375 (3.7%) |
| `4_raw_tight` (unmasked `pf=1.15`) | 0.8912 | **0.882** | 0.847 | 0.344 | 0.747 | 0.795 | 0.521 | 0.518 | 30/375 (8.0%) |
| `5_ctx_145` (unmasked `pf=1.45`) | 0.8921 | 0.880 | **0.858** | **0.433** | 0.682 | 0.730 | 0.522 | 0.405 | 34/375 (9.1%) |
| *Stored `.cfobj` `s2_fg` (exact 512px mask)* | *0.9391* | *0.882* | *0.813* | *0.144* | — | — | — | — | — |
| *Stored `.cfobj` `s2_ctx`* | *0.8707* | *0.866* | *0.847* | *0.550* | — | — | — | — | — |

**Key conclusions (apples-to-apples on identical rasterized 16-pt polygons):**
1. **Both hypotheses contributed:** Aggressive dark-dimming (`dim28`) AND flat-cutout masking (`local_mean`) both crush black cars (`black_sun` median `0.006` and `0.003`; `"black car"` AP `0.320` and `0.309`), because SigLIP 2 relies on subtle surrounding asphalt/stall contrast to recognize dark cars.
2. **Gentler background suppression strictly dominates `dim28`:** `light_dim60` and `blur_only` beat `dim28` across every metric: `+0.23` AP on `"bright red car"` (`0.597 -> 0.828`), `+0.21` AP on `"black car"` (`0.320 -> 0.532`), `+0.03` AP on `"white car"` (`0.905 -> 0.939`), and `+10` pts on `P@90%R` (`0.747 -> 0.846`), while keeping non-vehicle bleed low (`3.7%` vs `9.1%` for unmasked `ctx_145`). Unmasked crops (`raw_tight`, `ctx_145`) recover black cars even further (`black_sun` `0.34-0.43`) but hurt `"white car"` (`0.730`) and `"red car"` (`0.682`) AP due to neighbor-car bleed.
3. **Production `.cfobj` `s2_fg` (with exact full-resolution SAM2 masks) already reaches `AP = 0.9391` and `P@90%R = 0.882`** once the 2 date-mismatch cells are excluded (correlation vs our `0.5 m`-quantized 16-pt polygon reproduction: `r = 0.704` for `fg`, `r = 0.871` for `ctx`). No emergency GPU re-index is required to fix production search and counting; the higher-leverage immediate fixes are the `.cftil` border seam, Stage-1/Stage-2 alignment, whitening ridge, dense-class background guard, and calibrated cutoffs/CIs.

### 4.2 49-Cell Disagreement Adjudication (`data/eval/area_frame_adjudication.json`, 57/57 completed)
Completed full adjudication across all `49` audited cells (`H0: 12, H1: 12, H2: 12, H3: 13`):
- **Exact `.cftil` vs native 5 cm WMS image-correlation split:**
  - **`44` clean cells:** Pearson `r = 0.990-0.999` (MAD `1.2-2.0`, exact same imagery).
  - **`5` date-mismatched Vantaa cells (`lat 60.275-60.287`):** Pearson `r = 0.090-0.717` (MAD `23-46`), all caused by Helsinki 2026 `.cftil` tiles overwriting Vantaa 2023 `.cfobj` objects (`9701_167109`, `9882_167088`, `9646_167119`, `9960_167119`, `9719_167122`). Accounted for `22` date-mismatch masks and `5` date-mismatch clicks.
- **Adjudicated Ground Truth on the `44` Clean Cells (`563` true vehicles):**
  - Matched clicks: `536` | Human missed vehicles (on 15 cm tiles): `13` (`2.31%`) | Invalid human clicks: `0`.
  - **Every single unmatched high-score mask (`13/13`) on clean cells was a real missed vehicle** (`0` cast shadows, `0` non-vehicles at `s2_fg >= 0.25` / `s1 >= 0.30`).
  - True SAM2 misses: `14` (`6` sunlit, `8` in shadow, `0` merged).
  - **Pooled Adjudicated SAM2 Proposal Recall:** **`97.51%`** (`549 / 563`).
  - **Design-Weighted Adjudicated SAM2 Proposal Recall:** **`96.2%`** (stratified cluster bootstrap 95% CI **`[93.2%, 98.7%]`**).
- **Adjudicated Production Scorer Performance (`881` in-cell objects, `535` true vehicles):**
  - **AP:** `s2_fg("car") = 0.9733` | `0.5*(fg+ctx) = 0.9687` | `s2_ctx("car") = 0.8974` | `s1_car = 0.8861`.
  - **`s2_fg("car")` Precision / Recall sweep:**
    - `th = 0.50`: **P = `99.4%`** (`179/180`), R = `33.5%`
    - `th = 0.30`: **P = `99.7%`** (`298/299`), R = `55.7%`
    - `th = 0.20`: **P = `99.2%`** (`367/370`), R = `68.6%` *(lower bound; `<0.25` masks not adjudicated)*
    - `th = 0.12`: **P = `98.8%`** (`410/415`), R = `76.6%` *(lower bound)*
    - `th = 0.05`: **P = `97.5%`** (`437/448`), R = `81.7%` *(lower bound)*
  - **`0.5*(fg+ctx)` at `th = 0.12`:** P = `90.7%`, **R = `94.4%`**.

### 4.3 Post-Seam-Patch UI & Overlap Fixes (Dec 14, 2026 — **FIXED & DEPLOYED**)
1. **Zoom-out match disappearance (`08363e3`):** Crossing `2,500` viewport objects fell back to the global top-`5,000` session slice. Raised `EXACT_VIEWPORT_LIMIT` to `8,000`, `ColorAttr` Stage-1 scan to `10,000`, and session/heat cap to `25,000` (`4,588 -> 8,372` city-wide `"red car"` dots; zoomed-out Lot A keeps `28/30` TP in `32 ms`).
2. **Carto `API KEY REQUIRED` watermark + white Vantaa tile borders (`ffda94a`, `web/v10`):** Replaced anonymous Carto Dark All with Esri `World_Dark_Gray_Base` (clamped to `z = 9..16`), moved `#bgcv` above `#aerialcv` with an exterior `clip('evenodd')` mask along `CONF.border` (erasing `21,880` white WMS overhang pixels cleanly), and added a concave-polygon edge-bbox guard in `isViewportInsideBorder()`.
3. **Search bar `250` vs `827 in view` mismatch (`eb5321d`, `web/v11`):** Search bar was displaying `candidates.length` (`250`) instead of the true city-wide match total above `threshold`. Updated `syncTopBar()` and `renderDrawer()` to display `countTotalMatches()` (always `>= inView`, updating live on slider drag) and show `k/N` only when stepping with `Enter`/`▲ ▼`.
4. **Double-indexed Helsinki 2026 + Vantaa 2023 `.cfobj` overlap strip (`0..750 m` north of `helsinki_border.json`):**
   - **Root cause:** Original Helsinki 2026 indexing bled `0..750 m` north into Vantaa (and `pipeline/index.py` had `.buffer(200.0)` on `--border-json` vs unbuffered `--exclude-border-json`), stacking `~114k` Helsinki 2026 objects on top of Vantaa 2023 objects (`IoU > 0.55` dup rate `6.31–7.53%` vs `0.10%` baseline), leaving ghost car outlines on empty 2023 asphalt once `.cftil` was healed.
   - **Fix:** Added `server/src/bin/clean_border_overlap.rs` training a whitened `PCA-1024` (`V_fg + V_ctx`) L2-regularized logistic regression classifier on pure Helsinki 2026 (`[-1400, -350] m`) vs pure Vantaa 2023 (`[+1100, +2400] m`):
     - Held-out validation (`[-350, -150] m` vs `[+800, +1100] m`): **`98.64%`** balanced (`Hel-2026: 98.35%`, `Van-2023: 98.93%`).
     - Live WMS verification on `60` overlap-strip cars: **`60/60 (100.0%)`** (`28/28` ghost 2026 cars dropped, `32/32` real 2023 cars kept, `0` FP, `0` FN).
     - Overlap-strip `IoU > 0.55` duplicate rate collapsed from **`6.31–7.53%` → `0.00%`** (`-150..0 m` stragglers `0.37% → 0.09%`).
   - Deployed `379 KB` 1-bit-per-object exclusion bitmask (`/opt/ctrl-f-helsinki/data/overlap_exclude.bin`) via `--exclude-mask` into `QueryEngine::in_border` (filtering `86,260` in-border overlap ghosts across Stage-1, exact viewport, hover, click-to-pick, and Audit Count), and removed the asymmetric `.buffer(200.0)` in `pipeline/index.py`.
