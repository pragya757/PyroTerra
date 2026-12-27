# PyroTerra — Stage 1 Independent Reproducibility & Statistical Audit

- **Audit Date (UTC):** `2026-12-27`
- **Audit Script (read-only):** `wildfire_v2/results/stage1_finalization/run_stage1_freeze_and_audit.py`
- **Machine-Readable Evidence:** `wildfire_v2/results/stage1_finalization/stage1_audit_results.json`
- **Overall Result:** **`0` FAIL | `4` WARNING | `16` PASS** *(read-only audit; zero existing files modified, zero inference rerun)*

---

## A. Dataset & Sample Parity

| ID | Status | Check | Expected | Actual | Evidence | Impact | Action |
|---|---|---|---|---|---|---|---|
| A1 | **PASS** | Event set parity (`NB29+NB30` vs `FLOGA-Harmonized-V1`) | Identical `44` non-test events | Identical `44` events (`792` `(event, model, seed)` triples) | `stage1_audit_results.json` (`event_sets_identical: true`) | Exact paired comparisons valid | None |
| A2 | **PASS** | Non-zero & resolution cohorts | `43` non-zero (`6 × 20 m`, `37 × 60 m`), `1` zero-burned excluded | `43` (`6 × 20 m`, `37 × 60 m`), `['2020/743489_37']` excluded | `per_event_metrics.csv` | Resolution stratification exact | None |
| A3 | **PASS** | Locked test exclusion | `0` locked FLOGA test events (`2019/637342_48`, `2021/887929_754`) | `locked_test_events_leaked: []` | Both CSVs & manifests | Zero test leakage | None |
| A4 | **PASS** | Burned-label pixel parity | Identical `valid_pos_px` across all `44` events | `pos_px_diffs: []` (`0` diffs) | `per_event_metrics.csv` vs NB29/NB30 | Identical reference labels | None |
| A5 | **WARNING** | Valid-pixel mask parity | Identical `valid_px` | `1` event differs by **`-1` px**: `2021/877515_493` (`6,241,268 → 6,241,267`, `0.000016%`) | Single-band `DN = 0` masked as `NaN` in `FLOGA-Harmonized-V1` | Negligible (`0` burned px affected) | Document in manuscript |
| A6 | **PASS** | Tile-to-event consistency & duplicate row check | `0` sum mismatches, `0` duplicate `(event/sample, model, seed)` rows | `smp_ev_mismatch=0`, `dup_event_rows=0`, `dup_sample_rows=0` | `per_sample_metrics.csv` vs `per_event_metrics.csv` | Clean aggregation integrity | None |
| A7 | **WARNING** | Unique source GeoTIFF scene-pair independence | `43` unique S2 scene pairs | **`40` unique scene pairs** (`3` pairs share identical pre+post GeoTIFF SHA-256: `2018/545865_38 & 545868_43`, `2020/782088_247 & 782102_251`, `2021/893637_821 & 893697_825`; all `train` `60 m`, distinct burn labels) | `scene_provenance_manifest.csv`; `dedup` sensitivity test (`n=40`) still gives **`p_raw ≤ 1.25e-5`** PR-AUC & **`≤ 5.10e-3`** Dice for all `6` models | Zero cross-split leakage; minor non-independence within `train` `60 m`; conclusions unchanged | Disclose `40` unique scene pairs alongside `43` fire events in paper |

---

## B. Metric Calculations

| ID | Status | Check | Expected | Actual | Evidence | Impact | Action |
|---|---|---|---|---|---|---|---|
| B1 | **PASS** | Confusion metrics recomputed from `TP/FP/TN/FN` (`792` rows, `@τ*` & `@0.50`) | Exact match (≤ `1e-6` CSV formatting) | `max_conf_err = 5.00e-07` (`Dice, IoU, Prec, Rec, FPR`); `TP+FP+TN+FN == valid_px` & `TP+FN == valid_pos_px` on `792/792` rows | `stage1_audit_results.json` | Zero formula errors | None |
| B2 | **PASS** | Event-macro vs pooled separation | `event_macro_metrics.csv` = mean over events (NOT pooled) | `max_seed_err = 0.00e+00`, `max_macro_err = 0.00e+00`, `max_pooled_err = 0.00e+00` | Independently recomputed from `per_event_metrics.csv` | Event-macro and pooled strictly separated | None |
| B3 | **PASS** | Locked threshold parity (`τ*` & fixed `0.50`) | Identical to frozen checkpoint `selected_threshold` | `tau_mismatch = 0` across all `18` checkpoints in both NB29/NB30 & Harmonized | `checkpoint_sha256_pre_post.json` | Zero FLOGA threshold tuning | None |
| B4 | **WARNING** | Continuous pixel-level `PR-AUC` independent recomputation | Recompute from raw continuous probabilities | **UNVERIFIABLE from saved files** (full per-pixel probability rasters not persisted on disk; NB29 also lacked raw `TP/FP/TN/FN`) | `metric_verification.pr_auc_raw_pixel_recomputable_from_saved_files: false` | Threshold-free `PR-AUC` trusted to frozen runner code (`validation_reporting.py`); paired pooled deltas limited to `A3`/`A6` | Document clearly; do not claim pixel-level PR-AUC was re-derived post hoc |

---

## C. Statistical Analysis

| ID | Status | Check | Expected | Actual | Evidence | Impact | Action |
|---|---|---|---|---|---|---|---|
| C1 | **PASS** | Event-level paired Wilcoxon signed-rank (`HARM − ORIG`, `pr_auc`, `dice_star`, `iou_star`) | Exact match | `max_err(mean_delta) = 0.0`, `max_err(W) = 0.0`, `max_err(p_raw) = 0.0`, `max_err(r_rb) = 0.0`, `wlt_mismatches = 0` | `stage1_audit_results.json` vs `paired_statistical_tests.csv` | Fully reproducible from saved event CSVs | None |
| C2 | **PASS** | Holm-Bonferroni correction (3-metric primary family per model × cohort) | Exact match | `max_err(p_holm) = 0.0` | `stage1_audit_results.json` | Family definition verified & exact | None |
| C3 | **PASS** | Event bootstrap 95% CIs (`10,000` draws, `seed=2026`, wildfire event unit) | Match within Monte Carlo RNG variance | `boot_ci_mc_max_diff = 0.00495` (pure RNG draw-order MC noise across `54` CIs) | `stage1_audit_results.json` | All significant CIs far clear of zero; verified | None |
| C4 | **PASS** | Deduplicated unique-scene-pair sensitivity (`n = 40`) | Direction & significance preserved | All `6/6` models gain `+0.1527` to `+0.2486` PR-AUC (`p_raw ≤ 1.25e-5`) & `+0.1144` to `+0.2417` Dice (`p_raw ≤ 5.10e-3`) | `dedup_unique_scene_pairs_sensitivity` in `stage1_audit_results.json` | Main finding is immune to the `3` shared-scene pairs | Cite sensitivity check in methods/supplement |

---

## D. Original (`NB29`/`NB30`) vs Harmonized Comparability

| ID | Status | Check | Evidence | Qualification |
|---|---|---|---|---|
| D1 | **PASS** | Same `18` frozen checkpoints (`SHA-256` identical) | `floga_v1_freeze_manifest.json` (`18/18` match) | None |
| D2 | **PASS** | Same seeds (`42, 123, 2024`), labels, terrain, tiling, locked `τ*`, `CANONICAL_S2_9` | `preprocessing_comparison.csv` | Distinguish `NB29` (`MTU-Net, A1, A5, A7`, no raw `TP/FP/TN/FN`) vs `NB30` (`A3, A6`, raw `TP/FP/TN/FN` saved) |
| D3 | **PASS** | Only intended variable changed: `(DN - 1000) / 10000` | `floga_harmonized_v1.py` vs `floga_io.py` | `1`-px `DN=0` mask diff noted in A5 |

---

## E. Model Ranking & Statistical Claims Audit

| ID | Status | Claim / Comparison Checked | Verified Evidence (`ALL_43_nonzero`) | Verdict |
|---|---|---|---|---|
| E1 | **PASS** | Original `A3 > A6` advantage disappeared after harmonization | NB30 orig: `ΔPR-AUC = +0.1019` (`p_holm = 0.0057*`) → Harm: `ΔPR-AUC = +0.0051` (`p_holm = 0.9313`, NS); `ΔDice = -0.0113` (`p_holm = 1.0000`, NS) | Claim **strictly supported** |
| E2 | **PASS** | `A5` ranks #1 post-harmonization & beats `A6` significantly | Harm `A5`: `PR-AUC = 0.5647`, `Dice @τ* = 0.4961`, `Dice @0.50 = 0.4925`. `A5 − A6`: `PR-AUC +0.0265` (`p_holm = 0.0203*`), `Dice +0.0414` (`p_holm = 0.0062*`) | Claim **strictly supported** |
| E3 | **PASS** | `A5 vs A3` and `A5 vs A7` post-harmonization | `A5 − A3`: `Dice +0.0527` (`p_holm = 0.0005*`), `PR-AUC +0.0214` (`p_holm = 0.3113`, NS). `A5 − A7`: `Dice +0.0275` (`p_holm = 0.0078*`), `PR-AUC +0.0212` (`p_holm = 0.2726`, NS) | Do **not** claim PR-AUC superiority of `A5` over `A3`/`A7` |
| E4 | **WARNING** | Pooled Dice vs Event-Macro Dice divergence & `20 m` power | Pooled `A3` recall `0.5589 → 0.8783`, FPR `0.00204 → 0.00451`, **pooled Dice dropped `0.2190 → 0.1827`**; `20 m` (`n=6`) all `HARM−ORIG` Holm `p ≥ 0.1875` | Must always report **both** pooled & macro + `20 m` vs `60 m` |

---

## F. Summary of Unverified Items (Cannot Mark PASS Without Rerun / External Data)
1. Raw continuous-probability recomputation of `PR-AUC` (full probability rasters not stored).
2. Paired original-vs-harmonized pooled pixel metrics for `MTU-Net`, `A1`, `A5`, and `A7` (`NB29` did not persist raw `TP/FP/TN/FN`).
3. Direct local reading of ESA `.SAFE` `MTD_MSIL2A.xml` headers (`0` XML files bundled locally).
