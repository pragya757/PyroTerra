# Recommended Training & Experiment Roadmap (PyroTerra V2.8)

**Status:** **PROPOSED ONLY — DO NOT START TRAINING WITHOUT EXPLICIT USER APPROVAL.**

## Execution Order (Ordered by Scientific Value & Statistical Power)

| Step | Experiment | Dataset & Split | Models | Seeds | Key Goal / Gate |
|---:|---|---|---|---|---|
| **1** | **Track A2 — Controlled 3-Model Benchmark (Primary!)** | **CaBuAr** (`422` paired+terrain samples: `291 train / 63 val / 68 test [20 events]`) | `MTUNet (18-ch)`, `SiameseUNet (9+9)`, `WSTMTUNet (9+9+5+HYBAS)` | `42, 123, 2024` (`9` runs) | **Statistically powered** apples-to-apples comparison on `20` test fires; test if `WST-MTUNet` beats `SiameseUNet` & `MTUNet` (paired Wilcoxon + bootstrap 95% CIs). |
| **2** | **Track A2 — `WST-MTUNet` Ablations** | **CaBuAr** (same `422` subset) | (a) `SiameseUNet + 5-ch concat`, (b) `Siamese + FiLM only` (no WS), (c) `Siamese + WS only` (no FiLM), (d) full `WST-MTUNet` | `42, 123, 2024` | Isolate whether **FiLM**, **watershed pooling**, or simple terrain concatenation drives any gain! |
| **3** | **Track A1 — FLOGA V2 Benchmark (Secondary / Diagnostic)** | **FLOGA V2** (`34 train / 10 val / 2 locked test`, V2.1 deduplicated crop sampler) | `MTUNet (18-ch)`, `SiameseUNet (9+9)`, `WSTMTUNet (9+9+5+HYBAS)` | `42, 123, 2024` (`9` runs) | Confirm behavior under severe class imbalance, `20 m`/`60 m` mixed GSD, and two-tier observable-event reporting. |
| **4** | **Track A3 — Zero-Shot Cross-Region Transfer** | `CaBuAr` → `FLOGA val/test` AND `FLOGA` → `CaBuAr test` (`0` geographic overlap!) | Best checkpoints from Steps 1 & 3 | Same 3 seeds | Quantify cross-continental generalization & whether terrain conditioning improves domain robustness! |
| **5** | **Similipal, Odisha Target-Region Inference** | Phase 4B `Similipal` (`2021`, `2023`, S2 `20 m` / Landsat `30 m` / MODIS `250 m`) | Best Track A models (qualitative + cross-sensor) | Ensemble of 3 | Qualitative impact maps & cross-sensor agreement vs. `MCD64A1`/`GlobFire`/`FSI` (**zero** pixel-accuracy claims!). |
| **6** | **Track B1 — Post-Fire `DEL` & Separate `GRA` Grading** | **Wildfires-CEMS** (`431` usable `~10 m` scenes; **BOTH** official & leak-free deduplicated split!) | `MTUNet (9-ch burn-only)` + new `5-class GRA` head (`312` scenes) | `42, 123, 2024` | Separate post-fire delineation & rapid-mapping damage grading benchmark (note `EMSR226`=`EMSR247` fix!). |
| **7** | **Track B2 — Post-Fire Scar-Age Classification** | **burn2scar** (`597` `10 m` L1C TOA tiles, `300` fires) | `MTUNet (burn2scar 9-ch, burn + 4-ch age)` | `42, 123, 2024` | Independent post-fire scar-age track (never conflated with severity or Track A!). |
| **8** | **Future Track C & D (Separate Storage/Data Phases)** | `FireSR` (`≥250 GiB` needed, 3-ch model) & multi-year recovery dataset (`S2+Landsat+GEDI/FSI`) | Dedicated 3-ch / temporal recovery models | TBD | Deferred until storage & independent recovery ground truth exist. |

## Compute & Reproducibility Checkpoints

- **Device:** Apple Silicon `MPS` (with `float32` stability, `GroupNorm`, fixed seeds `42, 123, 2024`, nondeterminism disclaimer documented).
- **Primary selection metric:** 3-epoch rolling composite validation score (`0.5 × pooled PR-AUC + 0.5 × macro observable PR-AUC`).
- **Locked test discipline:** Evaluate `test` **once** per frozen checkpoint at the validation-calibrated threshold `τ*`.
- **Pre-training prerequisite:** Run **one fast 3-epoch pilot on CaBuAr `MTUNet`** first to verify loss stability, wall-clock runtime per epoch, and checkpointing before launching all 9 runs of Step 1.
