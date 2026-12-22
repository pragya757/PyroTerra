# V2 Implementation Roadmap & Proposed Workspace Structure

**Date:** 2026-12-22  
**Status:** PROPOSAL ONLY — **Do NOT create `wildfire_v2/` or start coding/downloading until explicitly approved by the user.**

---

## 1. Proposed Clean `wildfire_v2/` Folder Structure

Placed **alongside** legacy folders inside `/Users/pragya/Downloads/Papers major/wildfire_project/` — **zero duplication of large datasets** (referenced via YAML/JSON config pointers to existing validated `datasets/` paths!):

```text
wildfire_project/
├── datasets/                  # UNTOUCHED legacy source & prepared data
├── models/                    # UNTOUCHED legacy Phase 6A–6B.4 scripts
├── preprocessing/             # UNTOUCHED legacy Phase 1–5B scripts
├── results/                   # UNTOUCHED legacy reports & checkpoints (+ v2_repository_audit/)
└── wildfire_v2/               # PROPOSED (create ONLY after user approval)
    ├── documentation/         # Benchmark protocol, label semantics, data dictionary
    ├── references/            # CITATION.md, private research ref table, licence tracker
    ├── data/                  # Config pointers to ../datasets/ (NO dataset copies!) + splits
    ├── preprocessing/         # On-the-fly RandomTiledSampler, named-band GeoTIFF reader, DEM/basin alignment
    ├── models/
    │   ├── common/            # ConvBlock, GroupNorm/BN, SCSE, FiLM, masked losses (clean-room)
    │   ├── mtu_net/           # Model 1: V2 Multi-Task U-Net (dual vs shared decoder)
    │   ├── siamese_unet/      # Model 2: V2 Siamese U-Net (signed / hybrid / conc / abs ablations)
    │   └── wst_mtunet/        # Model 3: V2 Watershed & Terrain-Conditioned Multi-Task U-Net
    ├── training/              # Unified reproducible trainer, rolling/composite ckpt selector, AMP/MPS handling
    ├── evaluation/            # Pooled/macro/per-event PR-AUC, Dice, IoU, observability tiers, LC/coastal FP audit
    ├── impact_assessment/     # Watershed (HydroBASINS L12) polygon aggregation & cross-sensor agreement
    ├── severity_analysis/     # Spectral proxy indicators (dNBR, RdNBR, RBR) — clearly labelled proxy!
    ├── recovery_analysis/     # Annual-window rNDVI + land-cover-matched unburned control buffer
    ├── visualization/         # Standardized maps, PR/loss curves, qualitative overlays, error maps
    ├── experiments/           # Immutable YAML/JSON experiment configs (seed, data, model, loss)
    └── results/               # V2 runs, checkpoints, comparison tables, figures
```

---

## 2. Phased Implementation Sequence (Gated by Approval)

| Phase | Scope | Prerequisite / Gate | Expected Compute / Storage | Success Criteria |
|---|---|---|---|---|
| **V2.0 — Scaffold & Docs** | Create `wildfire_v2/` tree, `references/CITATION.md`, config pointers to existing `datasets/`, unit-test harness | User approves this audit | Zero download; minimal disk | Zero duplicated datasets; legacy checksums/files untouched |
| **V2.1 — Clean Data & Benchmark Protocol** | Implement on-the-fly `RandomTiledSampler` / jittered fire-centered cropper over existing `FLOGA` GeoTIFFs; dual `All-event` + `Observable-tier` metrics; rolling/composite checkpoint selector; optional **read-only check** of `2017/499999_8`, `2021/869091_219`, and `743489_37` FPs | Approve **D2/D3/M1** | Very low compute; zero download | Eliminates `4.90×` duplication (`unit test` verifies unique-pixel coverage & zero `val`/`test` leakage) |
| **V2.2 — Optional `FLOGA` Expansion** *(strongly recommended!)* | Selectively extract ~30–80 additional complete, footprint-disjoint 20 m + 60 m `FLOGA` events (incl. `2018`!) via HTTP `Range` requests | **User approves storage budget & event list first!** | Medium download (estimate before downloading!) | Expanded `train`/`val`/`test` with `max IoU = 0.000000`, stronger 20 m + 60 m diversity |
| **V2.3 — Terrain & Watershed Layer Alignment** *(required BEFORE `WST-MTUNet`!)* | Export/align `Copernicus DEM GLO-30` (`elev`, `slope`, `aspect_sin/cos`, relative elev) + `HydroBASINS L12` for all `FLOGA` (and optionally `burn2scar`) event footprints | **User approves lightweight GEE export!** | Small GeoTIFFs (~tens to hundreds of MB — estimate first!) | 100% aligned, zero NaN, relative elevation verified |
| **V2.4 — Implement & Verify All 3 Models (No Training)** | Clean-room `MTU-Net`, `Siamese U-Net`, `WST-MTUNet` + synthetic forward/backward/NaN/masking/FiLM-identity unit tests on CPU & MPS | After V2.1 (+ V2.3 for WST) | Seconds | 100% unit tests pass; param counts & memory profiled |
| **V2.5 — Controlled 3-Model Benchmark (≥ 3 Seeds Each)** | Train all 3 models identically on locked `FLOGA` split (`MTU-Net` → `Siamese U-Net` → `WST-MTUNet` + key ablations: `diff_signed` vs `hybrid` vs `abs`, `SCSE` on/off, `FiLM` real vs zero vs shuffled terrain) | After V2.4 | Moderate MPS training (budgeted per run) | Statistically defensible mean ± std comparison (pooled, macro, observable-tier, 20 m vs 60 m, per-event, coastal FP rate) |
| **V2.6 — Final Single-Pass Locked Test Evaluation** | Evaluate **all 3 final selected models once** on locked `FLOGA test` (per-event metrics!) | After V2.5 models frozen | Minutes | Unbiased final benchmark table |
| **V2.7 — Separate `burn2scar` Multi-Task Track** | Train & evaluate `MTU-Net` (`burn` + `scar_age`, dual vs shared decoder, static vs uncertainty loss weighting) on official `180/60/60` splits | Independent of V2.5 | Moderate MPS training | Clean 2-task evaluation (water/cloud/shadow ignored) |
| **V2.8 — Similipal Impact, Severity-Proxy & Recovery Analysis** | Run frozen V2 models on `Similipal 2021/2023` S2 (`20 m`); compare vs L8/9 (`30 m`), MODIS (`500 m`), `MCD64A1`, `GlobFire 2021`; compute watershed impact summaries, `dNBR`/`RdNBR` proxies, and multi-year `rNDVI` vs matched unburned control | After V2.6 | Low–moderate inference | Transparent, non-circular regional analysis |

---

## 3. Fairness Rules Locked Before Any V2 Training

1. **Identical benchmark events & splits** (`max IoU = 0.000000` across `train`/`val`/`test`).
2. **Identical 9 canonical Sentinel-2 bands** per date (`B02, B03, B04, B05, B06, B07, B8A, B11, B12`), named-band lookup only.
3. **Identical valid-pixel & ignored-pixel masks** (`label == 2`, `SCL` cloud/shadow, sea, nodata excluded from both loss and evaluation).
4. **Identical training augmentation, sampling budget, and epoch/early-stopping/checkpointing rules.**
5. **Single locked touch of `test` split** across all three compared models — zero hyperparameter tuning on `test`.
6. **Minimum 3 independent seeds per architecture** before claiming superiority of one model over another.
7. **Always report:** pooled + macro-event + observable-tier + resolution-stratified (`20 m` vs `60 m`) + per-event `PR-AUC`, `Dice`, `IoU`, `Precision`, `Recall`, and `SCL==5`/coastal FP rate.

---

## 4. Approval Gate
Awaiting explicit user approval before:
1. Creating the `wildfire_v2/` directory scaffold (V2.0).
2. Implementing V2.1 (on-the-fly random tiling + stabilised checkpointing).
3. Estimating storage/export size for V2.2 (`FLOGA` expansion) and V2.3 (`FLOGA` DEM/HydroBASINS alignment).
