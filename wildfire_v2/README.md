# Wildfire Project V2 (`wildfire_v2/`)

Research-grade, independently implemented V2 workspace for comparative multi-temporal wildfire impact assessment across Sentinel-2, Landsat 8/9, and MODIS imagery, culminating in regional inference and watershed analysis over Similipal Biosphere Reserve, Odisha, India.

> **Strict legacy isolation:** All legacy Phase 1–6B.4 files in `../datasets/`, `../models/`, `../preprocessing/`, and `../results/` remain **100% preserved and read-only**. `wildfire_v2/` references validated legacy datasets via path pointers in `configs/` — **zero large dataset duplication**.

## Directory Structure

```text
wildfire_v2/
├── documentation/   # Scientific rules, benchmark protocol, updated V2 roadmap
├── references/      # Attribution, citations, and audited repository reference table
├── notebooks/       # Step-by-step executed Jupyter notebooks (01–06 for V2.0 + V2.1)
├── configs/         # JSON configs: dataset pointers, sampling, validation tiers, ckpt selector
├── preprocessing/   # Named-band GeoTIFF IO + deduplicated on-the-fly random crop sampler (V2.1)
├── models/          # Independent model slots (V2.4 — NOT implemented yet!)
│   ├── common/
│   ├── mtu_net/
│   ├── siamese_unet/
│   └── wst_mtunet/
├── training/        # Stabilized rolling/composite checkpoint selector (V2.1) + future trainer
├── evaluation/      # Two-tier All-event / Observable-event validation reporting (V2.1)
├── experiments/     # Future immutable experiment configs (V2.5+)
├── results/         # V2.1 verification artifacts, plots, and reports
└── tests/           # Automated synthetic & read-only integration unit tests
```

## Current Scope (V2.0 + V2.1 Only)

- **V2.0 (complete):** Clean workspace scaffold, docs, references, and dataset path configs.
- **V2.1 (complete):**
  - Deduplicated on-the-fly fire-centered random crop sampling (`preprocessing/random_crop_sampler.py`).
  - Two-tier validation reporting: **All-event** + **Spectrally observable-event** (`evaluation/validation_reporting.py`).
  - Stabilized 3-epoch rolling composite checkpoint selection (`training/checkpoint_selector.py`).
  - Six executed cell-by-cell notebooks (`notebooks/01` through `06`).
- **NOT yet started (awaiting approval):** V2.2 (`FLOGA` expansion), V2.3 (`FLOGA` DEM/HydroBASINS export), V2.4 (implementing `MTU-Net`, `Siamese U-Net`, `WST-MTUNet`), V2.5–V2.8 (training, locked `test` evaluation, `burn2scar` track, `Similipal` downstream analysis).

## Notebooks (Read & Run Sequentially)

1. `notebooks/01_v2_project_setup.ipynb` — Workspace layout, Python environment, config pointers, legacy isolation checks.
2. `notebooks/02_dataset_and_manifest_audit.ipynb` — Read-only audit of legacy manifests, splits, normalization provenance, and `FLOGA` `train`/`val` raster pointers (test split excluded).
3. `notebooks/03_deduplicated_sampling.ipynb` — On-the-fly randomized fire-centered cropping vs. legacy `4.90×` static patch duplication, reproducibility, alignment, balance, and event-aware sampling.
4. `notebooks/04_validation_reporting.ipynb` — Two-tier validation reporting (`All-event` vs. `Spectrally observable`), PR-AUC, Dice/IoU, TP/FP/TN/FN, cloud-only/zero-positive handling, and `SCL` FP stratification.
5. `notebooks/05_checkpoint_selection.ipynb` — 3-epoch rolling composite checkpoint selection (`0.5 × pooled PR-AUC + 0.5 × macro observable PR-AUC`), warmup, insufficient-class handling, and artifact persistence.
6. `notebooks/06_synthetic_verification.ipynb` — End-to-end synthetic verification suite covering alignment, reproducibility, duplication reduction, masking, metrics, rolling selection, test-split guard, and legacy integrity.

## Running Verification

```bash
cd "/Users/pragya/Downloads/Papers major/wildfire_project"
.venv/bin/python -m unittest discover -s wildfire_v2/tests -v
```
