# PyroTerra — Stage 1 Finalization Summary

- **Date (UTC):** `2026-12-27`
- **Directory:** `wildfire_v2/results/stage1_finalization/`
- **Existing implementation modified:** **`False`** (`0` source code, data, checkpoint, config, notebook, or prior report edits)

## 1. Task Completion Status

| Task | Status | Primary Output(s) |
|---|---|---|
| **Task 1 — Freeze `FLOGA-Harmonized-V1`** | **COMPLETE (`FROZEN_VERIFIED`)** | `floga_v1_freeze_manifest.json`, `floga_v1_freeze_report.md` |
| **Task 2 — Independent Reproducibility & Statistical Audit** | **COMPLETE (`0 FAIL / 4 WARNING / 16 PASS`)** | `independent_reproducibility_audit.md`, `stage1_audit_results.json`, `run_stage1_freeze_and_audit.py` |
| **Task 3 — Consolidate Original vs Harmonized Results** | **COMPLETE** | `floga_original_vs_harmonized_comparison.md` |
| **GitHub Commit & Push (Stage 1 artifacts only)** | **PENDING PUSH** *(see live Git verification output after this commit)* | Branch `main` → `https://github.com/pragya757/PyroTerra.git` |

## 2. Files Created (Only Inside `wildfire_v2/results/stage1_finalization/`)

1. `floga_v1_freeze_manifest.json`
2. `floga_v1_freeze_report.md`
3. `independent_reproducibility_audit.md`
4. `floga_original_vs_harmonized_comparison.md`
5. `stage1_finalization_summary.md`
6. `run_stage1_freeze_and_audit.py` (read-only audit script)
7. `stage1_audit_results.json` (machine-readable audit evidence)

## 3. Audit Rollup

- **Checks PASSED (`16`):** Event set parity (`44` non-test / `43` non-zero), locked test exclusion, burned-pixel parity (`0` diffs), tile-to-event sum parity (`0` mismatches, `0` duplicate rows), locked `τ*` parity (`0` mismatches), confusion-metric recomputation (`max err = 5.00e-07`), event-macro/seed/pooled separation (`max err = 0.00e+00`), paired Wilcoxon + Holm + `r_rb` + `W/L/T` exact reproducibility (`max err = 0.0`), bootstrap CI check (`MC max diff = 0.00495`), `n = 40` deduplicated scene-pair sensitivity check, `18/18` frozen checkpoints unchanged, `88/88` FLOGA GeoTIFFs unchanged, `42/42` Phase 1 tracked artifacts unchanged.
- **Warnings (`4`):**
  1. `1`-pixel valid-mask delta in `2021/877515_493` (`0.000016%`, partial-band `DN=0` masked as `NaN`; `0` burned pixels affected).
  2. `3` pairs of `train` `60 m` events share identical GeoTIFF SHA-256 rasters (`40` unique scene pairs out of `43`; `0` cross-split leakage; deduplicated sensitivity confirms identical conclusions).
  3. Pooled pixel Dice dropped slightly for `A3` (`0.2190 → 0.1827`) due to doubled FPR (`0.00204 → 0.00451`) alongside higher recall (`0.5589 → 0.8783`); `20 m` (`n = 6`) underpowered (`p_holm ≥ 0.1875`).
  4. **Unverified items:** Continuous pixel-level `PR-AUC` cannot be recomputed post hoc (probability rasters not stored); `NB29` lacked raw `TP/FP/TN/FN` for pooled deltas on `MTU-Net/A1/A5/A7`; ESA `.SAFE` `MTD_MSIL2A.xml` files are absent locally (`0` XML files).
- **Failures (`0`):** None.
- **Preservation:** All existing source code, adapters, datasets, checkpoints, normalization stats, configs, NB27–NB30, and prior reports remain completely untouched.
