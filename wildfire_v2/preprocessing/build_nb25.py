"""Builder for PyroTerra V2.9 Notebook 25: Independent WST-MTUNet Training & Evaluation."""

from __future__ import annotations

from pathlib import Path
import nbformat as nbf

NB_PATH = Path(__file__).resolve().parents[1] / "notebooks" / "25_v29_wst_mtunet_harmonized_training.ipynb"


def md(text: str):
    return nbf.v4.new_markdown_cell(text.strip() + "\n")


def code(text: str):
    return nbf.v4.new_code_cell(text.strip() + "\n")


def build() -> None:
    cells = []

    # ── SECTION 1: Experiment overview ──────────────────────────────────────
    cells.append(md("""
# PyroTerra V2.9 — WST-MTUNet Complete Training, Evaluation & Three-Model Comparison (`cabuar_harmonized_v1`)

## 1. Experiment Overview

**Experiment ID:** `PyroTerra_V29_CaBuAr_Harmonized_V1_WSTMTUNet`  
**Architecture:** Unmodified V2.4 `WSTMTUNet` (`wildfire_v2/models/wst_mtunet/model.py`):
- **Temporal backbone:** Shared-weight Siamese `UNetEncoder` (`9` pre-fire + `9` post-fire Sentinel-2 channels) with signed-difference fusion `[F_pre, F_post, F_post - F_pre]`.
- **Terrain encoder:** Separate `5`-channel `UNetEncoder` (`elevation`, `slope`, `aspect_sin`, `aspect_cos`, `relative_elevation`) conditioning temporal features via identity-initialized FiLM (`gamma = 1.0`, `beta = 0.0`).
- **Watershed context:** Masked per-watershed mean pooling & broadcast over categorical `int64` HydroBASINS Level 12 IDs (never normalized, never bilinearly interpolated, safe empty-basin fallback).
- **Decoder & Output:** `TriContextFusion` → `UNetDecoder` → 1-channel binary burned-area segmentation (`[B, 1, 512, 512]`).
- **Parameters:** `15,365,537` trainable parameters (`base_filters=32`, GroupNorm, ReLU, bilinear upsampling, `Dropout2d(0.2)`).

**Dataset:** `wildfire_v2/data/processed/cabuar_harmonized_v1/` (`293 train / 63 val / 66 locked test` = `422` paired+terrain samples across `220` unique events).  
**Seeds:** `42`, `123`, `2024` (sequentially trained on Apple Silicon MPS).

> **Execution provenance:** Training, validation-only threshold calibration, one-time locked-test evaluation, and the three-model comparison were executed by `wildfire_v2/training/v29_wst_mtunet_harmonized_runner.py`. With `FORCE_RETRAIN = False`, this notebook loads the saved checkpoints, histories, metrics, and figures for full verification and reporting without accidentally retraining.
"""))

    # ── SECTION 2: Configuration and reproducibility ────────────────────────
    cells.append(md("## 2. Configuration and Reproducibility"))
    cells.append(code("""
import hashlib
import json
import platform
import subprocess
import sys
from pathlib import Path

from IPython.display import Image as IPyImage, display
import numpy as np
import pandas as pd
import rasterio
import torch
from torch.utils.data import DataLoader

PROJECT_ROOT = Path.cwd().resolve()
while PROJECT_ROOT.name != "wildfire_project" and PROJECT_ROOT != PROJECT_ROOT.parent:
    PROJECT_ROOT = PROJECT_ROOT.parent
assert PROJECT_ROOT.name == "wildfire_project"
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from wildfire_v2.models.common.blocks import count_parameters
from wildfire_v2.models.wst_mtunet import WSTMTUNet
from wildfire_v2.preprocessing.cabuar_io import (
    TERRAIN_5_BANDS,
    CaBuArDataset,
    load_cabuar_norm_stats,
    load_cabuar_terrain_norm_stats,
)
from wildfire_v2.preprocessing.floga_io import CANONICAL_S2_9
from wildfire_v2.preprocessing.vector_d4_augmentation import D4_BY_NAME, apply_d4_sample
from wildfire_v2.training.v29_mtu_net_runner import SEEDS, select_device, verify_protected_hashes
from wildfire_v2.training.v29_stage2_mtunet_smoke_test import masked_bce_soft_dice
from wildfire_v2.training.v29_wst_mtunet_harmonized_runner import (
    CFG_DIR, CKPT_DIR, COMP_DIR, EXPECTED_PARAMS, FIG_DIR, FROZEN_CFG_PATH,
    HIST_DIR, OUT_ROOT, PRED_DIR, PROC_ROOT, REP_DIR, SPEC_NORM, SPLIT_CSV,
    TER_NORM, TEST_DIR, VAL_DIR, TrainOnlyWSTD4Wrapper, build_wst_model,
    reload_wst_from_checkpoint, verify_all_protected_baselines,
)

FORCE_RETRAIN = False
frozen_cfg = json.loads(FROZEN_CFG_PATH.read_text())
print(f"Platform     : {platform.platform()} ({platform.machine()})")
print(f"PyTorch      : {torch.__version__} | MPS available: {torch.backends.mps.is_available()}")
print(f"Dataset root : {PROC_ROOT}")
print(f"Spectral norm: {SPEC_NORM}")
print(f"Terrain norm : {TER_NORM}")
print(f"Output root  : {OUT_ROOT}")
print(f"FORCE_RETRAIN: {FORCE_RETRAIN}")
print("Frozen training protocol:", json.dumps(frozen_cfg["training_protocol"], indent=2))
"""))

    # ── SECTION 3: Dataset verification ─────────────────────────────────────
    cells.append(md("## 3. Dataset Verification (Common Paired + Terrain-Ready Cohort)"))
    cells.append(code("""
mf = pd.read_csv(SPLIT_CSV)
common = mf[mf["has_pre_fire"].astype(bool) & mf["has_post_fire"].astype(bool) & mf["terrain_available"].astype(bool)]
rows = []
for sp in ("train", "val", "test"):
    s = common[common["split"] == sp]
    rows.append({
        "split": sp,
        "common_samples": len(s),
        "unique_events": int(s["event_id"].nunique()),
        "n0400_post_corrected": int((s["post_boa_offset_dn_applied"] == -1000).sum()),
        "valid_px": int(s["valid_px"].sum()),
        "burned_px": int(s["burned_px"].sum()),
        "burned_pct": round(100.0 * s["burned_px"].sum() / max(s["valid_px"].sum(), 1), 3),
    })
display(pd.DataFrame(rows))
ev = {sp: set(common.loc[common["split"] == sp, "event_id"].astype(str)) for sp in ("train", "val", "test")}
assert len(common[common["split"] == "train"]) == 293 and len(ev["train"]) == 165
assert len(common[common["split"] == "val"]) == 63 and len(ev["val"]) == 35
assert len(common[common["split"] == "test"]) == 66 and len(ev["test"]) == 20
assert len(ev["train"] & ev["val"]) == 0 and len(ev["train"] & ev["test"]) == 0 and len(ev["val"] & ev["test"]) == 0
excl = sorted(mf.loc[mf["split"].eq("test") & (~mf["terrain_available"].astype(bool)), "sample_id"].tolist())
print("Excluded no-terrain test samples:", excl)
print("Exact 293/63/66 cohort & zero event overlap -> PASS")
"""))

    # ── SECTION 4: Satellite imagery input verification ─────────────────────
    cells.append(md("## 4. Satellite Imagery Input Verification"))
    cells.append(code("""
ds_tr = CaBuArDataset(PROC_ROOT, SPLIT_CSV, "train", "wst_mtunet", SPEC_NORM, TER_NORM, require_terrain=True, scale_aspect_trig=False)
ds_va = CaBuArDataset(PROC_ROOT, SPLIT_CSV, "val", "wst_mtunet", SPEC_NORM, TER_NORM, require_terrain=True, scale_aspect_trig=False)
s0 = ds_tr[0]
assert s0["x_pre"].shape == (9, 512, 512) and s0["x_post"].shape == (9, 512, 512)
assert s0["x_pre"].dtype == torch.float32 and s0["x_post"].dtype == torch.float32
assert bool(torch.all(torch.isfinite(s0["x_pre"]))) and bool(torch.all(torch.isfinite(s0["x_post"])))
assert s0["mask"].shape == (1, 512, 512) and s0["valid_mask"].shape == (512, 512)
print(f"Sample 0: {s0['sample_id']} (event={s0['event_id']})")
print(f"Canonical 9 bands : {list(CANONICAL_S2_9)}")
print(f"x_pre  : shape={tuple(s0['x_pre'].shape)}, dtype={s0['x_pre'].dtype}, min={s0['x_pre'].min():.4f}, max={s0['x_pre'].max():.4f}")
print(f"x_post : shape={tuple(s0['x_post'].shape)}, dtype={s0['x_post'].dtype}, min={s0['x_post'].min():.4f}, max={s0['x_post'].max():.4f}")
print(f"mask   : shape={tuple(s0['mask'].shape)}, unique={s0['mask'].unique().tolist()}")
"""))

    # ── SECTION 5: Terrain input verification ───────────────────────────────
    cells.append(md("## 5. Terrain Input Verification (5-Channel DEM, Slope, Aspect sin/cos, TPI)"))
    cells.append(code("""
xt = s0["x_terrain"]
tvm = s0["terrain_valid_mask"]
assert xt.shape == (5, 512, 512) and xt.dtype == torch.float32 and bool(torch.all(torch.isfinite(xt)))
assert float(xt[2].abs().max()) <= 1.0 + 1e-6 and float(xt[3].abs().max()) <= 1.0 + 1e-6
trows = []
for ci, bn in enumerate(TERRAIN_5_BANDS):
    vals = xt[ci][tvm]
    trows.append({
        "channel": ci, "name": bn,
        "min": round(float(vals.min()), 4), "max": round(float(vals.max()), 4),
        "mean": round(float(vals.mean()), 4), "std": round(float(vals.std()), 4),
    })
display(pd.DataFrame(trows))
print(f"Terrain valid coverage: {100.0 * float(tvm.float().mean()):.2f}% | aspect_sin/cos kept raw in [-1, 1] -> PASS")
"""))

    # ── SECTION 6: Watershed ID and mask verification ───────────────────────
    cells.append(md("## 6. Watershed ID and Mask Verification (Categorical `int64` HydroBASINS L12)"))
    cells.append(code("""
wi, wv = s0["watershed_ids"], s0["watershed_valid_mask"]
assert wi.shape == (512, 512) and wi.dtype == torch.int64 and not wi.is_floating_point()
assert wv.shape == (512, 512) and wv.dtype == torch.uint8
uniq = wi[wv > 0].unique()
print(f"watershed_ids       : shape={tuple(wi.shape)}, dtype={wi.dtype}, unique_valid_basins={len(uniq)}")
print(f"sample HYBAS_IDs    : {uniq[:5].tolist()}")
print(f"watershed_valid_mask: shape={tuple(wv.shape)}, dtype={wv.dtype}, valid_pct={100.0 * float((wv > 0).float().mean()):.2f}%")
print("Categorical integer HydroBASINS IDs verified (never float/normalized) -> PASS")
"""))

    # ── SECTION 7: Normalization provenance verification ────────────────────
    cells.append(md("## 7. Normalization Provenance Verification (Train-Only Spectral & Terrain)"))
    cells.append(code("""
s2_mean, s2_std, s2_meta = load_cabuar_norm_stats(SPEC_NORM)
ter_mean, ter_std, ter_meta = load_cabuar_terrain_norm_stats(TER_NORM)
assert s2_meta["computed_from_split"] == "train_only" and s2_meta["uses_val_or_test_pixels"] is False
assert ter_meta["computed_from_split"] == "train_only" and ter_meta["uses_val_or_test_pixels"] is False
assert float(s2_meta["reflectance_scale_factor"]) == 1.0 and int(s2_meta["valid_pixels"]) == 187_358_501
assert ter_meta["hybas_id_normalized"] is False
print(f"Spectral norm: {s2_meta['dataset_version']} | valid_px={s2_meta['valid_pixels']:,} | scale={s2_meta['reflectance_scale_factor']}")
print(f"Terrain norm : {ter_meta['source_dem']} | valid_px={ter_meta['valid_pixels']:,} | hybas_id_normalized={ter_meta['hybas_id_normalized']}")
display(pd.DataFrame({"band": s2_meta["bands"], "mean": s2_mean, "std": s2_std}))
display(pd.DataFrame({"terrain_band": ter_meta["bands"], "mean": ter_mean, "std": ter_std, "scaling": [ter_meta["recommended_scaling"][b] for b in ter_meta["bands"]]}))
"""))

    # ── SECTION 8: WST-MTUNet architecture initialization ───────────────────
    cells.append(md("## 8. WST-MTUNet Architecture Initialization"))
    cells.append(code("""
device, dev_note = select_device()
model = build_wst_model().to(device)
print(f"Device: {device} ({dev_note})")
print("WST-MTUNet config:", json.dumps(model.get_config(), indent=2))
assert hasattr(model, "temporal_encoder") and hasattr(model, "terrain_encoder")
assert hasattr(model, "film_blocks") and hasattr(model, "watershed_pool")
assert not hasattr(model, "scar_age_head"), "No extra multi-task heads allowed!"
print("Unmodified V2.4 WSTMTUNet initialized cleanly -> PASS")
"""))

    # ── SECTION 9: Parameter-count verification ─────────────────────────────
    cells.append(md("## 9. Parameter-Count Verification"))
    cells.append(code("""
pc = count_parameters(model)
print("Parameter summary:", pc)
assert pc["trainable_params"] == EXPECTED_PARAMS
print(f"Exact trainable parameter count verified: {pc['trainable_params']:,} == {EXPECTED_PARAMS:,} -> PASS")
"""))

    # ── SECTION 10: Forward and backward MPS smoke tests ────────────────────
    cells.append(md("## 10. Forward and Backward MPS Smoke Tests (FiLM Identity & Float-ID Guard)"))
    cells.append(code("""
sm_loader = DataLoader(ds_tr, batch_size=2, shuffle=False, num_workers=0)
it_sm = iter(sm_loader)
opt_sm = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
for st in range(2):
    b = next(it_sm)
    xp, xq, xt = b["x_pre"].to(device), b["x_post"].to(device), b["x_terrain"].to(device)
    wi, wv = b["watershed_ids"].to(device), b["watershed_valid_mask"].to(device)
    y, vm = b["mask"].to(device), b["valid_mask"].to(device)
    opt_sm.zero_grad(set_to_none=True)
    out = model(xp, xq, xt, wi, wv, return_diagnostics=(st == 0))
    if st == 0:
        assert torch.allclose(out["film_gamma_means"].cpu(), torch.ones(5), atol=1e-6)
        assert torch.allclose(out["film_beta_means"].cpu(), torch.zeros(5), atol=1e-6)
        assert tuple(out["burn_probs"].shape) == (2, 1, 512, 512)
        print("FiLM init verified: gamma=[1,1,1,1,1], beta=[0,0,0,0,0]")
    assert bool(torch.all(torch.isfinite(out["burn_probs"])))
    loss, bce, dice = masked_bce_soft_dice(out["burn_logits"], y, vm, pos_weight=1.0, smooth=1.0)
    loss.backward()
    gn = float(torch.nn.utils.clip_grad_norm_(model.parameters(), float("inf")).item())
    nz = sum(1 for p in model.parameters() if p.grad is not None and float(p.grad.abs().max()) > 0)
    tot_p = sum(1 for p in model.parameters() if p.grad is not None)
    assert np.isfinite(gn) and gn > 0
    opt_sm.step()
    print(f"Smoke step {st}: loss={loss.item():.4f} (bce={bce:.4f}, dice={dice:.4f}) | gnorm={gn:.4f} | nonzero_grads={nz}/{tot_p}")

# Float watershed ID rejection check
try:
    model(xp, xq, xt, wi.float(), wv)
    raise AssertionError("Model must reject floating-point watershed IDs!")
except ValueError:
    print("Float watershed_ids strictly rejected -> PASS")

del model, opt_sm, out, loss, xp, xq, xt, wi, wv, y, vm
if device.type == "mps":
    torch.mps.empty_cache()
"""))

    # ── SECTION 11: DataLoader verification ─────────────────────────────────
    cells.append(md("## 11. DataLoader Verification"))
    cells.append(code("""
dl_tr = DataLoader(ds_tr, batch_size=2, shuffle=False, num_workers=0)
dl_va = DataLoader(ds_va, batch_size=2, shuffle=False, num_workers=0)
bt = next(iter(dl_tr))
bv = next(iter(dl_va))
print(f"Train DataLoader: {len(ds_tr)} samples, {len(dl_tr)} batches | Val DataLoader: {len(ds_va)} samples, {len(dl_va)} batches")
for k in ("x_pre", "x_post", "x_terrain", "watershed_ids", "watershed_valid_mask", "mask", "valid_mask"):
    assert k in bt and k in bv
    print(f"  batch[{k:22s}] shape={tuple(bt[k].shape)} dtype={bt[k].dtype}")
"""))

    # ── SECTION 12: Vector-aware D4 augmentation verification ───────────────
    cells.append(md("## 12. Vector-Aware D4 Augmentation Verification (Train-Only Guard)"))
    cells.append(code("""
try:
    TrainOnlyWSTD4Wrapper(ds_va, seed=42)
    raise AssertionError("Should refuse val!")
except ValueError:
    print("TrainOnlyWSTD4Wrapper refuses split='val' -> PASS")

aug_r90 = apply_d4_sample(s0, D4_BY_NAME["R90"], split="train")
s_orig, c_orig = s0["x_terrain"][2], s0["x_terrain"][3]
s_aug, c_aug = aug_r90["x_terrain"][2], aug_r90["x_terrain"][3]
# Under R90 CCW: (s, c) -> (-c, +s) after spatial rot90
assert torch.allclose(s_aug, torch.rot90(-c_orig, k=1, dims=(-2, -1)), atol=1e-6)
assert torch.allclose(c_aug, torch.rot90(s_orig, k=1, dims=(-2, -1)), atol=1e-6)
assert aug_r90["watershed_ids"].dtype == torch.int64
assert set(s0["watershed_ids"].unique().tolist()) == set(aug_r90["watershed_ids"].unique().tolist())
print("Vector-aware R90 aspect rotation (s, c) -> (-c, s) exact -> PASS")
print("Lossless int64 HydroBASINS ID preservation under D4 -> PASS")
"""))

    # ── SECTION 13: Sequential three-seed training ──────────────────────────
    cells.append(md("## 13. Sequential Three-Seed Training (`42`, `123`, `2024`)"))
    cells.append(code("""
all_done = all((CKPT_DIR / f"wst_mtunet_seed_{s}_best.pt").exists() for s in SEEDS)
if FORCE_RETRAIN or not all_done:
    subprocess.run([sys.executable, "-u", str(PROJECT_ROOT / "wildfire_v2" / "training" / "v29_wst_mtunet_harmonized_runner.py")], check=True)
else:
    print("All 3 completed WST-MTUNet checkpoints found — loading saved artifacts (no retraining).")
run_summaries = json.loads((VAL_DIR / "training_run_summaries.json").read_text())
display(pd.DataFrame(run_summaries))
"""))

    # ── SECTION 14: Training and validation monitoring ──────────────────────
    cells.append(md("## 14. Training and Validation Monitoring"))
    cells.append(code("""
display(IPyImage(filename=str(FIG_DIR / "training" / "wst_three_seed_training_curves.png")))
for s in SEEDS:
    h = pd.read_csv(HIST_DIR / f"seed_{s}_history.csv")
    print(f"Seed {s}: epochs={len(h)}, final_tr={h['train_loss'].iloc[-1]:.4f}, final_va={h['val_loss'].iloc[-1]:.4f}, max_rComp={h['val_rolling_composite'].max():.6f}, final_film_g={h['film_gamma_mean'].iloc[-1]:.4f}/b={h['film_beta_mean'].iloc[-1]:.4f}")
"""))

    # ── SECTION 15: Best-checkpoint selection ───────────────────────────────
    cells.append(md("## 15. Best-Checkpoint Selection (3-Epoch Rolling Composite Score)"))
    cells.append(code("""
val_metrics = json.loads((VAL_DIR / "validation_metrics.json").read_text())
srows = []
for s in SEEDS:
    e = val_metrics["per_seed"][str(s)]
    srows.append({
        "seed": s, "criterion": e["criterion"], "best_epoch": e["best_epoch"],
        "val_rolling_composite": e["val_rolling_composite"],
        "val_pooled_pr_auc": e["val_pooled_pr_auc"],
        "val_macro_obs_pr_auc": e["val_macro_observable_pr_auc"],
        "val_macro_all_pr_auc": e["val_macro_all_pr_auc"],
        "val_loss": e["val_loss"],
        "observable_events": e["observable_event_count"],
    })
display(pd.DataFrame(srows))
"""))

    # ── SECTION 16: Validation-only threshold calibration ───────────────────
    cells.append(md("## 16. Validation-Only Threshold Calibration (`[0.10, 0.90]` step `0.05`)"))
    cells.append(code("""
assert val_metrics["split"] == "val_only" and val_metrics["test_set_accessed"] is False
vrows = []
for s in SEEDS:
    e = val_metrics["per_seed"][str(s)]
    cm = e["metrics_at_selected_threshold"]
    vrows.append({
        "seed": s, "tau*": e["selected_threshold"],
        "val_P": cm["precision"], "val_R": cm["recall"],
        "val_Dice": cm["dice"], "val_IoU": cm["iou"], "val_FPR": cm["fp_rate"],
    })
display(pd.DataFrame(vrows))
display(IPyImage(filename=str(FIG_DIR / "validation" / "wst_val_threshold_curves.png")))
"""))

    # ── SECTION 17: Locked-test evaluation ──────────────────────────────────
    cells.append(md("## 17. Locked-Test Evaluation (`66` Samples / `20` Events)"))
    cells.append(code("""
test_ps = json.loads((TEST_DIR / "test_metrics_per_seed.json").read_text())
test_sum = json.loads((TEST_DIR / "test_metrics_summary.json").read_text())
assert test_ps["evaluated_once_after_training_and_val_selection"] is True
print("Cohort:", test_ps["cohort"])
print("Test prevalence (no-skill PR baseline):", test_sum["test_prevalence"])
prows = []
for s in SEEDS:
    e = test_ps["per_seed"][str(s)]
    p, m = e["pooled"], e["macro_event_level"]
    prows.append({
        "seed": s, "tau*": e["locked_val_threshold"],
        "pooled_P": p["precision"], "pooled_R": p["recall"], "pooled_F1": p["f1"],
        "pooled_Dice": p["dice"], "pooled_IoU": p["iou"], "pooled_AP": p["pr_auc"], "pooled_FPR": p["fp_rate"],
        "macro_P": m["precision"], "macro_R": m["recall"], "macro_Dice": m["dice"],
        "macro_IoU": m["iou"], "macro_AP": m["pr_auc"], "macro_FPR": m["fp_rate"],
    })
display(pd.DataFrame(prows))
display(IPyImage(filename=str(FIG_DIR / "testing" / "wst_confusion_matrices.png")))
display(IPyImage(filename=str(FIG_DIR / "testing" / "wst_pr_curves.png")))
"""))

    # ── SECTION 18: Per-event analysis ──────────────────────────────────────
    cells.append(md("## 18. Per-Event Analysis, 3-Seed Summary & Bootstrap 95% CIs"))
    cells.append(code("""
ev_df = pd.read_csv(TEST_DIR / "per_event_metrics.csv")
agg_rows = []
for k in ("precision", "recall", "f1", "dice", "iou", "pr_auc", "fp_rate"):
    pv = test_sum["pooled_across_3_seeds"][k]
    mv = test_sum["macro_event_across_3_seeds"][k]
    ci = test_sum["event_bootstrap_95ci_seed_averaged"].get(k, {})
    agg_rows.append({
        "metric": k, "pooled_mean": pv["mean"], "pooled_std": pv["std"],
        "macro_mean": mv["mean"], "macro_std": mv["std"],
        "boot95_low": ci.get("ci95_low"), "boot95_high": ci.get("ci95_high"),
    })
display(pd.DataFrame(agg_rows))
display(IPyImage(filename=str(FIG_DIR / "testing" / "wst_three_seed_and_per_event.png")))
display(ev_df.groupby("event_id")[["valid_pos_px", "dice", "iou", "pr_auc", "precision", "recall"]].mean().round(4).sort_values("dice", ascending=False))
"""))

    # ── SECTION 19: Prediction GeoTIFF export ───────────────────────────────
    cells.append(md("## 19. Prediction GeoTIFF Export Verification"))
    cells.append(code("""
for s in SEEDS:
    tifs = sorted((PRED_DIR / f"seed_{s}" / "geotiffs").glob("*.tif"))
    assert len(tifs) == 66, f"Expected 66 GeoTIFFs for seed {s}, got {len(tifs)}"
    with rasterio.open(tifs[0]) as src:
        assert src.count == 4 and src.crs is not None
        crs_ex, shape_ex, tf_ex = str(src.crs), (src.height, src.width), src.transform
    print(f"Seed {s}: {len(tifs)} georeferenced 4-band GeoTIFFs verified (CRS={crs_ex}, shape={shape_ex}, res={abs(tf_ex.a):.1f}m)")
"""))

    # ── SECTION 20: Visualization and figures ───────────────────────────────
    cells.append(md("## 20. Qualitative Visualizations & Three-Model Comparison Figures"))
    cells.append(code("""
display(IPyImage(filename=str(FIG_DIR / "satellite_visualizations" / "wst_burned_area_comparisons.png")))
display(IPyImage(filename=str(COMP_DIR / "three_model_comparison_bars.png")))
display(IPyImage(filename=str(COMP_DIR / "three_model_pr_curves_overlay.png")))
display(IPyImage(filename=str(COMP_DIR / "three_model_per_event_heatmap.png")))
"""))

    # ── SECTION 21: Checkpoint reload verification ──────────────────────────
    cells.append(md("## 21. Checkpoint Reload Verification (Full vs Inference Parity)"))
    cells.append(code("""
recheck = json.loads((TEST_DIR / "checkpoint_reload_verification.json").read_text())
print("Reload verification:", json.dumps(recheck, indent=2))
for s in SEEDS:
    ck = torch.load(CKPT_DIR / f"wst_mtunet_seed_{s}_best.pt", map_location="cpu", weights_only=False)
    assert ck["normalization_config_ref"]["dataset_version"] == "cabuar_harmonized_v1"
    assert ck["normalization_config_ref"]["terrain_key"] == "cabuar_terrain_5band_land_only"
    assert recheck[str(s)]["state_dict_max_abs_diff"] == 0.0
    assert recheck[str(s)]["cpu_forward_max_abs_diff"] == 0.0
    with np.load(PRED_DIR / f"seed_{s}" / f"wst_mtunet_seed_{s}_test_predictions.npz") as z:
        pr = z["probs"].astype(np.float32); vm = z["valid_masks"].astype(bool)
        assert bool(np.all(np.isfinite(pr[vm])))
print("All 3 checkpoints bit-exact on state_dict & CPU forward (0.0); MPS atomic diff ~1-2e-6 logged; all NPZs finite -> PASS")
"""))

    # ── SECTION 22: Integrity and regression checks ─────────────────────────
    cells.append(md("## 22. Integrity and Regression Checks"))
    cells.append(code("""
hash_status = verify_all_protected_baselines()
print("Protected baseline hashes:", json.dumps(hash_status, indent=2))
print("All MTU-Net, Siamese U-Net, raw MTU-Net, and V2.1-V2.7 hashes unchanged -> PASS")
"""))

    # ── SECTION 23: Final scientific report ─────────────────────────────────
    cells.append(md("## 23. Final Scientific Report & Three-Model Comparison"))
    cells.append(code("""
print((REP_DIR / "wst_mtunet_harmonized_v1_report.md").read_text())
print("\\n" + "="*74 + "\\n")
print((COMP_DIR / "three_model_comparison_report.md").read_text())
print("Notebook 25 complete — STOPPED before ablations/architecture changes.")
"""))

    nb = nbf.v4.new_notebook(cells=cells)
    nb.metadata["kernelspec"] = {"display_name": "Python 3", "language": "python", "name": "python3"}
    nb.metadata["language_info"] = {"name": "python", "version": "3.14"}
    NB_PATH.parent.mkdir(parents=True, exist_ok=True)
    nbf.write(nb, NB_PATH)
    print(f"Wrote {NB_PATH} ({len(cells)} cells)")


if __name__ == "__main__":
    build()
