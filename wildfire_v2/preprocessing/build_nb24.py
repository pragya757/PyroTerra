"""Builder for PyroTerra V2.9 Notebook 24: Independent Siamese U-Net Training & Evaluation."""

from __future__ import annotations

from pathlib import Path
import nbformat as nbf

NB_PATH = Path(__file__).resolve().parents[1] / "notebooks" / "24_v29_siamese_unet_harmonized_training.ipynb"


def md(text: str):
    return nbf.v4.new_markdown_cell(text.strip() + "\n")


def code(text: str):
    return nbf.v4.new_code_cell(text.strip() + "\n")


def build() -> None:
    cells = []

    cells.append(md("""
# PyroTerra V2.9 — Siamese U-Net Complete Training, Evaluation & Visualization (`cabuar_harmonized_v1`)

**Experiment ID:** `PyroTerra_V29_CaBuAr_Harmonized_V1_SiameseUNet`  
**Architecture:** Unmodified V2.4 `SiameseUNet` (`9+9` ch, strictly shared `UNetEncoder`, signed-difference fusion `[F_pre, F_post, F_post - F_pre]`, `base_filters=32`, GroupNorm, ReLU, bilinear upsampling, `Dropout2d(0.2)`, **`8,900,865` trainable params**)  
**Dataset:** `wildfire_v2/data/processed/cabuar_harmonized_v1/` (uniform `float32`, ESA `N0400 -1000 DN` corrected on PB `>= 04.00` valid pixels)  
**Cohort:** `293 train (165 events) / 63 val (35 events) / 66 locked test (20 events)` = **`422` common paired+terrain samples**  
**Seeds:** `42`, `123`, `2024` (sequentially trained, independently checkpointed)

> **Execution provenance:** Three-seed training, validation-only threshold calibration, and one-time locked-test evaluation were executed sequentially by `wildfire_v2/training/v29_siamese_unet_harmonized_runner.py`. With `FORCE_RETRAIN = False`, this notebook loads the saved checkpoints, histories, metrics, and prediction archives for complete verification and visualization without accidentally retraining.  
> **Scope:** Independent of MTU-Net; does **not** add terrain/watershed conditioning (reserved for WST-MTUNet).
"""))

    # ── SECTION 1 ────────────────────────────────────────────────────────────
    cells.append(md("## 1. Experiment Configuration and Reproducibility"))
    cells.append(code("""
import hashlib
import json
import platform
import subprocess
import sys
from pathlib import Path

from IPython.display import Image as IPyImage, display
import matplotlib.pyplot as plt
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
from wildfire_v2.models.siamese_unet import SiameseUNet
from wildfire_v2.preprocessing.cabuar_io import (
    CaBuArDataset,
    load_cabuar_norm_stats,
    load_cabuar_terrain_norm_stats,
)
from wildfire_v2.preprocessing.vector_d4_augmentation import D4_BY_NAME, apply_d4_sample
from wildfire_v2.training.v29_mtu_net_runner import SEEDS, select_device, verify_protected_hashes
from wildfire_v2.training.v29_siamese_unet_harmonized_runner import (
    CFG_DIR, CKPT_DIR, FIG_DIR, FROZEN_CFG_PATH, HIST_DIR, OUT_ROOT,
    PRED_DIR, PROC_ROOT, REP_DIR, SPEC_NORM, SPLIT_CSV, TEST_DIR, VAL_DIR,
    TrainOnlySiameseD4Wrapper, build_siamese_model, reload_siamese_from_checkpoint,
)
from wildfire_v2.training.v29_stage2_mtunet_smoke_test import masked_bce_soft_dice

FORCE_RETRAIN = False
frozen_cfg = json.loads(FROZEN_CFG_PATH.read_text())
print(f"Platform: {platform.platform()} ({platform.machine()}) | PyTorch: {torch.__version__} | MPS: {torch.backends.mps.is_available()}")
print(f"Dataset root : {PROC_ROOT}")
print(f"Norm config  : {SPEC_NORM}")
print(f"Output root  : {OUT_ROOT}")
print(f"FORCE_RETRAIN: {FORCE_RETRAIN}")
print("Frozen protocol:", json.dumps(frozen_cfg["training_protocol"], indent=2))
"""))

    # ── SECTION 2 ────────────────────────────────────────────────────────────
    cells.append(md("## 2. Dataset and Event-Level Split Verification"))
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
assert len(ev["train"]) == 165 and len(ev["val"]) == 35 and len(ev["test"]) == 20
assert len(ev["train"] & ev["val"]) == 0 and len(ev["train"] & ev["test"]) == 0 and len(ev["val"] & ev["test"]) == 0
excl = sorted(mf.loc[mf["split"].eq("test") & (~mf["terrain_available"].astype(bool)), "sample_id"].tolist())
print("Excluded no-terrain test samples:", excl)
print("Zero event-ID overlap across train/val/test -> PASS")
"""))

    # ── SECTION 3 ────────────────────────────────────────────────────────────
    cells.append(md("## 3. Normalization Provenance Verification (Train-Only, Consistent Dedup)"))
    cells.append(code("""
s2_mean, s2_std, norm_meta = load_cabuar_norm_stats(SPEC_NORM)
assert norm_meta["computed_from_split"] == "train_only"
assert norm_meta["uses_val_or_test_pixels"] is False
assert float(norm_meta["reflectance_scale_factor"]) == 1.0
assert int(norm_meta["valid_pixels"]) == 187_358_501
print("Dataset version  :", norm_meta["dataset_version"])
print("Valid train px   :", f"{norm_meta['valid_pixels']:,} (pre={norm_meta['pre_valid_pixels']:,}, post={norm_meta['post_valid_pixels']:,})")
print("Dedup policy     :", norm_meta["deduplication_policy"])
display(pd.DataFrame({"band": norm_meta["bands"], "mean": s2_mean, "std": s2_std, "min": norm_meta["observed_min"], "max": norm_meta["observed_max"]}))
"""))

    # ── SECTION 4 ────────────────────────────────────────────────────────────
    cells.append(md("## 4. Siamese U-Net Architecture Initialization & Shared-Weight Check"))
    cells.append(code("""
device, dev_note = select_device()
model = build_siamese_model().to(device)
pc = count_parameters(model)
print(f"Device: {device} ({dev_note})")
print("Config:", json.dumps(model.get_config(), indent=2))
print("Parameters:", pc)
assert pc["trainable_params"] == 8_900_865
assert not hasattr(model, "terrain_encoder") and not hasattr(model, "watershed_pool")
# Verify ONE shared encoder instance (not duplicated)
assert len([n for n, _ in model.named_children() if "encoder" in n]) == 1
print("Single strictly shared UNetEncoder verified (no terrain/watershed modules) -> PASS")
"""))

    # ── SECTION 5 ────────────────────────────────────────────────────────────
    cells.append(md("## 5. DataLoader, D4 Augmentation & Real-Data Forward/Backward Check"))
    cells.append(code("""
ds_tr = CaBuArDataset(PROC_ROOT, SPLIT_CSV, "train", "siamese", SPEC_NORM, require_terrain=True)
ds_va = CaBuArDataset(PROC_ROOT, SPLIT_CSV, "val", "siamese", SPEC_NORM, require_terrain=True)
# Confirm train-only D4 guard refuses val/test
try:
    TrainOnlySiameseD4Wrapper(ds_va, seed=42)
    raise AssertionError("Should refuse val!")
except ValueError:
    print("TrainOnlySiameseD4Wrapper refuses split='val' -> PASS")

tr_wrap = TrainOnlySiameseD4Wrapper(ds_tr, seed=42)
b = next(iter(DataLoader(tr_wrap, batch_size=2, shuffle=False)))
xp, xq, y, vm = b["x_pre"].to(device), b["x_post"].to(device), b["mask"].to(device), b["valid_mask"].to(device)
out = model(xp, xq)
loss, bce, dice = masked_bce_soft_dice(out["burn_logits"], y, vm, pos_weight=1.0, smooth=1.0)
loss.backward()
gn = float(torch.nn.utils.clip_grad_norm_(model.parameters(), float("inf")).item())
assert torch.isfinite(loss) and np.isfinite(gn) and gn > 0
print(f"x_pre={tuple(xp.shape)} x_post={tuple(xq.shape)} d4={b['d4_op']} | loss={loss.item():.4f} (bce={bce:.4f}, dice={dice:.4f}) | gnorm={gn:.4f}")
del model, out, loss, xp, xq, y, vm
if device.type == "mps":
    torch.mps.empty_cache()
"""))

    # ── SECTION 6 ────────────────────────────────────────────────────────────
    cells.append(md("## 6. Sequential Three-Seed Training (`42`, `123`, `2024`)"))
    cells.append(code("""
all_done = all((CKPT_DIR / f"siamese_unet_seed_{s}_best.pt").exists() for s in SEEDS)
if FORCE_RETRAIN or not all_done:
    subprocess.run([sys.executable, "-u", str(PROJECT_ROOT / "wildfire_v2" / "training" / "v29_siamese_unet_harmonized_runner.py")], check=True)
else:
    print("All 3 completed Siamese U-Net checkpoints found — loading saved artifacts (no retraining).")
run_summaries = json.loads((VAL_DIR / "training_run_summaries.json").read_text())
display(pd.DataFrame(run_summaries))
"""))

    # ── SECTION 7 ────────────────────────────────────────────────────────────
    cells.append(md("## 7. Validation Monitoring and Checkpoint Selection Curves"))
    cells.append(code("""
display(IPyImage(filename=str(FIG_DIR / "training" / "siamese_three_seed_training_curves.png")))
for s in SEEDS:
    h = pd.read_csv(HIST_DIR / f"seed_{s}_history.csv")
    print(f"Seed {s}: epochs={len(h)}, final_train_loss={h['train_loss'].iloc[-1]:.4f}, final_val_loss={h['val_loss'].iloc[-1]:.4f}, max_val_rComp={h['val_rolling_composite'].max():.6f}")
"""))

    # ── SECTION 8 ────────────────────────────────────────────────────────────
    cells.append(md("## 8. Validation-Only Threshold Calibration (`[0.10, 0.90]` step `0.05`)"))
    cells.append(code("""
val_metrics = json.loads((VAL_DIR / "validation_metrics.json").read_text())
assert val_metrics["split"] == "val_only" and val_metrics["test_set_accessed"] is False
vrows = []
for s in SEEDS:
    e = val_metrics["per_seed"][str(s)]
    cm = e["metrics_at_selected_threshold"]
    vrows.append({
        "seed": s, "best_epoch": e["best_epoch"], "rComp": e["val_rolling_composite"],
        "val_pooled_AP": e["val_pooled_pr_auc"], "tau*": e["selected_threshold"],
        "val_P": cm["precision"], "val_R": cm["recall"], "val_Dice": cm["dice"], "val_IoU": cm["iou"],
    })
display(pd.DataFrame(vrows))
display(IPyImage(filename=str(FIG_DIR / "validation" / "siamese_val_threshold_curves.png")))
"""))

    # ── SECTION 9 ────────────────────────────────────────────────────────────
    cells.append(md("## 9. Locked-Test Evaluation (`66` Samples / `20` Events)"))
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
display(IPyImage(filename=str(FIG_DIR / "testing" / "siamese_confusion_matrices.png")))
display(IPyImage(filename=str(FIG_DIR / "testing" / "siamese_pr_curves.png")))
"""))

    # ── SECTION 10 ───────────────────────────────────────────────────────────
    cells.append(md("## 10. Per-Event Analysis, 3-Seed Summary & Bootstrap 95% CIs"))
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
display(IPyImage(filename=str(FIG_DIR / "testing" / "siamese_three_seed_and_per_event.png")))
ev_tbl = ev_df.groupby("event_id")[["valid_pos_px", "dice", "iou", "pr_auc", "precision", "recall"]].mean().round(4).sort_values("dice", ascending=False)
display(ev_tbl)
"""))

    # ── SECTION 11 ───────────────────────────────────────────────────────────
    cells.append(md("## 11. Prediction Visualizations & Georeferenced GeoTIFF Verification"))
    cells.append(code("""
display(IPyImage(filename=str(FIG_DIR / "satellite_visualizations" / "siamese_burned_area_comparisons.png")))
for s in SEEDS:
    tifs = sorted((PRED_DIR / f"seed_{s}" / "geotiffs").glob("*.tif"))
    assert len(tifs) == 66, f"Expected 66 GeoTIFFs for seed {s}, got {len(tifs)}"
    with rasterio.open(tifs[0]) as src:
        assert src.count == 4 and src.crs is not None
        crs_ex, shape_ex = str(src.crs), (src.height, src.width)
    print(f"Seed {s}: {len(tifs)} georeferenced 4-band GeoTIFFs verified (sample CRS={crs_ex}, shape={shape_ex})")
"""))

    # ── SECTION 12 ───────────────────────────────────────────────────────────
    cells.append(md("## 12. Final Experiment Integrity, Reload & Hash Checks"))
    cells.append(code("""
recheck = json.loads((TEST_DIR / "checkpoint_reload_verification.json").read_text())
print("Checkpoint reload verification (full vs inference):", json.dumps(recheck, indent=2))
for s in SEEDS:
    ck = torch.load(CKPT_DIR / f"siamese_unet_seed_{s}_best.pt", map_location="cpu", weights_only=False)
    assert ck["normalization_config_ref"]["dataset_version"] == "cabuar_harmonized_v1"
    assert recheck[str(s)]["max_abs_diff"] == 0.0
    with np.load(PRED_DIR / f"seed_{s}" / f"siamese_unet_seed_{s}_test_predictions.npz") as z:
        pr = z["probs"].astype(np.float32); vm = z["valid_masks"].astype(bool)
        assert bool(np.all(np.isfinite(pr[vm])))
ok_h, tot_h = verify_protected_hashes()
print(f"Protected V2.1-V2.7 baseline hashes: {ok_h}/{tot_h} unchanged.")
print("All Siamese U-Net integrity checks -> PASS")
"""))

    # ── SECTION 13 ───────────────────────────────────────────────────────────
    cells.append(md("## 13. Scientific Report & Side-by-Side Reference vs. MTU-Net Harmonized v1"))
    cells.append(code("""
rep_path = REP_DIR / "siamese_unet_harmonized_v1_report.md"
print(rep_path.read_text())
print("Notebook 24 complete — Siamese U-Net done. Stopping before WST-MTUNet.")
"""))

    nb = nbf.v4.new_notebook(cells=cells)
    nb.metadata["kernelspec"] = {"display_name": "Python 3", "language": "python", "name": "python3"}
    nb.metadata["language_info"] = {"name": "python", "version": "3.14"}
    NB_PATH.parent.mkdir(parents=True, exist_ok=True)
    nbf.write(nb, NB_PATH)
    print(f"Wrote {NB_PATH} ({len(cells)} cells)")


if __name__ == "__main__":
    build()
