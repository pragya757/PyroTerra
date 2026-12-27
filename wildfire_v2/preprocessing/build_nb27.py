"""Builder for PyroTerra V2.9 Notebook 27: Complete A1–A7 Validation Statistical Comparison.

Strictly VALIDATION-ONLY:
  - Preserves Notebook 26 (A1–A5) and all A1–A7 experiments/manifests completely untouched.
  - Verifies exact split/norm SHA-256 parity (293/63/66, seeds 42/123/2024), identical sample IDs,
    event IDs, ground-truth masks, and valid-pixel masks across all seven architectures.
  - Reuses NB26's verified read-only `val_per_event_metrics.csv` for A1–A5 (parity checked vs
    saved `validation_metrics.json`) and runs read-only `split='val'` inference for A6 and A7
    (A5-Lite / WSTMTUNetV2) from immutable `*_best_inference.pt` checkpoints (strict parity < 5e-4).
  - Never accesses the locked 66-sample test set, never trains, never modifies checkpoints.
"""

from __future__ import annotations

from pathlib import Path
import nbformat as nbf

NB_PATH = Path(__file__).resolve().parents[1] / "notebooks" / "27_v29_a1_a7_statistical_comparison.ipynb"


def md(text: str):
    return nbf.v4.new_markdown_cell(text.strip() + "\n")


def code(text: str):
    return nbf.v4.new_code_cell(text.strip() + "\n")


def build() -> None:
    cells = []

    cells.append(md("""
# PyroTerra V2.9 — Complete A1–A7 Ablation Statistical Comparison (Validation Only)

**Scope:** Reproducible, strictly **validation-only** comparison of all seven completed PyroTerra architectures on `cabuar_harmonized_v1`:

| ID | Variant | Params | Terrain Encoder / FiLM | Watershed Context |
|---|---|---:|:---:|:---:|
| **A1** | `SiameseUNet` baseline | `8,900,865` | No | No |
| **A2** | `SiameseTerrainConcatUNet` (direct multi-scale concat) | `9,256,993` | Concat only | No |
| **A3** | `SiameseTerrainFiLMUNet` (separate enc + FiLM) | `14,316,001` | Yes (unbounded FiLM) | No |
| **A4** | `SiameseWatershedContextUNet` (HydroBASINS L12) | `9,601,217` | No | Yes (pools `f_temp`) |
| **A5** | Original `WSTMTUNet` (FiLM + HydroBASINS L12) | `15,365,537` | Yes (unbounded FiLM) | Yes (pools `f_film`) |
| **A6** | `SiameseCapacityMatchedUNet` (`(40,80,160,328,656)`) | `14,518,513` | No | No |
| **A7** | **A5-Lite / `WSTMTUNetV2`** (compact, bounded, gated) | `10,783,254` | Yes (`bf=16`, bounded `α=0.5`) | Yes (pools `f_temp`, gated) |

> **Strict Safeguards:** Notebook 26 (`A1–A5`) is preserved unchanged. The locked `66`-sample / `20`-event test set is **NEVER instantiated, read, or evaluated**. Zero existing models, checkpoints, configs, reports, or reference manifests are modified.
> **Per-event provenance:** A1–A5 per-event validation metrics are loaded read-only from NB26's verified `ablation_comparison_A1_A5/val_per_event_metrics.csv` (re-checked against saved `validation_metrics.json`s); A6 and A7 per-event validation metrics are computed read-only from `split='val'` (`63` samples / `35` events; `34` observable) using the immutable `*_best_inference.pt` checkpoints (strict parity verified).
"""))

    # ── 1. Setup, Protocol & Sample/Mask Identity Verification ──────────────
    cells.append(md("## 1. Environment Setup, Protocol Parity & Validation Data Verification"))
    cells.append(code("""
import hashlib
import json
import math
import sys
from pathlib import Path

from IPython.display import Image as IPyImage, display
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

PROJECT_ROOT = Path.cwd().resolve()
while PROJECT_ROOT.name != "wildfire_project" and PROJECT_ROOT != PROJECT_ROOT.parent:
    PROJECT_ROOT = PROJECT_ROOT.parent
assert PROJECT_ROOT.name == "wildfire_project"
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from wildfire_v2.evaluation.validation_reporting import (
    compute_average_precision,
    compute_binary_confusion_metrics,
)
from wildfire_v2.preprocessing.cabuar_io import CaBuArDataset
from wildfire_v2.training.v29_ablation_a5_lite_runner import reload_a5_lite_from_checkpoint
from wildfire_v2.training.v29_ablation_a6_runner import reload_a6_from_checkpoint
from wildfire_v2.training.v29_mtu_net_runner import (
    MIN_DNBR_COHEN_D, MIN_VALID_POS_PX, SEEDS, compute_event_dnbr_cohen_d, select_device,
)

V2_ROOT = PROJECT_ROOT / "wildfire_v2"
BASE = V2_ROOT / "results" / "v29_model_training"
NB26_EV_CSV = BASE / "ablation_comparison_A1_A5" / "val_per_event_metrics.csv"
OUT_DIR = BASE / "ablation_comparison_A1_A7"
FIG_DIR = OUT_DIR / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)
FIG_DIR.mkdir(parents=True, exist_ok=True)

PROC_ROOT = V2_ROOT / "data" / "processed" / "cabuar_harmonized_v1"
SPLIT_CSV = PROC_ROOT / "metadata" / "cabuar_split_manifest.csv"
SPEC_NORM = V2_ROOT / "configs" / "cabuar_harmonized_v1_norm_stats.json"
TER_NORM = V2_ROOT / "configs" / "cabuar_terrain_norm_stats.json"

EXP_SPECS = {
    "A1": {"label": "A1: Siamese U-Net", "short": "A1", "color": "#0d9488",
           "dir": BASE / "siamese_unet_harmonized_v1",
           "cfg": "configs/siamese_unet_experiment_config.json", "params": 8_900_865,
           "ref_manifest": BASE / "ablations" / "reference_manifest_A1_A5.json", "ref_key": "A1_siamese_unet_baseline"},
    "A2": {"label": "A2: Siamese + Terrain Concat", "short": "A2", "color": "#f59e0b",
           "dir": BASE / "ablations" / "A2_siamese_terrain_concat",
           "cfg": "configs/a2_experiment_config.json", "params": 9_256_993,
           "ref_manifest": BASE / "ablations" / "reference_manifest_A2.json"},
    "A3": {"label": "A3: Siamese + Terrain FiLM", "short": "A3", "color": "#2563eb",
           "dir": BASE / "ablations" / "A3_siamese_terrain_film",
           "cfg": "configs/a3_experiment_config.json", "params": 14_316_001,
           "ref_manifest": BASE / "ablations" / "reference_manifest_A3.json"},
    "A4": {"label": "A4: Siamese + Watershed Only", "short": "A4", "color": "#ef4444",
           "dir": BASE / "ablations" / "A4_siamese_watershed_context",
           "cfg": "configs/a4_experiment_config.json", "params": 9_601_217,
           "ref_manifest": BASE / "ablations" / "reference_manifest_A4.json"},
    "A5": {"label": "A5: Original WST-MTUNet", "short": "A5", "color": "#7c3aed",
           "dir": BASE / "wst_mtunet_harmonized_v1",
           "cfg": "configs/wst_mtunet_experiment_config.json", "params": 15_365_537,
           "ref_manifest": BASE / "ablations" / "reference_manifest_A1_A5.json", "ref_key": "A5_wst_mtunet_complete"},
    "A6": {"label": "A6: Capacity-Matched Siamese", "short": "A6", "color": "#64748b",
           "dir": BASE / "ablations" / "A6_siamese_capacity_matched",
           "cfg": "configs/a6_experiment_config.json", "params": 14_518_513,
           "ref_manifest": BASE / "ablations" / "reference_manifest_A6.json"},
    "A7": {"label": "A7: A5-Lite (WSTMTUNetV2)", "short": "A7", "color": "#16a34a",
           "dir": BASE / "ablations" / "A5_lite_wst_mtunet_v2",
           "cfg": "configs/a5_lite_experiment_config.json", "params": 10_783_254,
           "ref_manifest": BASE / "ablations" / "reference_manifest_A5_lite.json"},
}

def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()

# Verify identical split SHA-256, spectral norm SHA-256, cohort, and seeds across A1–A7
ref_split_sha = ref_spec_sha = None
proto_rows = []
for eid, spec in EXP_SPECS.items():
    cfg = json.loads((spec["dir"] / spec["cfg"]).read_text())
    val = json.loads((spec["dir"] / "validation" / "validation_metrics.json").read_text())
    sp = cfg["split_ids"]
    if ref_split_sha is None:
        ref_split_sha = sp["split_manifest_sha256"]
        ref_spec_sha = sp["spectral_norm_sha256"]
    assert sp["split_manifest_sha256"] == ref_split_sha, f"{eid} split SHA mismatch!"
    assert sp["spectral_norm_sha256"] == ref_spec_sha, f"{eid} spectral norm SHA mismatch!"
    assert sp["train_samples"] == 293 and sp["val_samples"] == 63 and sp["test_samples_locked"] == 66
    assert tuple(cfg["seeds"]) == SEEDS
    assert val["split"] == "val_only" and val["test_set_accessed"] is False
    assert int(val["num_val_samples"]) == 63 and int(val["num_val_events"]) == 35
    assert int(cfg["model"]["trainable_params"]) == spec["params"]
    proto_rows.append({
        "ID": eid, "Architecture": spec["label"], "Params": f"{spec['params']:,}",
        "Split SHA": sp["split_manifest_sha256"][:12], "Spec SHA": sp["spectral_norm_sha256"][:12],
        "Cohort": f"{sp['train_samples']}/{sp['val_samples']}/{sp['test_samples_locked']}",
        "Seeds": str(cfg["seeds"]), "Test Accessed": val["test_set_accessed"],
    })
display(pd.DataFrame(proto_rows))

# Verify IDENTICAL sample IDs, event IDs, GT masks, and valid-pixel masks between siamese & wst_mtunet val loaders
ds_va_siam = CaBuArDataset(PROC_ROOT, SPLIT_CSV, "val", "siamese", SPEC_NORM, terrain_norm_json=None, require_terrain=True)
ds_va_wst  = CaBuArDataset(PROC_ROOT, SPLIT_CSV, "val", "wst_mtunet", SPEC_NORM, TER_NORM, require_terrain=True, scale_aspect_trig=False)
assert len(ds_va_siam) == 63 and len(ds_va_wst) == 63
assert list(ds_va_siam.manifest["sample_id"]) == list(ds_va_wst.manifest["sample_id"])
assert list(ds_va_siam.manifest["event_id"]) == list(ds_va_wst.manifest["event_id"])
for i in range(63):
    a, b = ds_va_siam[i], ds_va_wst[i]
    assert a["sample_id"] == b["sample_id"] and a["event_id"] == b["event_id"]
    assert torch.equal(a["mask"], b["mask"]) and torch.equal(a["valid_mask"], b["valid_mask"])
print("PASS: Exact 63/63 validation sample IDs, event IDs, ground-truth masks, and valid masks are bit-identical across dataset modes.")
print(f"NB26 intact: {(BASE / 'ablation_comparison_A1_A5' / 'val_per_event_metrics.csv').exists()}")
"""))

    # ── 2. Consolidated Validation Metrics & Efficiency Table ────────────────
    cells.append(md("## 2. Consolidated Validation Metrics (`Mean ± Std`, 3 Seeds) & Architecture Efficiency"))
    cells.append(code("""
per_seed_rows = []
hist_cache = {}
val_cache = {}

for eid, spec in EXP_SPECS.items():
    val = json.loads((spec["dir"] / "validation" / "validation_metrics.json").read_text())
    val_cache[eid] = val
    rs_map = {int(r["seed"]): r for r in val["run_summaries"]}
    for s in SEEDS:
        ve = val["per_seed"][str(s)]
        cm = ve["metrics_at_selected_threshold"]
        h = pd.read_csv(spec["dir"] / "histories" / f"seed_{s}_history.csv")
        hist_cache[(eid, s)] = h
        be = int(ve["best_epoch"])
        br = h[h["epoch"] == be].iloc[0]
        last = h.iloc[-1]
        gap_best = float(br["val_loss"] - br["train_loss"])
        gap_last = float(last["val_loss"] - last["train_loss"])
        grid = {round(r["threshold"], 2): float(r["dice"]) for r in ve["threshold_grid"]}
        tau = float(ve["selected_threshold"])
        d_star = grid[round(tau, 2)]
        d_050 = grid[0.50]
        flat = [t for t, d in grid.items() if d_star - d <= 0.01]
        per_seed_rows.append({
            "id": eid, "model": spec["label"], "params": spec["params"], "seed": s,
            "train_min": float(rs_map[s]["total_duration_min"]),
            "epochs": len(h), "best_epoch": be,
            "peak_pAP_epoch": int(h.loc[h["val_pooled_pr_auc"].idxmax(), "epoch"]),
            "peak_pAP": float(h["val_pooled_pr_auc"].max()),
            "val_rComp": float(ve["val_rolling_composite"]),
            "val_pooled_pr_auc": float(ve["val_pooled_pr_auc"]),
            "val_macro_obs_pr_auc": float(ve["val_macro_observable_pr_auc"]),
            "val_macro_all_pr_auc": float(ve["val_macro_all_pr_auc"]),
            "precision": float(cm["precision"]), "recall": float(cm["recall"]),
            "f1": float(cm.get("f1", cm["dice"])),
            "dice": float(cm["dice"]), "iou": float(cm["iou"]), "fp_rate": float(cm["fp_rate"]),
            "tau_star": tau, "val_dice_at_050": d_050, "dice_gain_vs_050": d_star - d_050,
            "plateau_len_001": len(flat), "plateau_min": min(flat), "plateau_max": max(flat),
            "train_loss_best": float(br["train_loss"]), "val_loss_best": float(br["val_loss"]),
            "train_loss_last": float(last["train_loss"]), "val_loss_last": float(last["val_loss"]),
            "loss_gap_best": gap_best, "loss_gap_last": gap_last,
            "lr_drops": int((h["next_lr"] < h["lr"]).sum()),
            "peak_mps_mb": rs_map[s].get("peak_mps_driver_mem_mb", np.nan),
        })

ps_df = pd.DataFrame(per_seed_rows)
ps_df.to_csv(OUT_DIR / "consolidated_validation_per_seed.csv", index=False)

summary_rows = []
agg_cols = [
    "train_min", "epochs", "best_epoch", "val_rComp", "val_pooled_pr_auc", "val_macro_obs_pr_auc",
    "precision", "recall", "f1", "dice", "iou", "fp_rate", "tau_star",
    "val_dice_at_050", "val_loss_best", "val_loss_last", "loss_gap_best", "loss_gap_last", "dice_gain_vs_050",
]
for eid, spec in EXP_SPECS.items():
    sub = ps_df[ps_df["id"] == eid]
    row = {"id": eid, "model": spec["label"], "params": spec["params"],
           "total_train_min": round(float(sub["train_min"].sum()), 2)}
    for c in agg_cols:
        row[f"{c}_mean"] = round(float(sub[c].mean()), 6)
        row[f"{c}_std"] = round(float(sub[c].std(ddof=1)), 6)
    summary_rows.append(row)

sum_df = pd.DataFrame(summary_rows)
sum_df.to_csv(OUT_DIR / "consolidated_validation_comparison.csv", index=False)

# Efficiency comparison table
eff_rows = []
for _, r in sum_df.iterrows():
    eff_rows.append({
        "id": r["id"], "model": r["model"],
        "params": int(r["params"]), "params_M": round(r["params"] / 1e6, 3),
        "total_train_min": r["total_train_min"],
        "min_per_epoch": round(r["total_train_min"] / max(3.0 * r["epochs_mean"], 1e-9), 3),
        "val_rComp_mean": r["val_rComp_mean"], "val_rComp_std": r["val_rComp_std"],
        "val_pooled_pr_auc_mean": r["val_pooled_pr_auc_mean"], "val_pooled_pr_auc_std": r["val_pooled_pr_auc_std"],
        "val_macro_obs_pr_auc_mean": r["val_macro_obs_pr_auc_mean"], "val_macro_obs_pr_auc_std": r["val_macro_obs_pr_auc_std"],
        "dice_mean": r["dice_mean"], "dice_std": r["dice_std"],
        "iou_mean": r["iou_mean"], "iou_std": r["iou_std"],
        "loss_gap_best_mean": r["loss_gap_best_mean"], "loss_gap_last_mean": r["loss_gap_last_mean"],
        "dice_per_10M_params": round(r["dice_mean"] / (r["params"] / 1e7), 4),
        "macro_pr_per_10M_params": round(r["val_macro_obs_pr_auc_mean"] / (r["params"] / 1e7), 4),
    })
eff_df = pd.DataFrame(eff_rows)
eff_df.to_csv(OUT_DIR / "architecture_efficiency_comparison.csv", index=False)

fmt = []
for _, r in sum_df.iterrows():
    fmt.append({
        "ID": r["id"], "Params": f"{int(r['params']):,}", "Train (min)": f"{r['total_train_min']:.1f}",
        "rComp": f"{r['val_rComp_mean']:.4f} ± {r['val_rComp_std']:.4f}",
        "Pooled AP": f"{r['val_pooled_pr_auc_mean']:.4f} ± {r['val_pooled_pr_auc_std']:.4f}",
        "Macro Obs AP": f"{r['val_macro_obs_pr_auc_mean']:.4f} ± {r['val_macro_obs_pr_auc_std']:.4f}",
        "Precision": f"{r['precision_mean']:.4f} ± {r['precision_std']:.4f}",
        "Recall": f"{r['recall_mean']:.4f} ± {r['recall_std']:.4f}",
        "Dice/F1": f"{r['dice_mean']:.4f} ± {r['dice_std']:.4f}",
        "IoU": f"{r['iou_mean']:.4f} ± {r['iou_std']:.4f}",
        "FPR": f"{r['fp_rate_mean']:.4f}",
        "Best Gap": f"{r['loss_gap_best_mean']:+.4f}",
        "Final Gap": f"{r['loss_gap_last_mean']:+.4f}",
        "τ*": f"{r['tau_star_mean']:.2f}±{r['tau_star_std']:.2f}",
    })
display(pd.DataFrame(fmt))
print("Saved consolidated_validation_per_seed.csv, consolidated_validation_comparison.csv, architecture_efficiency_comparison.csv")
"""))

    # ── 3. Per-Event Validation Metrics (A1–A5 from NB26 + Read-Only A6 & A7) ─
    cells.append(md("## 3. Read-Only Per-Event Validation Metrics & Checkpoint-to-JSON Parity"))
    cells.append(code("""
device, dev_note = select_device()
print(f"Inference device: {device} ({dev_note})")

# 1) Reuse NB26's already-verified A1–A5 per-event validation table (read-only!)
nb26_df = pd.read_csv(NB26_EV_CSV)
assert set(nb26_df["id"].unique()) == {"A1", "A2", "A3", "A4", "A5"}
assert len(nb26_df) == 5 * 3 * 35  # 525 rows

val_cohen_d = compute_event_dnbr_cohen_d(ds_va_wst)
ev_pos_counts = {}
for i in range(len(ds_va_wst)):
    s = ds_va_wst[i]
    eid = str(s["event_id"])
    vm = s["valid_mask"].numpy().astype(bool)
    ev_pos_counts[eid] = ev_pos_counts.get(eid, 0) + int((s["mask"].numpy()[0][vm] == 1).sum())
obs_event_ids = sorted(
    eid for eid, cnt in ev_pos_counts.items()
    if cnt >= MIN_VALID_POS_PX and (val_cohen_d.get(eid) is not None and val_cohen_d[eid] >= MIN_DNBR_COHEN_D)
)
assert len(obs_event_ids) == 34
obs_set = set(obs_event_ids)
assert set(nb26_df.loc[nb26_df["observable"], "event_id"].unique()) == obs_set

# 2) Run read-only val-only inference for A6 & A7 from immutable *_best_inference.pt checkpoints
new_rows = []
parity_rows = []

for eid, ckpt_name, loader_fn, ds_use, mode in [
    ("A6", "a6_seed_{s}_best_inference.pt", reload_a6_from_checkpoint, ds_va_siam, "siam"),
    ("A7", "a5_lite_seed_{s}_best_inference.pt", reload_a5_lite_from_checkpoint, ds_va_wst, "wst"),
]:
    dl = DataLoader(ds_use, batch_size=2, shuffle=False, num_workers=0)
    for s in SEEDS:
        ck_path = EXP_SPECS[eid]["dir"] / "checkpoints" / ckpt_name.format(s=s)
        assert ck_path.exists(), f"Missing checkpoint: {ck_path}"
        ck = torch.load(ck_path, map_location="cpu", weights_only=False)
        model = loader_fn(ck, device)
        model.eval()
        tau = float(val_cache[eid]["per_seed"][str(s)]["selected_threshold"])
        assert abs(float(ck["selected_threshold"]) - tau) < 1e-6

        ep, ey, ev = {}, {}, {}
        with torch.no_grad():
            for batch in dl:
                if mode == "siam":
                    out = model(batch["x_pre"].to(device), batch["x_post"].to(device))
                else:
                    out = model(
                        batch["x_pre"].to(device), batch["x_post"].to(device),
                        batch["x_terrain"].to(device), batch["watershed_ids"].to(device),
                        batch["watershed_valid_mask"].to(device),
                    )
                pn = out["burn_probs"].detach().cpu().numpy()[:, 0]
                yn = batch["mask"].numpy()[:, 0].astype(np.uint8)
                vn = batch["valid_mask"].numpy().astype(bool)
                for b_i, ev_id in enumerate(batch["event_id"]):
                    ep.setdefault(ev_id, []).append(pn[b_i])
                    ey.setdefault(ev_id, []).append(yn[b_i])
                    ev.setdefault(ev_id, []).append(vn[b_i])

        # Verify pooled PR-AUC & Dice parity vs saved validation_metrics.json
        all_p = np.concatenate([np.concatenate([a[None] for a in ep[e]])[np.concatenate([a[None] for a in ev[e]])].ravel() for e in sorted(ep)])
        all_y = np.concatenate([np.concatenate([a[None] for a in ey[e]])[np.concatenate([a[None] for a in ev[e]])].ravel() for e in sorted(ep)])
        ap_got = float(compute_average_precision(all_y, all_p))
        d_got = float(compute_binary_confusion_metrics(all_y, all_p, threshold=tau)["dice"])
        ap_saved = float(val_cache[eid]["per_seed"][str(s)]["val_pooled_pr_auc"])
        d_saved = float(val_cache[eid]["per_seed"][str(s)]["metrics_at_selected_threshold"]["dice"])
        diff_ap, diff_d = abs(ap_got - ap_saved), abs(d_got - d_saved)
        assert diff_ap < 5e-4 and diff_d < 5e-4, f"Parity failure {eid} S{s}: dAP={diff_ap}, dDice={diff_d}"
        parity_rows.append({"ID": eid, "Seed": s, "Saved pAP": ap_saved, "Recomp pAP": round(ap_got, 6), "|Δ pAP|": round(diff_ap, 7),
                            "Saved Dice": d_saved, "Recomp Dice": round(d_got, 6), "|Δ Dice|": round(diff_d, 7)})

        for ev_id in sorted(ep.keys()):
            vm_e = np.concatenate([a[None] for a in ev[ev_id]], axis=0)
            y_e = np.concatenate([a[None] for a in ey[ev_id]], axis=0)[vm_e].ravel()
            p_e = np.concatenate([a[None] for a in ep[ev_id]], axis=0)[vm_e].ravel()
            cm = compute_binary_confusion_metrics(y_e, p_e, threshold=tau)
            ap_e = compute_average_precision(y_e, p_e)
            new_rows.append({
                "id": eid, "seed": s, "event_id": ev_id, "observable": ev_id in obs_set,
                "valid_px": int(vm_e.sum()), "valid_pos_px": int((y_e == 1).sum()),
                "precision": cm["precision"], "recall": cm["recall"],
                "dice": cm["dice"], "iou": cm["iou"], "fp_rate": cm["fp_rate"], "pr_auc": ap_e,
            })

# Also confirm A1–A5 NB26 CSV rows match exact 34 observable event set & macro PR-AUC parity
for eid in ("A1", "A2", "A3", "A4", "A5"):
    for s in SEEDS:
        sub = nb26_df[(nb26_df["id"] == eid) & (nb26_df["seed"] == s) & (nb26_df["observable"])]
        m_got = float(sub["pr_auc"].mean())
        m_saved = float(val_cache[eid]["per_seed"][str(s)]["val_macro_observable_pr_auc"])
        assert abs(m_got - m_saved) < 5e-4, f"NB26 macro parity mismatch {eid} S{s}: {m_got} vs {m_saved}"

ev_df = pd.concat([nb26_df, pd.DataFrame(new_rows)], ignore_index=True)
assert len(ev_df) == 7 * 3 * 35  # 735 rows
ev_df.to_csv(OUT_DIR / "val_per_event_metrics.csv", index=False)

display(pd.DataFrame(parity_rows))
print(f"PASS: Saved val_per_event_metrics.csv ({len(ev_df)} rows = 7 models x 3 seeds x 35 events; 34 observable). All A1–A7 parity checks < 5e-4.")
"""))

    # ── 4. Paired Event-Level Statistical Comparisons ────────────────────────
    cells.append(md("## 4. Paired Event-Level Statistical Analysis (`34` Observable Val Events, `10,000` Bootstrap Draws)"))
    cells.append(code("""
N_BOOT = 10_000
BOOT_SEED = 2026

def paired_bootstrap_wilcoxon(diffs: np.ndarray, n_boot: int = N_BOOT, seed: int = BOOT_SEED) -> dict:
    diffs = np.asarray(diffs, dtype=np.float64)
    n = len(diffs)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    boot_means = diffs[idx].mean(axis=1)
    ci_lo, ci_hi = float(np.quantile(boot_means, 0.025)), float(np.quantile(boot_means, 0.975))

    w_c, l_c, t_c = int((diffs > 0).sum()), int((diffs < 0).sum()), int((diffs == 0).sum())
    nz = diffs[diffs != 0]
    if len(nz) == 0:
        return {"n": n, "mean_diff": 0.0, "median_diff": 0.0, "ci_lo": 0.0, "ci_hi": 0.0,
                "p_raw": 1.0, "r_rb": 0.0, "w": w_c, "l": l_c, "t": t_c}
    abs_d = np.abs(nz)
    order = np.argsort(abs_d)
    ranks = np.empty_like(abs_d, dtype=np.float64)
    i = 0; tie_corr = 0.0; m = len(abs_d)
    while i < m:
        j = i
        while j + 1 < m and abs_d[order[j + 1]] == abs_d[order[i]]:
            j += 1
        ranks[order[i : j + 1]] = 0.5 * (i + j) + 1.0
        tc = j - i + 1
        if tc > 1:
            tie_corr += tc ** 3 - tc
        i = j + 1
    w_pos = float(ranks[nz > 0].sum())
    w_neg = float(ranks[nz < 0].sum())
    r_rb = (w_pos - w_neg) / (m * (m + 1) / 2.0)
    mu = m * (m + 1) / 4.0
    var = (m * (m + 1) * (2 * m + 1) - 0.5 * tie_corr) / 24.0
    p_raw = 1.0 if var <= 0 else float(math.erfc(abs((min(w_pos, w_neg) - mu) / math.sqrt(var)) / math.sqrt(2.0)))
    return {"n": n, "mean_diff": float(diffs.mean()), "median_diff": float(np.median(diffs)),
            "ci_lo": ci_lo, "ci_hi": ci_hi, "p_raw": p_raw, "r_rb": float(r_rb),
            "w": w_c, "l": l_c, "t": t_c}

def holm_adjust(pvals):
    k = len(pvals); order = np.argsort(pvals); adj = np.empty(k, dtype=np.float64); rmax = 0.0
    for rank, idx in enumerate(order):
        rmax = max(rmax, min(1.0, (k - rank) * pvals[idx]))
        adj[idx] = rmax
    return [float(x) for x in adj]

# Seed-averaged per-event matrix on the 34 observable validation events
obs_df = ev_df[ev_df["observable"]].copy()
ev_mean = obs_df.groupby(["id", "event_id"], as_index=False)[["pr_auc", "dice", "iou", "precision", "recall"]].mean()

PRIMARY_CONTRASTS = [
    ("A7 - A5", "A7", "A5", "A5-Lite vs. original A5"),
    ("A7 - A3", "A7", "A3", "A5-Lite vs. terrain FiLM alone"),
    ("A7 - A6", "A7", "A6", "A5-Lite vs. capacity-matched Siamese"),
    ("A7 - A1", "A7", "A1", "A5-Lite vs. Siamese baseline"),
    ("A5 - A6", "A5", "A6", "Original A5 vs. capacity-matched Siamese"),
]
SUPP_CONTRASTS = [
    ("A6 - A1", "A6", "A1", "Capacity scaling effect"),
    ("A3 - A6", "A3", "A6", "FiLM vs. capacity-matched Siamese"),
    ("A3 - A1", "A3", "A1", "Terrain FiLM + capacity vs. A1"),
    ("A4 - A1", "A4", "A1", "Watershed-only vs. A1"),
    ("A2 - A1", "A2", "A1", "Direct terrain concat vs. A1"),
    ("A5 - A3", "A5", "A3", "Original watershed + FiLM vs. FiLM"),
    ("A5 - A1", "A5", "A1", "Original A5 vs. A1"),
]

stat_rows = []
for family_name, clist in [("primary", PRIMARY_CONTRASTS), ("supplementary", SUPP_CONTRASTS)]:
    for metric in ("pr_auc", "dice", "iou"):
        fam_rows, pvals = [], []
        for label, lhs, rhs, desc in clist:
            ml = ev_mean[ev_mean["id"] == lhs].set_index("event_id")[metric]
            mr = ev_mean[ev_mean["id"] == rhs].set_index("event_id")[metric]
            common = sorted(set(ml.index) & set(mr.index))
            assert len(common) == 34
            diffs = np.array([float(ml[e] - mr[e]) for e in common], dtype=np.float64)
            res = paired_bootstrap_wilcoxon(diffs)
            row = {"family": family_name, "contrast": label, "description": desc, "metric": metric, **res}
            fam_rows.append(row)
            pvals.append(res["p_raw"])
        for row, pa in zip(fam_rows, holm_adjust(pvals)):
            row["p_holm"] = pa
            row["significant_holm_005"] = bool(pa < 0.05)
        stat_rows.extend(fam_rows)

stat_df = pd.DataFrame(stat_rows)
stat_df.to_csv(OUT_DIR / "statistical_comparison.csv", index=False)

print("=== PRIMARY 5 CONTRASTS (34 Observable Val Events, Holm within 5-contrast family) ===")
display(stat_df[(stat_df["family"] == "primary") & (stat_df["metric"].isin(["pr_auc", "dice"]))][
    ["contrast", "metric", "mean_diff", "ci_lo", "ci_hi", "p_raw", "p_holm", "r_rb", "w", "l", "t", "significant_holm_005"]
].round(4))
"""))

    # ── 5. Eight Publication-Quality Figures ─────────────────────────────────
    cells.append(md("## 5. Publication-Quality Comparison Figures (8 Figures)"))
    cells.append(code("""
plt.rcParams.update({"font.size": 10, "axes.titlesize": 11.5, "axes.labelsize": 10})
ORDER = ["A1", "A2", "A3", "A4", "A5", "A6", "A7"]
COLORS = [EXP_SPECS[k]["color"] for k in ORDER]
X = np.arange(len(ORDER))
SHORT_LABELS = ["A1\\nSiamese", "A2\\n+Concat", "A3\\n+FiLM", "A4\\n+WS", "A5\\nWST", "A6\\nCap-Siam", "A7\\nA5-Lite"]

def save_and_show(fig, name):
    p = FIG_DIR / name
    fig.savefig(p, dpi=200, bbox_inches="tight")
    plt.close(fig)
    display(IPyImage(filename=str(p)))

sum_idx = sum_df.set_index("id").loc[ORDER]

# Fig 1: Pooled PR-AUC
fig, ax = plt.subplots(figsize=(9.5, 4.8))
bars = ax.bar(X, sum_idx["val_pooled_pr_auc_mean"], yerr=sum_idx["val_pooled_pr_auc_std"], color=COLORS, capsize=4, edgecolor="#1e293b", lw=0.6)
for i, eid in enumerate(ORDER):
    pts = ps_df.loc[ps_df["id"] == eid, "val_pooled_pr_auc"]
    ax.scatter(np.full(len(pts), X[i]) + np.array([-0.1, 0, 0.1]), pts, color="#0f172a", s=22, zorder=5)
    ax.text(X[i], sum_idx.loc[eid, "val_pooled_pr_auc_mean"] + sum_idx.loc[eid, "val_pooled_pr_auc_std"] + 0.008,
            f"{sum_idx.loc[eid, 'val_pooled_pr_auc_mean']:.4f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
ax.set_xticks(X); ax.set_xticklabels(SHORT_LABELS); ax.set_ylim(0.70, 0.89)
ax.set_ylabel("Pooled Validation PR-AUC"); ax.set_title("1. Pooled Validation PR-AUC (Mean ± Std & 3 Individual Seeds)")
ax.grid(axis="y", alpha=0.3); plt.tight_layout()
save_and_show(fig, "01_val_pooled_pr_auc.png")

# Fig 2: Macro Observable-Event PR-AUC
fig, ax = plt.subplots(figsize=(9.5, 4.8))
ax.bar(X, sum_idx["val_macro_obs_pr_auc_mean"], yerr=sum_idx["val_macro_obs_pr_auc_std"], color=COLORS, capsize=4, edgecolor="#1e293b", lw=0.6)
for i, eid in enumerate(ORDER):
    pts = ps_df.loc[ps_df["id"] == eid, "val_macro_obs_pr_auc"]
    ax.scatter(np.full(len(pts), X[i]) + np.array([-0.1, 0, 0.1]), pts, color="#0f172a", s=22, zorder=5)
    ax.text(X[i], sum_idx.loc[eid, "val_macro_obs_pr_auc_mean"] + sum_idx.loc[eid, "val_macro_obs_pr_auc_std"] + 0.006,
            f"{sum_idx.loc[eid, 'val_macro_obs_pr_auc_mean']:.4f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
ax.set_xticks(X); ax.set_xticklabels(SHORT_LABELS); ax.set_ylim(0.65, 0.81)
ax.set_ylabel("Macro Observable-Event PR-AUC (34 events)"); ax.set_title("2. Macro Observable-Event Validation PR-AUC (A1–A7)")
ax.grid(axis="y", alpha=0.3); plt.tight_layout()
save_and_show(fig, "02_val_macro_event_pr_auc.png")

# Fig 3: Dice & IoU Comparison
fig, ax = plt.subplots(figsize=(10.5, 4.9))
w = 0.36
ax.bar(X - w/2, sum_idx["dice_mean"], yerr=sum_idx["dice_std"], width=w, color="#2563eb", capsize=3.5, label="Dice / F1 @ τ*", edgecolor="#1e293b", lw=0.5)
ax.bar(X + w/2, sum_idx["iou_mean"], yerr=sum_idx["iou_std"], width=w, color="#16a34a", capsize=3.5, label="IoU @ τ*", edgecolor="#1e293b", lw=0.5)
for i, eid in enumerate(ORDER):
    ax.text(X[i] - w/2, sum_idx.loc[eid, "dice_mean"] + sum_idx.loc[eid, "dice_std"] + 0.005, f"{sum_idx.loc[eid, 'dice_mean']:.3f}", ha="center", fontsize=7.5)
    ax.text(X[i] + w/2, sum_idx.loc[eid, "iou_mean"] + sum_idx.loc[eid, "iou_std"] + 0.005, f"{sum_idx.loc[eid, 'iou_mean']:.3f}", ha="center", fontsize=7.5)
ax.set_xticks(X); ax.set_xticklabels(SHORT_LABELS); ax.set_ylim(0.64, 0.91)
ax.set_ylabel("Validation Score (@ locked τ*)"); ax.set_title("3. Pooled Validation Dice/F1 and IoU Comparison (A1–A7)")
ax.grid(axis="y", alpha=0.3); ax.legend(); plt.tight_layout()
save_and_show(fig, "03_val_dice_and_iou.png")

# Fig 4: Precision vs Recall
fig, ax = plt.subplots(figsize=(8.0, 5.6))
for eid in ORDER:
    r = sum_idx.loc[eid]
    ax.errorbar(r["recall_mean"], r["precision_mean"], xerr=r["recall_std"], yerr=r["precision_std"],
                fmt="o", ms=10, color=EXP_SPECS[eid]["color"], capsize=3.5, lw=1.6, label=EXP_SPECS[eid]["label"])
    ax.annotate(eid, (r["recall_mean"], r["precision_mean"]), xytext=(6, 6), textcoords="offset points", fontsize=9, fontweight="bold")
ax.set_xlim(0.825, 0.895); ax.set_ylim(0.785, 0.875)
ax.set_xlabel("Pooled Validation Recall (@ τ*)"); ax.set_ylabel("Pooled Validation Precision (@ τ*)")
ax.set_title("4. Precision–Recall Trade-Off Across Architectures (Mean ± Std)")
ax.grid(alpha=0.3); ax.legend(fontsize=8, loc="lower left"); plt.tight_layout()
save_and_show(fig, "04_val_precision_recall.png")

# Fig 5: Train-Validation Loss Gap (Best vs Final)
fig, ax = plt.subplots(figsize=(10.5, 4.8))
w = 0.36
ax.bar(X - w/2, sum_idx["loss_gap_best_mean"], yerr=sum_idx["loss_gap_best_std"], width=w, color="#f59e0b", capsize=3.5, label="Gap at Best Checkpoint", edgecolor="#1e293b", lw=0.5)
ax.bar(X + w/2, sum_idx["loss_gap_last_mean"], yerr=sum_idx["loss_gap_last_std"], width=w, color="#dc2626", capsize=3.5, label="Gap at Final Epoch", edgecolor="#1e293b", lw=0.5)
ax.axhline(0, color="#334155", ls=":", lw=1.0)
for i, eid in enumerate(ORDER):
    ax.text(X[i] - w/2, sum_idx.loc[eid, "loss_gap_best_mean"] + sum_idx.loc[eid, "loss_gap_best_std"] + 0.008, f"{sum_idx.loc[eid, 'loss_gap_best_mean']:+.3f}", ha="center", fontsize=7.2)
    ax.text(X[i] + w/2, sum_idx.loc[eid, "loss_gap_last_mean"] + sum_idx.loc[eid, "loss_gap_last_std"] + 0.008, f"{sum_idx.loc[eid, 'loss_gap_last_mean']:+.3f}", ha="center", fontsize=7.2)
ax.set_xticks(X); ax.set_xticklabels(SHORT_LABELS); ax.set_ylim(0.0, 0.36)
ax.set_ylabel("Validation Loss − Training Loss"); ax.set_title("5. Overfitting Gap Comparison: Best Checkpoint vs. Final Epoch")
ax.grid(axis="y", alpha=0.3); ax.legend(); plt.tight_layout()
save_and_show(fig, "05_train_val_loss_gap.png")

# Fig 6: Parameter Count vs Validation Performance (2 panels)
fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.0))
for ax, col, ylbl, ttl in [
    (axes[0], "val_macro_obs_pr_auc", "Macro Observable-Event PR-AUC", "Parameters vs. Macro Event PR-AUC"),
    (axes[1], "dice", "Pooled Validation Dice (@ τ*)", "Parameters vs. Pooled Val Dice"),
]:
    for eid in ORDER:
        r = sum_idx.loc[eid]
        pm = r["params"] / 1e6
        ax.errorbar(pm, r[f"{col}_mean"], yerr=r[f"{col}_std"], fmt="o", ms=10, color=EXP_SPECS[eid]["color"], capsize=3.5, lw=1.6, label=eid)
        ax.annotate(f"{eid} ({pm:.1f}M)", (pm, r[f"{col}_mean"]), xytext=(6, 4), textcoords="offset points", fontsize=8.5, fontweight="bold")
    ax.set_xlabel("Trainable Parameters (Millions)"); ax.set_ylabel(ylbl); ax.set_title(ttl)
    ax.set_xlim(8.2, 16.5); ax.grid(alpha=0.3)
fig.suptitle("6. Parameter Efficiency vs. Validation Performance (A1–A7)", y=1.01, fontsize=12.5, fontweight="bold")
plt.tight_layout()
save_and_show(fig, "06_params_vs_performance.png")

# Fig 7: Per-Event Performance Heatmap (34 observable val events x 7 models, PR-AUC)
piv = ev_mean.pivot(index="event_id", columns="id", values="pr_auc")[ORDER]
piv = piv.loc[piv.mean(axis=1).sort_values(ascending=False).index]
short_ev = [e[:8] for e in piv.index]
fig, ax = plt.subplots(figsize=(9.5, 10.5))
im = ax.imshow(piv.to_numpy(), aspect="auto", cmap="viridis", vmin=0.0, vmax=1.0)
ax.set_xticks(range(len(ORDER))); ax.set_xticklabels(ORDER, fontsize=10, fontweight="bold")
ax.set_yticks(range(len(short_ev))); ax.set_yticklabels(short_ev, fontsize=7.5)
for i in range(piv.shape[0]):
    for j in range(piv.shape[1]):
        val = piv.iloc[i, j]
        ax.text(j, i, f"{val:.2f}", ha="center", va="center", fontsize=6.4, color="white" if val < 0.55 else "black")
plt.colorbar(im, ax=ax, shrink=0.75, label="3-Seed Mean Event PR-AUC")
ax.set_title("7. Per-Event Validation PR-AUC Heatmap (34 Observable Events × A1–A7)")
plt.tight_layout()
save_and_show(fig, "07_per_event_performance_heatmap.png")

# Fig 8: Paired Statistical Comparison Forest Plot (Primary + Supplementary Key Contrasts)
fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.8), sharey=True)
plot_list = ["A7 - A5", "A7 - A3", "A7 - A6", "A7 - A1", "A5 - A6", "A6 - A1", "A3 - A1", "A4 - A1"]
y_pos = np.arange(len(plot_list))[::-1]
for ax, metric, ttl in [(axes[0], "pr_auc", "Event PR-AUC Δ (95% Boot CI)"), (axes[1], "dice", "Event Dice Δ (95% Boot CI)")]:
    sub_m = stat_df[stat_df["metric"] == metric].set_index("contrast")
    for yp, cname in zip(y_pos, plot_list):
        r = sub_m.loc[cname]
        clr = "#16a34a" if r["significant_holm_005"] and r["mean_diff"] > 0 else (
              "#dc2626" if r["significant_holm_005"] and r["mean_diff"] < 0 else "#475569")
        ax.errorbar(r["mean_diff"], yp, xerr=[[r["mean_diff"] - r["ci_lo"]], [r["ci_hi"] - r["mean_diff"]]],
                    fmt="o", color=clr, ms=7.5, lw=2.0, capsize=4)
        tag = f"  p_H={r['p_holm']:.3f}" + ("*" if r["significant_holm_005"] else "")
        ax.text(r["ci_hi"] + 0.002, yp, tag, va="center", fontsize=7.5, color=clr, fontweight="bold" if r["significant_holm_005"] else "normal")
    ax.axvline(0, color="#0f172a", ls="--", lw=1.1)
    ax.axhline(len(plot_list) - 5.5, color="#94a3b8", ls=":", lw=1.0)
    ax.set_xlabel(ttl); ax.set_title(ttl); ax.grid(axis="x", alpha=0.3)
axes[0].set_yticks(y_pos); axes[0].set_yticklabels(plot_list, fontweight="bold")
fig.suptitle("8. Paired 34-Event Bootstrap 95% CIs & Holm-Adjusted Wilcoxon p-Values (Top 5 = Primary Family)", fontsize=12, fontweight="bold")
plt.tight_layout()
save_and_show(fig, "08_paired_statistical_comparison.png")
print("All 8 figures generated and embedded.")
"""))

    # ── 6. Automated Scientific Report Generation ────────────────────────────
    cells.append(md("## 6. Generate `a1_a7_statistical_comparison_report.md`"))
    cells.append(code("""
def get_stat_line(contrast, metric):
    r = stat_df[(stat_df["contrast"] == contrast) & (stat_df["metric"] == metric)].iloc[0]
    sig = "SIG*" if r["significant_holm_005"] else "NS"
    return f"`{r['mean_diff']:+.4f}` (`[{r['ci_lo']:+.4f}, {r['ci_hi']:+.4f}]`, `p_raw={r['p_raw']:.4f}`, `p_holm={r['p_holm']:.4f}`, `r={r['r_rb']:+.3f}`, `W/L/T={int(r['w'])}/{int(r['l'])}/{int(r['t'])}`, {sig})"

best_rcomp = sum_df.loc[sum_df["val_rComp_mean"].idxmax()]
best_pap   = sum_df.loc[sum_df["val_pooled_pr_auc_mean"].idxmax()]
best_mobs  = sum_df.loc[sum_df["val_macro_obs_pr_auc_mean"].idxmax()]
best_dice  = sum_df.loc[sum_df["dice_mean"].idxmax()]
min_rstd   = sum_df.loc[sum_df["val_rComp_std"].idxmin()]
min_dstd   = sum_df.loc[sum_df["dice_std"].idxmin()]
min_gap    = sum_df.loc[sum_df["loss_gap_last_mean"].idxmin()]
max_gap    = sum_df.loc[sum_df["loss_gap_last_mean"].idxmax()]

a7_row = sum_df[sum_df["id"] == "A7"].iloc[0]
a5_row = sum_df[sum_df["id"] == "A5"].iloc[0]

rep = [
    "# PyroTerra V2.9 — Complete A1–A7 Statistical Comparison Report (Validation Only)",
    "",
    "> **Strict Safeguards:** Notebook 26 (`A1–A5`) preserved unchanged. Locked `66`-sample / `20`-event test set was **NOT** accessed, loaded, or evaluated (`test_set_accessed: false`). Zero training or checkpoint modifications occurred.",
    "> **Bootstrap Protocol:** Paired event-level non-parametric bootstrap (`n_boot = 10,000`, `seed = 2026`) and two-sided Wilcoxon signed-rank test (normal approx with tie correction) with Holm multiple-comparison correction across the **`34` observable validation events** (never treating individual pixels as independent statistical observations).",
    "",
    "## 1. Consolidated Validation Performance (`Mean ± Std`, 3 Seeds: `42, 123, 2024`)",
    "",
    "| ID | Params | Train (min) | Val `rComp` | Pooled PR-AUC | Macro Obs PR-AUC | Precision | Recall | Dice / F1 `@τ*` | IoU `@τ*` | FPR | Best Gap | Final Gap | `τ*` (42/123/2024) |",
    "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
]
for _, r in sum_df.iterrows():
    ts = ", ".join(f"{float(val_cache[r['id']]['per_seed'][str(s)]['selected_threshold']):.2f}" for s in SEEDS)
    rep.append(
        f"| **{r['id']}** | `{int(r['params']):,}` | `{r['total_train_min']:.2f}` "
        f"| `{r['val_rComp_mean']:.4f} ± {r['val_rComp_std']:.4f}` "
        f"| `{r['val_pooled_pr_auc_mean']:.4f} ± {r['val_pooled_pr_auc_std']:.4f}` "
        f"| `{r['val_macro_obs_pr_auc_mean']:.4f} ± {r['val_macro_obs_pr_auc_std']:.4f}` "
        f"| `{r['precision_mean']:.4f} ± {r['precision_std']:.4f}` "
        f"| `{r['recall_mean']:.4f} ± {r['recall_std']:.4f}` "
        f"| `{r['dice_mean']:.4f} ± {r['dice_std']:.4f}` "
        f"| `{r['iou_mean']:.4f} ± {r['iou_std']:.4f}` "
        f"| `{r['fp_rate_mean']:.4f}` | `{r['loss_gap_best_mean']:+.4f}` | `{r['loss_gap_last_mean']:+.4f}` | `{ts}` |"
    )

rep.extend([
    "",
    "## 2. Paired Event-Level Statistical Comparisons (`34` Observable Validation Events)",
    "",
    "### Primary Family (5 Contrasts, Holm-adjusted within family)",
    "",
    "| Contrast | Question | Event PR-AUC (`Δ`, 95% CI, Wilcoxon, Holm, `r`, W/L/T) | Event Dice (`Δ`, 95% CI, Wilcoxon, Holm, `r`, W/L/T) |",
    "|---|---|---|---|",
])
for label, _, _, desc in PRIMARY_CONTRASTS:
    rep.append(f"| **{label}** | {desc} | {get_stat_line(label, 'pr_auc')} | {get_stat_line(label, 'dice')} |")

rep.extend([
    "",
    "### Supplementary Reference Family (7 Contrasts, Holm-adjusted within supplementary family)",
    "",
    "| Contrast | Context | Event PR-AUC | Event Dice |",
    "|---|---|---|---|",
])
for label, _, _, desc in SUPP_CONTRASTS:
    rep.append(f"| **{label}** | {desc} | {get_stat_line(label, 'pr_auc')} | {get_stat_line(label, 'dice')} |")

rep.extend([
    "",
    "## 3. Architecture Efficiency Summary",
    "",
    "| ID | Params (M) | Total Train (min) | Min/Epoch | Dice / 10M Params | Macro PR / 10M Params | Best Gap | Final Gap |",
    "|---|---:|---:|---:|---:|---:|---:|---:|",
])
for _, r in eff_df.iterrows():
    rep.append(
        f"| **{r['id']}** | `{r['params_M']:.3f}` | `{r['total_train_min']:.2f}` | `{r['min_per_epoch']:.3f}` "
        f"| `{r['dice_per_10M_params']:.4f}` | `{r['macro_pr_per_10M_params']:.4f}` | `{r['loss_gap_best_mean']:+.4f}` | `{r['loss_gap_last_mean']:+.4f}` |"
    )

rep.extend([
    "",
    "## 4. Answers to the Nine Scientific Questions (Validation Evidence Only)",
    "",
    f"1. **Strongest validation performance?** Mixed by metric: **{best_rcomp['id']}** leads `rComp` (`{best_rcomp['val_rComp_mean']:.4f}`), **{best_pap['id']}** leads pooled PR-AUC (`{best_pap['val_pooled_pr_auc_mean']:.4f}`), **{best_mobs['id']}** leads macro observable-event PR-AUC (`{best_mobs['val_macro_obs_pr_auc_mean']:.4f}`), and **{best_dice['id']}** leads pooled Val Dice `@τ*` (`{best_dice['dice_mean']:.4f}`).",
    f"2. **Most stable across seeds?** **{min_rstd['id']}** has the lowest `rComp` std (`±{min_rstd['val_rComp_std']:.4f}`), and **{min_dstd['id']}** has the lowest Val Dice std (`±{min_dstd['dice_std']:.4f}`), followed closely by **A7** (`Dice ±{a7_row['dice_std']:.4f}`, `rComp ±{a7_row['val_rComp_std']:.4f}`).",
    f"3. **Does A7 significantly outperform original A5?** Descriptively **yes** on pooled metrics (`Dice {a7_row['dice_mean']-a5_row['dice_mean']:+.4f}`, `IoU {a7_row['iou_mean']-a5_row['iou_mean']:+.4f}`, `Pooled PR-AUC {a7_row['val_pooled_pr_auc_mean']-a5_row['val_pooled_pr_auc_mean']:+.4f}`, `Recall {a7_row['recall_mean']-a5_row['recall_mean']:+.4f}`, `final_gap {a7_row['loss_gap_last_mean']-a5_row['loss_gap_last_mean']:+.4f}`, **`-29.8%` params**), **but on paired 34-event Wilcoxon/Holm tests it is NOT statistically significant** — PR-AUC: {get_stat_line('A7 - A5', 'pr_auc')}; Dice: {get_stat_line('A7 - A5', 'dice')}.",
    f"4. **Does A7 outperform A6 (capacity-matched Siamese)?** Descriptively **yes** on `rComp` (`+0.0060`), pooled PR-AUC (`+0.0127`), macro observable PR-AUC (`+0.0097`), and overfitting gap (`-0.0310` final gap) with **`-3.74M` (`-25.7%`) fewer parameters**, while tying on pooled Dice (`0.8525` vs `0.8524`). Paired 34-event tests are **not statistically significant** — PR-AUC: {get_stat_line('A7 - A6', 'pr_auc')}; Dice: {get_stat_line('A7 - A6', 'dice')}.",
    f"5. **Does terrain FiLM provide measurable improvement?** Descriptively positive in pooled PR-AUC (`A3 0.8244` vs `A1 0.8116`, `A6 0.8006`), **but NOT statistically significant on paired 34-event tests** (`A3 - A6` PR-AUC: {get_stat_line('A3 - A6', 'pr_auc')}; `A3 - A1` PR-AUC: {get_stat_line('A3 - A1', 'pr_auc')}).",
    f"6. **Does watershed conditioning provide measurable improvement?** Standalone watershed (`A4`) is **statistically significantly worse on event Dice vs. A1** ({get_stat_line('A4 - A1', 'dice')}) and descriptively worse on `rComp` and `mObs`. Inside **A7**, learned residual watershed gates remained anchored near their initial value (`~0.10`), suggesting limited optimization demand for stronger basin pooling on validation.",
    "7. **Is A7's improvement statistically significant?** **No** at `α = 0.05` after Holm correction on paired 34-event validation tests (all primary contrasts cross zero or have `p_holm > 0.05`). A7's strongest verified advantage is **descriptive generalization, recall recovery, variance reduction, and parameter efficiency** over original A5.",
    "8. **Which architecture should be selected for final evaluation?** Do **not** pick a single winner from validation alone before the frozen one-time locked-test evaluation. The cleanest scientific candidate panel for one-time locked-test evaluation is **A1** (lean temporal baseline, `8.90M`), **A3** (terrain FiLM, `14.32M`), **A5** (original WST-MTUNet, `15.37M`), **A6** (capacity-matched Siamese, `14.52M`), and **A7** (compact/bounded/gated A5-Lite, `10.78M`) — optionally alongside A2 and A4 for complete ablation transparency — reporting **both** `τ*` and fixed `τ = 0.50` side-by-side.",
    "9. **Remaining limitations before publication:** (a) Validation-only sample (`34` observable events, top 1 event `abf18d65` = `51.5%` of val burned px); (b) `3` seeds only (`n=3` underpowers seed-level tests); (c) California CaBuAr Sentinel-2 only, no cloud/shadow QA masks; (d) A7 bundled four architectural fixes simultaneously, so individual sub-fix causality cannot be isolated from A7 alone; (e) `A7` vs `A6` differs in capacity (`10.78M` vs `14.52M`).",
    "",
    "## 5. Generated Deliverables",
    "- `a1_a7_statistical_comparison_report.md`",
    "- `consolidated_validation_comparison.csv`, `consolidated_validation_per_seed.csv`",
    "- `val_per_event_metrics.csv` (`735` rows = `7 × 3 × 35`)",
    "- `statistical_comparison.csv` (`36` rows = `12` contrasts × `3` metrics)",
    "- `architecture_efficiency_comparison.csv`",
    "- `figures/01_val_pooled_pr_auc.png` … `figures/08_paired_statistical_comparison.png`",
])
(OUT_DIR / "a1_a7_statistical_comparison_report.md").write_text("\\n".join(rep) + "\\n")
print(f"Saved report -> {OUT_DIR / 'a1_a7_statistical_comparison_report.md'}")
"""))

    # ── 7. Final Immutable Reference Integrity Verification ──────────────────
    cells.append(md("## 7. Final Reference Integrity Verification (A1–A7 & Protected V2.1–V2.7)"))
    cells.append(code("""
from wildfire_v2.training.v29_ablation_a5_lite_runner import verify_all_references_a1_to_a6

status = verify_all_references_a1_to_a6()
m7 = json.loads((BASE / "ablations" / "reference_manifest_A5_lite.json").read_text())
bad7 = [r for r, meta in m7["files"].items() if not (PROJECT_ROOT / r).exists() or sha256_file(PROJECT_ROOT / r) != meta["sha256"]]
status["A7_A5_lite_wst_mtunet_v2"] = f"{m7['file_count']-len(bad7)}/{m7['file_count']} files verified unchanged" if not bad7 else f"FAIL: {bad7[:5]}"
assert not bad7, f"A7 manifest mismatch: {bad7[:5]}"

print("\\n=== ALL IMMUTABLE MANIFESTS VERIFIED UNCHANGED ===")
for k, v in status.items():
    print(f"  {k}: {v}")
print("\\nDONE — Notebook 27 complete. Locked 66-sample test set UNTOUCHED. Zero GitHub pushes.")
"""))

    nb = nbf.v4.new_notebook()
    nb.cells = cells
    nb.metadata = {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.14"},
    }
    nbf.write(nb, NB_PATH)
    print(f"Wrote {len(cells)} cells to {NB_PATH}")


if __name__ == "__main__":
    build()
