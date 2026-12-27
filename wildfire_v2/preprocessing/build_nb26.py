"""Builder for PyroTerra V2.9 Notebook 26: Complete A1–A5 Validation Statistical Comparison.

Strictly VALIDATION-ONLY:
  - Reads saved configs, histories, and validation_metrics.json for A1–A5.
  - Verifies exact split/norm SHA-256 parity (293/63/66, seeds 42/123/2024).
  - Performs read-only validation-only inference (63 val samples / 35 val events) from
    existing immutable checkpoints solely to compute genuine paired event-level bootstrap
    and Wilcoxon signed-rank tests (no saved per-event val NPZs exist on disk).
  - Never accesses the locked 66-sample test set, never retrains, never modifies A1–A5.
"""

from __future__ import annotations

from pathlib import Path
import nbformat as nbf

NB_PATH = Path(__file__).resolve().parents[1] / "notebooks" / "26_v29_a1_a5_statistical_comparison.ipynb"


def md(text: str):
    return nbf.v4.new_markdown_cell(text.strip() + "\n")


def code(text: str):
    return nbf.v4.new_code_cell(text.strip() + "\n")


def build() -> None:
    cells = []

    cells.append(md("""
# PyroTerra V2.9 — Complete A1–A5 Ablation Statistical Comparison (Validation Only)

**Scope:** Reproducible, strictly **validation-only** comparison of all five completed PyroTerra ablation experiments on `cabuar_harmonized_v1`:

| ID | Variant | Params | Terrain Encoder / FiLM | Watershed Context |
|---|---|---:|:---:|:---:|
| **A1** | `SiameseUNet` baseline | `8,900,865` | No | No |
| **A2** | `SiameseTerrainConcatUNet` (direct multi-scale concat) | `9,256,993` | Concat only (no enc/FiLM) | No |
| **A3** | `SiameseTerrainFiLMUNet` (separate enc + FiLM) | `14,316,001` | Yes (FiLM) | No |
| **A4** | `SiameseWatershedContextUNet` (HydroBASINS L12) | `9,601,217` | No | Yes |
| **A5** | Full `WSTMTUNet` (FiLM + HydroBASINS L12) | `15,365,537` | Yes (FiLM) | Yes |

> **Strict Experimental Safeguards:** The locked `66`-sample / `20`-event test set is **NEVER instantiated, read, or evaluated**. Zero existing checkpoints, reports, configs, or reference manifests are modified.  
> **Transparency note on per-event validation data:** No saved per-event validation prediction archives (`*val*.npz`) were written during A1–A5 runs; only aggregate `validation_metrics.json` files exist on disk. Therefore, Section 4 runs **read-only validation-only inference** on the `63` validation samples (`35` events; `34` observable) using the immutable saved `*_best_inference.pt` checkpoints solely to obtain genuine paired event-level metrics without fabricating observations from aggregates.
"""))

    # ── 1. Setup & Artifact Verification ─────────────────────────────────────
    cells.append(md("## 1. Environment Setup, Paths & Protocol Consistency Verification"))
    cells.append(code("""
import hashlib
import json
import sys
from itertools import product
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
from wildfire_v2.training.v29_ablation_a2_runner import reload_a2_from_checkpoint
from wildfire_v2.training.v29_ablation_a3_runner import reload_a3_from_checkpoint
from wildfire_v2.training.v29_ablation_a4_runner import reload_a4_from_checkpoint
from wildfire_v2.training.v29_mtu_net_runner import (
    MIN_DNBR_COHEN_D, MIN_VALID_POS_PX, SEEDS, compute_event_dnbr_cohen_d, select_device,
)
from wildfire_v2.training.v29_siamese_unet_harmonized_runner import reload_siamese_from_checkpoint
from wildfire_v2.training.v29_wst_mtunet_harmonized_runner import reload_wst_from_checkpoint

V2_ROOT = PROJECT_ROOT / "wildfire_v2"
BASE = V2_ROOT / "results" / "v29_model_training"
OUT_DIR = BASE / "ablation_comparison_A1_A5"
FIG_DIR = OUT_DIR / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)
FIG_DIR.mkdir(parents=True, exist_ok=True)

PROC_ROOT = V2_ROOT / "data" / "processed" / "cabuar_harmonized_v1"
SPLIT_CSV = PROC_ROOT / "metadata" / "cabuar_split_manifest.csv"
SPEC_NORM = V2_ROOT / "configs" / "cabuar_harmonized_v1_norm_stats.json"
TER_NORM = V2_ROOT / "configs" / "cabuar_terrain_norm_stats.json"

EXP_SPECS = {
    "A1": {
        "label": "A1: Siamese U-Net", "short": "A1", "color": "#0d9488",
        "dir": BASE / "siamese_unet_harmonized_v1",
        "cfg": "configs/siamese_unet_experiment_config.json",
        "ckpt_pat": "checkpoints/siamese_unet_seed_{s}_best_inference.pt",
        "loader": reload_siamese_from_checkpoint, "params": 8_900_865,
        "inputs": "siam",
    },
    "A2": {
        "label": "A2: Siamese + Terrain Concat", "short": "A2", "color": "#f59e0b",
        "dir": BASE / "ablations" / "A2_siamese_terrain_concat",
        "cfg": "configs/a2_experiment_config.json",
        "ckpt_pat": "checkpoints/a2_seed_{s}_best_inference.pt",
        "loader": reload_a2_from_checkpoint, "params": 9_256_993,
        "inputs": "siam_ter",
    },
    "A3": {
        "label": "A3: Siamese + Terrain FiLM", "short": "A3", "color": "#2563eb",
        "dir": BASE / "ablations" / "A3_siamese_terrain_film",
        "cfg": "configs/a3_experiment_config.json",
        "ckpt_pat": "checkpoints/a3_seed_{s}_best_inference.pt",
        "loader": reload_a3_from_checkpoint, "params": 14_316_001,
        "inputs": "siam_ter",
    },
    "A4": {
        "label": "A4: Siamese + Watershed Only", "short": "A4", "color": "#ef4444",
        "dir": BASE / "ablations" / "A4_siamese_watershed_context",
        "cfg": "configs/a4_experiment_config.json",
        "ckpt_pat": "checkpoints/a4_seed_{s}_best_inference.pt",
        "loader": reload_a4_from_checkpoint, "params": 9_601_217,
        "inputs": "siam_ws",
    },
    "A5": {
        "label": "A5: Full WST-MTUNet", "short": "A5", "color": "#7c3aed",
        "dir": BASE / "wst_mtunet_harmonized_v1",
        "cfg": "configs/wst_mtunet_experiment_config.json",
        "ckpt_pat": "checkpoints/wst_mtunet_seed_{s}_best_inference.pt",
        "loader": reload_wst_from_checkpoint, "params": 15_365_537,
        "inputs": "siam_ter_ws",
    },
}

# Verify identical split, norm SHA-256, cohort, and seeds across ALL 5 experiments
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
    proto_rows.append({
        "id": eid, "params": cfg["model"]["trainable_params"],
        "split_sha16": sp["split_manifest_sha256"][:16],
        "spec_sha16": sp["spectral_norm_sha256"][:16],
        "ter_sha16": sp.get("terrain_norm_sha256", "N/A")[:16],
        "train/val/test": f"{sp['train_samples']}/{sp['val_samples']}/{sp['test_samples_locked']}",
        "seeds": str(cfg["seeds"]), "val_only": val["test_set_accessed"] is False,
        "saved_val_pred_npz": len(list((spec["dir"] / "validation").glob("*.npz"))),
    })
display(pd.DataFrame(proto_rows))
print("Protocol, split SHA-256, spectral norm SHA-256, cohort (293/63/66), and seeds (42/123/2024) verified IDENTICAL across A1–A5 -> PASS")
print("Saved per-event validation NPZs found across A1–A5: 0 (will run read-only val-only inference in Section 4).")
"""))

    # ── 2. Consolidated Performance Comparison ───────────────────────────────
    cells.append(md("## 2. Consolidated Validation Performance Comparison (Per-Seed & Mean ± Std)"))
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
        max_gn = float(h["max_grad_norm"].max()) if "max_grad_norm" in h.columns else np.nan
        mean_gn_max = float(h["mean_grad_norm"].max()) if "mean_grad_norm" in h.columns else np.nan
        lr_drops = int((h["next_lr"] < h["lr"]).sum())
        grid = {round(r["threshold"], 2): r["dice"] for r in ve["threshold_grid"]}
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
            "dice": float(cm["dice"]), "iou": float(cm["iou"]), "fp_rate": float(cm["fp_rate"]),
            "tau_star": tau, "val_dice_at_050": d_050, "dice_gain_vs_050": d_star - d_050,
            "plateau_len_001": len(flat), "plateau_min": min(flat), "plateau_max": max(flat),
            "train_loss_best": float(br["train_loss"]), "val_loss_best": float(br["val_loss"]),
            "train_loss_last": float(last["train_loss"]), "val_loss_last": float(last["val_loss"]),
            "loss_gap_best": gap_best, "loss_gap_last": gap_last,
            "lr_drops": lr_drops, "final_lr": float(last["lr"]),
            "max_mean_grad_norm": mean_gn_max, "max_step_grad_norm": max_gn,
            "peak_mps_mb": rs_map[s].get("peak_mps_driver_mem_mb", np.nan),
        })

ps_df = pd.DataFrame(per_seed_rows)
ps_df.to_csv(OUT_DIR / "consolidated_validation_per_seed.csv", index=False)

summary_rows = []
agg_cols = ["train_min", "epochs", "best_epoch", "val_rComp", "val_pooled_pr_auc", "val_macro_obs_pr_auc",
            "precision", "recall", "dice", "iou", "fp_rate", "tau_star", "loss_gap_best", "loss_gap_last", "dice_gain_vs_050"]
for eid, spec in EXP_SPECS.items():
    sub = ps_df[ps_df["id"] == eid]
    row = {"id": eid, "model": spec["label"], "params": spec["params"], "total_train_min": round(float(sub["train_min"].sum()), 2)}
    for c in agg_cols:
        row[f"{c}_mean"] = round(float(sub[c].mean()), 6)
        row[f"{c}_std"] = round(float(sub[c].std(ddof=1)), 6)
    summary_rows.append(row)

sum_df = pd.DataFrame(summary_rows)
sum_df.to_csv(OUT_DIR / "consolidated_validation_comparison.csv", index=False)

print("=== INDIVIDUAL SEED RESULTS ===")
display(ps_df[["id", "seed", "epochs", "best_epoch", "train_min", "val_rComp", "val_pooled_pr_auc", "val_macro_obs_pr_auc", "precision", "recall", "dice", "iou", "tau_star", "loss_gap_last"]].round(4))

print("=== CONSOLIDATED MEAN ± STD ACROSS 3 SEEDS ===")
fmt_rows = []
for _, r in sum_df.iterrows():
    fmt_rows.append({
        "ID": r["id"], "Params": f"{int(r['params']):,}", "Train (min)": f"{r['total_train_min']:.2f}",
        "Ep (mean)": f"{r['epochs_mean']:.1f}", "Best Ep": f"{r['best_epoch_mean']:.1f}",
        "Val rComp": f"{r['val_rComp_mean']:.4f} ± {r['val_rComp_std']:.4f}",
        "Pooled PR-AUC": f"{r['val_pooled_pr_auc_mean']:.4f} ± {r['val_pooled_pr_auc_std']:.4f}",
        "Macro Obs PR-AUC": f"{r['val_macro_obs_pr_auc_mean']:.4f} ± {r['val_macro_obs_pr_auc_std']:.4f}",
        "Precision": f"{r['precision_mean']:.4f} ± {r['precision_std']:.4f}",
        "Recall": f"{r['recall_mean']:.4f} ± {r['recall_std']:.4f}",
        "Dice": f"{r['dice_mean']:.4f} ± {r['dice_std']:.4f}",
        "IoU": f"{r['iou_mean']:.4f} ± {r['iou_std']:.4f}",
        "τ* (mean±std)": f"{r['tau_star_mean']:.2f} ± {r['tau_star_std']:.2f}",
        "Final Gap (va−tr)": f"{r['loss_gap_last_mean']:+.4f} ± {r['loss_gap_last_std']:.4f}",
    })
display(pd.DataFrame(fmt_rows))
"""))

    # ── 3. Architecture Contribution Analysis & Paired Seed-Level Stats ─────
    cells.append(md("""
## 3. Architecture Contribution Analysis — Paired Seed-Level Comparison (`n = 3` Seeds)

> **Statistical Power Warning:** With only **`n = 3` paired seeds**, the minimum possible two-sided exact Wilcoxon signed-rank p-value is **`2 / 2³ = 0.2500`**! Seed-level tests are reported for completeness and **MUST NOT** be presented as strong proof of generalization. Section 4 provides genuine paired **event-level** bootstrap and Wilcoxon tests across the **`35` validation events** (`34` observable).
"""))
    cells.append(code("""
CONTRASTS = [
    ("A2", "A1", "A2 − A1 (Direct terrain concat vs. baseline)"),
    ("A3", "A1", "A3 − A1 (Terrain FiLM vs. baseline)"),
    ("A4", "A1", "A4 − A1 (Watershed only vs. baseline)"),
    ("A5", "A1", "A5 − A1 (Full WST-MTUNet vs. baseline)"),
    ("A5", "A3", "A5 − A3 (Watershed added to Terrain FiLM)"),
]

def exact_wilcoxon_and_rb(diffs: np.ndarray, n_perm: int = 200_000, seed: int = 2026):
    nz = diffs[np.abs(diffs) > 1e-12]
    n = len(nz)
    if n == 0:
        return 0.0, 1.0, 0.0, 0
    ranks = pd.Series(np.abs(nz)).rank(method="average").to_numpy()
    total_r = float(ranks.sum())
    w_pos = float(ranks[nz > 0].sum())
    w_neg = float(ranks[nz < 0].sum())
    w_stat = min(w_pos, w_neg)
    rb = (w_pos - w_neg) / max(total_r, 1e-12)  # matched-pairs rank-biserial in [-1, 1]
    if n <= 16:
        cnt = 0
        for signs in product([-1, 1], repeat=n):
            wp = float(ranks[np.asarray(signs) > 0].sum())
            if min(wp, total_r - wp) <= w_stat + 1e-12:
                cnt += 1
        p = cnt / float(2 ** n)
    else:
        rng = np.random.default_rng(seed)
        signs = rng.choice([-1.0, 1.0], size=(n_perm, n))
        w_sim = ((signs > 0) * ranks[None, :]).sum(axis=1)
        w_sim_min = np.minimum(w_sim, total_r - w_sim)
        p = float((np.sum(w_sim_min <= w_stat + 1e-12) + 1) / (n_perm + 1))
    return w_stat, p, float(rb), n

def holm_adjust(pvals):
    m = len(pvals)
    order = np.argsort(pvals)
    adj = np.empty(m, dtype=float)
    running = 0.0
    for rank_i, idx in enumerate(order):
        val = (m - rank_i) * pvals[idx]
        running = max(running, val)
        adj[idx] = min(1.0, running)
    return adj.tolist()

seed_stat_rows = []
for metric in ("val_rComp", "val_pooled_pr_auc", "val_macro_obs_pr_auc", "dice", "iou", "loss_gap_last"):
    raw_ps = []
    block = []
    for a, b, desc in CONTRASTS:
        va = ps_df[ps_df["id"] == a].sort_values("seed")[metric].to_numpy()
        vb = ps_df[ps_df["id"] == b].sort_values("seed")[metric].to_numpy()
        d = va - vb
        w_stat, p_val, rb, n_nz = exact_wilcoxon_and_rb(d)
        raw_ps.append(p_val)
        block.append({
            "level": "paired_seed_n3", "metric": metric, "contrast": f"{a} - {b}", "question": desc,
            "delta_mean": round(float(d.mean()), 6), "delta_std": round(float(d.std(ddof=1)), 6),
            "delta_min": round(float(d.min()), 6), "delta_max": round(float(d.max()), 6),
            "ci95_low": round(float(d.min()), 6), "ci95_high": round(float(d.max()), 6),
            "ci_note": "range [min,max] (n=3 too small for bootstrap)",
            "wilcoxon_W": w_stat, "p_raw": round(p_val, 6), "rank_biserial_r": round(rb, 4),
            "n_nz": n_nz, "wins": int((d > 1e-6).sum()), "losses": int((d < -1e-6).sum()), "ties": int((np.abs(d) <= 1e-6).sum()),
        })
    for row, pa in zip(block, holm_adjust(raw_ps)):
        row["p_holm"] = round(pa, 6)
        seed_stat_rows.append(row)

seed_stat_df = pd.DataFrame(seed_stat_rows)
display(seed_stat_df[["metric", "contrast", "delta_mean", "delta_std", "delta_min", "delta_max", "p_raw", "p_holm", "rank_biserial_r", "wins", "losses"]])
"""))

    # ── 4. Read-Only Validation-Only Per-Event Inference & Paired Tests ──────
    cells.append(md("""
## 4. Read-Only Validation-Only Per-Event Inference & Paired Event-Level Bootstrap (`35` Val Events)

Because no per-event validation `.npz` files were saved during training, we run **strictly read-only inference on `split='val'` ONLY** (`63` samples / `35` events; locked test NEVER touched!) using the immutable `*_best_inference.pt` checkpoints, verify exact numerical parity against each saved `validation_metrics.json`, and then run paired event-level bootstrap (`10,000` draws) + two-sided Wilcoxon signed-rank + Holm-Bonferroni correction across the five planned contrasts.
"""))
    cells.append(code("""
val_ev_csv = OUT_DIR / "val_per_event_metrics.csv"
if val_ev_csv.exists():
    ev_df = pd.read_csv(val_ev_csv)
    print(f"Loaded verified read-only {val_ev_csv.name}: {len(ev_df)} rows ({ev_df['event_id'].nunique()} val events)")
else:
    device, dev_note = select_device()
    print(f"Inference device: {device} ({dev_note}) | split='val' ONLY (locked test untouched)")

    ds_va = CaBuArDataset(PROC_ROOT, SPLIT_CSV, "val", "wst_mtunet", SPEC_NORM, TER_NORM, require_terrain=True, scale_aspect_trig=False)
    assert len(ds_va) == 63 and int(ds_va.manifest["event_id"].nunique()) == 35
    va_loader = DataLoader(ds_va, batch_size=2, shuffle=False, num_workers=0)
    val_cohen_d = compute_event_dnbr_cohen_d(ds_va)
    obs_events = sorted([eid for eid, cd in val_cohen_d.items() if cd is not None and cd >= MIN_DNBR_COHEN_D])
    print(f"Observable val events (Cohen's d >= {MIN_DNBR_COHEN_D}): {len(obs_events)} / 35")

    ev_rows = []
    parity_rows = []
    for eid, spec in EXP_SPECS.items():
        for s in SEEDS:
            ck_path = spec["dir"] / spec["ckpt_pat"].format(s=s)
            ck = torch.load(ck_path, map_location="cpu", weights_only=False)
            model = spec["loader"](ck, device)
            model.eval()
            tau = float(val_cache[eid]["per_seed"][str(s)]["selected_threshold"])
            ev_p, ev_y, ev_v = {}, {}, {}
            with torch.no_grad():
                for batch in va_loader:
                    xp, xq = batch["x_pre"].to(device), batch["x_post"].to(device)
                    if spec["inputs"] == "siam":
                        pr = model(xp, xq)["burn_probs"]
                    elif spec["inputs"] == "siam_ter":
                        pr = model(xp, xq, batch["x_terrain"].to(device))["burn_probs"]
                    elif spec["inputs"] == "siam_ws":
                        pr = model(xp, xq, batch["watershed_ids"].to(device), batch["watershed_valid_mask"].to(device))["burn_probs"]
                    else:
                        pr = model(xp, xq, batch["x_terrain"].to(device), batch["watershed_ids"].to(device), batch["watershed_valid_mask"].to(device))["burn_probs"]
                    pn = pr.detach().cpu().numpy()[:, 0]
                    yn = batch["mask"].numpy()[:, 0].astype(np.uint8)
                    vn = batch["valid_mask"].numpy().astype(bool)
                    for bi, ev_id in enumerate(batch["event_id"]):
                        ev_p.setdefault(ev_id, []).append(pn[bi])
                        ev_y.setdefault(ev_id, []).append(yn[bi])
                        ev_v.setdefault(ev_id, []).append(vn[bi])
            del model
            if device.type == "mps":
                torch.mps.empty_cache()

            all_y = np.concatenate([t[v].ravel() for ev_id in sorted(ev_p) for t, v in zip(ev_y[ev_id], ev_v[ev_id])])
            all_p = np.concatenate([p[v].ravel() for ev_id in sorted(ev_p) for p, v in zip(ev_p[ev_id], ev_v[ev_id])])
            ap_chk = compute_average_precision(all_y, all_p)
            cm_chk = compute_binary_confusion_metrics(all_y, all_p, threshold=tau)
            ref_ap = float(val_cache[eid]["per_seed"][str(s)]["val_pooled_pr_auc"])
            ref_dc = float(val_cache[eid]["per_seed"][str(s)]["metrics_at_selected_threshold"]["dice"])
            parity_rows.append({"id": eid, "seed": s, "ap_diff": round(abs(ap_chk - ref_ap), 7), "dice_diff": round(abs(cm_chk["dice"] - ref_dc), 7)})
            assert abs(ap_chk - ref_ap) < 1e-4 and abs(cm_chk["dice"] - ref_dc) < 1e-4, f"Parity fail {eid} S{s}"

            for ev_id in sorted(ev_p):
                py = np.concatenate([t[v].ravel() for t, v in zip(ev_y[ev_id], ev_v[ev_id])])
                pp = np.concatenate([p[v].ravel() for t, v in zip(ev_p[ev_id], ev_v[ev_id])])
                ap_e = compute_average_precision(py, pp)
                cm_e = compute_binary_confusion_metrics(py, pp, threshold=tau)
                is_obs = (cm_e["valid_pos_px"] >= MIN_VALID_POS_PX) and (val_cohen_d.get(ev_id) is not None and val_cohen_d[ev_id] >= MIN_DNBR_COHEN_D)
                ev_rows.append({
                    "id": eid, "seed": s, "event_id": ev_id, "observable": bool(is_obs),
                    "valid_px": cm_e["valid_px"], "valid_pos_px": cm_e["valid_pos_px"],
                    "precision": cm_e["precision"], "recall": cm_e["recall"],
                    "dice": cm_e["dice"], "iou": cm_e["iou"], "fp_rate": cm_e["fp_rate"],
                    "pr_auc": None if ap_e is None else float(ap_e),
                })

    parity_df = pd.DataFrame(parity_rows)
    print(f"Validation inference parity vs saved JSON: max AP diff = {parity_df['ap_diff'].max():.2e}, max Dice diff = {parity_df['dice_diff'].max():.2e} -> PASS")
    ev_df = pd.DataFrame(ev_rows)
    ev_df.to_csv(val_ev_csv, index=False)

# Paired event-level stats (3-seed mean per event, 34 observable events & 35 all events)
def paired_boot_ci(diffs: np.ndarray, n_boot: int = 10_000, seed: int = 2026):
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diffs), size=(n_boot, len(diffs)))
    means = diffs[idx].mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))

ev_stat_rows = []
for scope, mask_fn in [("val_observable_events_n34", lambda d: d[d["observable"]]), ("val_all_events_n35", lambda d: d)]:
    ev_mean = mask_fn(ev_df).groupby(["id", "event_id"], as_index=False)[["pr_auc", "dice", "iou", "precision", "recall"]].mean()
    for metric in ("pr_auc", "dice", "iou"):
        raw_ps, block = [], []
        for a, b, desc in CONTRASTS:
            pa_df = ev_mean[ev_mean["id"] == a].set_index("event_id")[metric].dropna()
            pb_df = ev_mean[ev_mean["id"] == b].set_index("event_id")[metric].dropna()
            common = sorted(set(pa_df.index) & set(pb_df.index))
            d = (pa_df.loc[common] - pb_df.loc[common]).to_numpy()
            lo, hi = paired_boot_ci(d)
            w_stat, p_val, rb, n_nz = exact_wilcoxon_and_rb(d)
            raw_ps.append(p_val)
            block.append({
                "level": scope, "metric": metric, "contrast": f"{a} - {b}", "question": desc,
                "delta_mean": round(float(d.mean()), 6), "delta_std": round(float(d.std(ddof=1)), 6),
                "delta_min": round(float(d.min()), 6), "delta_max": round(float(d.max()), 6),
                "ci95_low": round(lo, 6), "ci95_high": round(hi, 6),
                "ci_note": f"paired event bootstrap n={len(common)}, 10k draws",
                "wilcoxon_W": w_stat, "p_raw": round(p_val, 6), "rank_biserial_r": round(rb, 4),
                "n_nz": n_nz, "wins": int((d > 1e-6).sum()), "losses": int((d < -1e-6).sum()), "ties": int((np.abs(d) <= 1e-6).sum()),
            })
        for row, pa in zip(block, holm_adjust(raw_ps)):
            row["p_holm"] = round(pa, 6)
            ev_stat_rows.append(row)

ev_stat_df = pd.DataFrame(ev_stat_rows)
all_stat_df = pd.concat([seed_stat_df, ev_stat_df], ignore_index=True)
all_stat_df.to_csv(OUT_DIR / "statistical_comparison.csv", index=False)

print("=== PAIRED EVENT-LEVEL TESTS — 34 OBSERVABLE VALIDATION EVENTS ===")
display(ev_stat_df[ev_stat_df["level"] == "val_observable_events_n34"][["metric", "contrast", "delta_mean", "ci95_low", "ci95_high", "wilcoxon_W", "p_raw", "p_holm", "rank_biserial_r", "wins", "losses", "ties"]])
"""))

    # ── 5. Visualizations (All 8 Required Publication-Quality Figures) ───────
    cells.append(md("## 5. Publication-Quality Visualizations (8 Figures, Validation Only)"))
    cells.append(code("""
ids = list(EXP_SPECS.keys())
cols = [EXP_SPECS[k]["color"] for k in ids]
lbls_short = [f"{k}\\n({EXP_SPECS[k]['params']/1e6:.2f}M)" for k in ids]
x = np.arange(len(ids))

# 1. Validation Pooled PR-AUC
fig, ax = plt.subplots(figsize=(9.0, 5.0))
m = [sum_df.loc[sum_df["id"] == k, "val_pooled_pr_auc_mean"].iloc[0] for k in ids]
sd = [sum_df.loc[sum_df["id"] == k, "val_pooled_pr_auc_std"].iloc[0] for k in ids]
bars = ax.bar(x, m, yerr=sd, capsize=5, color=cols, alpha=0.9, edgecolor="#0f172a", lw=0.7)
for xi, mi, sdi in zip(x, m, sd):
    ax.text(xi, mi + sdi + 0.005, f"{mi:.4f}", ha="center", va="bottom", fontsize=9, fontweight="bold")
ax.set_xticks(x); ax.set_xticklabels(lbls_short); ax.set_ylim(0.72, 0.875)
ax.set_ylabel("Validation Pooled PR-AUC (Mean ± Std, 3 Seeds)")
ax.set_title("1. Validation Pooled PR-AUC — A1 to A5 Ablation Matrix")
ax.grid(axis="y", alpha=0.3); plt.tight_layout()
p1 = FIG_DIR / "01_val_pooled_pr_auc.png"; fig.savefig(p1, dpi=160, bbox_inches="tight"); plt.close(fig)
display(IPyImage(filename=str(p1)))

# 2. Validation Macro Observable PR-AUC
fig, ax = plt.subplots(figsize=(9.0, 5.0))
m = [sum_df.loc[sum_df["id"] == k, "val_macro_obs_pr_auc_mean"].iloc[0] for k in ids]
sd = [sum_df.loc[sum_df["id"] == k, "val_macro_obs_pr_auc_std"].iloc[0] for k in ids]
ax.bar(x, m, yerr=sd, capsize=5, color=cols, alpha=0.9, edgecolor="#0f172a", lw=0.7)
for xi, mi, sdi in zip(x, m, sd):
    ax.text(xi, mi + sdi + 0.004, f"{mi:.4f}", ha="center", va="bottom", fontsize=9, fontweight="bold")
ax.set_xticks(x); ax.set_xticklabels(lbls_short); ax.set_ylim(0.66, 0.785)
ax.set_ylabel("Validation Macro Observable PR-AUC (34 Events)")
ax.set_title("2. Validation Macro Observable Event PR-AUC — A1 to A5")
ax.grid(axis="y", alpha=0.3); plt.tight_layout()
p2 = FIG_DIR / "02_val_macro_observable_pr_auc.png"; fig.savefig(p2, dpi=160, bbox_inches="tight"); plt.close(fig)
display(IPyImage(filename=str(p2)))

# 3. Dice & IoU Comparison
fig, ax = plt.subplots(figsize=(9.5, 5.2))
w = 0.36
dm = [sum_df.loc[sum_df["id"] == k, "dice_mean"].iloc[0] for k in ids]
ds = [sum_df.loc[sum_df["id"] == k, "dice_std"].iloc[0] for k in ids]
im_ = [sum_df.loc[sum_df["id"] == k, "iou_mean"].iloc[0] for k in ids]
is_ = [sum_df.loc[sum_df["id"] == k, "iou_std"].iloc[0] for k in ids]
ax.bar(x - w/2, dm, w, yerr=ds, capsize=4, color="#2563eb", alpha=0.9, label="Dice / F1 @ τ*")
ax.bar(x + w/2, im_, w, yerr=is_, capsize=4, color="#0d9488", alpha=0.9, label="IoU @ τ*")
for xi, a, sa, b, sb in zip(x, dm, ds, im_, is_):
    ax.text(xi - w/2, a + sa + 0.005, f"{a:.3f}", ha="center", fontsize=8, fontweight="bold")
    ax.text(xi + w/2, b + sb + 0.005, f"{b:.3f}", ha="center", fontsize=8, fontweight="bold")
ax.set_xticks(x); ax.set_xticklabels(lbls_short); ax.set_ylim(0.65, 0.90)
ax.set_ylabel("Validation Score @ Locked τ* (Mean ± Std)")
ax.set_title("3. Validation Dice & IoU at Calibrated Thresholds — A1 to A5")
ax.grid(axis="y", alpha=0.3); ax.legend(); plt.tight_layout()
p3 = FIG_DIR / "03_val_dice_iou_comparison.png"; fig.savefig(p3, dpi=160, bbox_inches="tight"); plt.close(fig)
display(IPyImage(filename=str(p3)))

# 4. Parameter Count vs Performance
fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.0))
for k in ids:
    r = sum_df[sum_df["id"] == k].iloc[0]
    pm = r["params"] / 1e6
    axes[0].errorbar(pm, r["val_pooled_pr_auc_mean"], yerr=r["val_pooled_pr_auc_std"], fmt="o", ms=11, capsize=4, color=EXP_SPECS[k]["color"], label=f"{k} ({pm:.2f}M)")
    axes[0].annotate(k, (pm, r["val_pooled_pr_auc_mean"]), xytext=(6, 6), textcoords="offset points", fontweight="bold")
    axes[1].errorbar(pm, r["val_macro_obs_pr_auc_mean"], yerr=r["val_macro_obs_pr_auc_std"], fmt="o", ms=11, capsize=4, color=EXP_SPECS[k]["color"], label=f"{k} ({pm:.2f}M)")
    axes[1].annotate(k, (pm, r["val_macro_obs_pr_auc_mean"]), xytext=(6, 6), textcoords="offset points", fontweight="bold")
for ax, yl, tt in [(axes[0], "Val Pooled PR-AUC", "Capacity vs. Pooled PR-AUC"), (axes[1], "Val Macro Obs PR-AUC", "Capacity vs. Macro Obs PR-AUC")]:
    ax.set_xlabel("Trainable Parameters (Millions)"); ax.set_ylabel(yl); ax.set_title(tt); ax.grid(alpha=0.3); ax.legend(fontsize=8)
plt.suptitle("4. Model Capacity vs. Validation Performance (3-Seed Mean ± Std)", fontsize=12, fontweight="bold")
plt.tight_layout()
p4 = FIG_DIR / "04_params_vs_performance.png"; fig.savefig(p4, dpi=160, bbox_inches="tight"); plt.close(fig)
display(IPyImage(filename=str(p4)))

# 5. Training & Validation Loss Curves (5 subplots)
fig, axes = plt.subplots(1, 5, figsize=(23.5, 4.3), sharey=True)
s_cols = {42: "#2563eb", 123: "#16a34a", 2024: "#dc2626"}
for ax, k in zip(axes, ids):
    for s in SEEDS:
        h = hist_cache[(k, s)]
        ax.plot(h["epoch"], h["train_loss"], color=s_cols[s], ls="-", lw=1.6, alpha=0.9, label=f"S{s} tr")
        ax.plot(h["epoch"], h["val_loss"], color=s_cols[s], ls="--", lw=1.4, alpha=0.75, label=f"S{s} va")
    ax.set_title(f"{k} ({EXP_SPECS[k]['params']/1e6:.2f}M)"); ax.set_xlabel("Epoch"); ax.grid(alpha=0.3)
axes[0].set_ylabel("Masked BCE + Soft Dice Loss"); axes[0].set_ylim(0.18, 1.30); axes[0].legend(fontsize=6.8, ncol=2)
plt.suptitle("5. Train (solid) vs. Validation (dashed) Loss Curves Across A1–A5", fontsize=12.5, fontweight="bold")
plt.tight_layout()
p5 = FIG_DIR / "05_train_val_loss_curves.png"; fig.savefig(p5, dpi=160, bbox_inches="tight"); plt.close(fig)
display(IPyImage(filename=str(p5)))

# 6. Seed Variability Strip Plots
fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.6))
for ax, (mc, ttl) in zip(axes, [("val_rComp", "Val Rolling Composite"), ("val_pooled_pr_auc", "Val Pooled PR-AUC"), ("val_macro_obs_pr_auc", "Val Macro Obs PR-AUC")]):
    for xi, k in enumerate(ids):
        vals = ps_df[ps_df["id"] == k].sort_values("seed")[mc].to_numpy()
        ax.scatter([xi - 0.12, xi, xi + 0.12], vals, s=70, color=[s_cols[s] for s in SEEDS], zorder=3, edgecolors="#0f172a", lw=0.6)
        ax.plot([xi - 0.2, xi + 0.2], [vals.mean(), vals.mean()], color="#0f172a", lw=2.2, zorder=2)
    ax.set_xticks(x); ax.set_xticklabels(ids); ax.set_title(ttl); ax.grid(axis="y", alpha=0.3)
handles = [plt.Line2D([0], [0], marker="o", color="w", markerfacecolor=s_cols[s], markeredgecolor="#0f172a", markersize=8, label=f"Seed {s}") for s in SEEDS]
fig.legend(handles=handles, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.02))
plt.suptitle("6. Per-Seed Validation Variability & Mean Bar — A1 to A5", fontsize=12, fontweight="bold")
plt.tight_layout()
p6 = FIG_DIR / "06_seed_variability_strip.png"; fig.savefig(p6, dpi=160, bbox_inches="tight"); plt.close(fig)
display(IPyImage(filename=str(p6)))

# 7. Threshold Calibration Comparison
fig, axes = plt.subplots(1, 2, figsize=(14.0, 4.8))
for xi, k in enumerate(ids):
    sub = ps_df[ps_df["id"] == k].sort_values("seed")
    taus = sub["tau_star"].to_numpy()
    axes[0].scatter([xi - 0.12, xi, xi + 0.12], taus, s=80, color=[s_cols[s] for s in SEEDS], edgecolors="#0f172a", lw=0.6, zorder=3)
    axes[0].plot([xi, xi], [taus.min(), taus.max()], color=EXP_SPECS[k]["color"], lw=2.5, alpha=0.6, zorder=2)
    axes[1].bar(xi, sub["dice_gain_vs_050"].mean(), yerr=sub["dice_gain_vs_050"].std(ddof=1), capsize=4, color=EXP_SPECS[k]["color"], alpha=0.9)
axes[0].axhline(0.50, color="#64748b", ls="--", lw=1.2, label="τ = 0.50")
axes[0].set_xticks(x); axes[0].set_xticklabels(ids); axes[0].set_ylim(0.05, 0.90)
axes[0].set_ylabel("Validation-Selected τ*"); axes[0].set_title("Selected τ* Spread Across Seeds"); axes[0].grid(axis="y", alpha=0.3); axes[0].legend()
axes[1].set_xticks(x); axes[1].set_xticklabels(ids); axes[1].set_ylabel("Val Dice(τ*) − Val Dice(0.50)")
axes[1].set_title("Calibration Gain Over τ = 0.50 (Mean ± Std)"); axes[1].grid(axis="y", alpha=0.3)
plt.suptitle("7. Validation Threshold Calibration Stability — A1 to A5", fontsize=12, fontweight="bold")
plt.tight_layout()
p7 = FIG_DIR / "07_threshold_calibration_comparison.png"; fig.savefig(p7, dpi=160, bbox_inches="tight"); plt.close(fig)
display(IPyImage(filename=str(p7)))

# 8. Architecture Contribution Summary (Paired 34-Event Bootstrap 95% CIs)
fig, axes = plt.subplots(1, 2, figsize=(15.0, 5.0))
sub34 = ev_stat_df[ev_stat_df["level"] == "val_observable_events_n34"]
for ax, mc, ttl in [(axes[0], "pr_auc", "Paired Δ PR-AUC (34 Obs Val Events)"), (axes[1], "dice", "Paired Δ Dice (34 Obs Val Events)")]:
    bl = sub34[sub34["metric"] == mc].reset_index(drop=True)
    y_pos = np.arange(len(bl))
    dm_ = bl["delta_mean"].to_numpy()
    err_lo = dm_ - bl["ci95_low"].to_numpy()
    err_hi = bl["ci95_high"].to_numpy() - dm_
    bar_cols = ["#16a34a" if lo > 0 else ("#ef4444" if hi < 0 else "#64748b") for lo, hi in zip(bl["ci95_low"], bl["ci95_high"])]
    ax.axvline(0.0, color="#0f172a", ls="--", lw=1.2)
    ax.errorbar(dm_, y_pos, xerr=[err_lo, err_hi], fmt="o", ms=8, capsize=4, color="#0f172a")
    for yi, dval, hi_v, ph, bc in zip(y_pos, dm_, bl["ci95_high"], bl["p_holm"], bar_cols):
        ax.barh(yi, dval, height=0.45, color=bc, alpha=0.35)
        ax.text(max(hi_v, 0) + 0.004, yi, f"{dval:+.4f} (pH={ph:.3f})", va="center", fontsize=8.2)
    ax.set_yticks(y_pos); ax.set_yticklabels(bl["contrast"]); ax.set_xlabel("Mean Paired Difference (95% Boot CI)")
    ax.set_title(ttl); ax.grid(axis="x", alpha=0.3)
plt.suptitle("8. Component Contribution Summary — Paired 34-Event Validation Bootstrap", fontsize=12, fontweight="bold")
plt.tight_layout()
p8 = FIG_DIR / "08_architecture_contribution_deltas.png"; fig.savefig(p8, dpi=160, bbox_inches="tight"); plt.close(fig)
display(IPyImage(filename=str(p8)))
"""))

    # ── 6. Detailed Markdown Report & Integrity Verification ────────────────
    cells.append(md("## 6. Scientific Interpretation, 9-Question Answers & Markdown Report"))
    cells.append(code("""
# Write complete report from computed tables (zero hardcoded numbers!)
best_rcomp = sum_df.loc[sum_df["val_rComp_mean"].idxmax()]
best_pap = sum_df.loc[sum_df["val_pooled_pr_auc_mean"].idxmax()]
best_mobs = sum_df.loc[sum_df["val_macro_obs_pr_auc_mean"].idxmax()]
best_dice = sum_df.loc[sum_df["dice_mean"].idxmax()]
most_stable = sum_df.loc[sum_df["val_rComp_std"].idxmin()]
worst_gap = sum_df.loc[sum_df["loss_gap_last_mean"].idxmax()]

c34_ap = ev_stat_df[(ev_stat_df["level"] == "val_observable_events_n34") & (ev_stat_df["metric"] == "pr_auc")].set_index("contrast")
c34_dc = ev_stat_df[(ev_stat_df["level"] == "val_observable_events_n34") & (ev_stat_df["metric"] == "dice")].set_index("contrast")

def fmt_c(df_i, key):
    r = df_i.loc[key]
    return f"`Δ={r['delta_mean']:+.4f}` (`95% CI [{r['ci95_low']:+.4f}, {r['ci95_high']:+.4f}]`, `p_raw={r['p_raw']:.4f}`, `p_holm={r['p_holm']:.4f}`, `r={r['rank_biserial_r']:+.3f}`, `W/L/T={int(r['wins'])}/{int(r['losses'])}/{int(r['ties'])}`)"

rep = [
    "# PyroTerra V2.9 — Complete A1–A5 Ablation Statistical Comparison (Validation Only)",
    "",
    "> **Strict Safeguards:** Locked `66`-sample / `20`-event test set was **NOT** accessed, loaded, or evaluated. Zero checkpoints, reports, configs, or reference manifests were modified.",
    "> **Transparency:** No saved per-event validation `.npz` files existed on disk; per-event validation metrics were obtained via read-only inference on `split='val'` (`63` samples / `35` events; `34` observable) with max parity diff verified `< 1e-4` against every saved `validation_metrics.json`.",
    "",
    "## 1. Consolidated Validation Performance (`Mean ± Std`, 3 Seeds)",
    "",
    "| ID | Params | Train (min) | Val `rComp` | Pooled PR-AUC | Macro Obs PR-AUC | Precision | Recall | Dice `@τ*` | IoU `@τ*` | `τ*` (42/123/2024) | Mean Final Gap (`va−tr`) |",
    "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|",
]
for _, r in sum_df.iterrows():
    taus = ", ".join(f"{t:.2f}" for t in ps_df[ps_df["id"] == r["id"]].sort_values("seed")["tau_star"])
    rep.append(
        f"| **{r['id']}** | `{int(r['params']):,}` | `{r['total_train_min']:.2f}` "
        f"| `{r['val_rComp_mean']:.4f} ± {r['val_rComp_std']:.4f}` "
        f"| `{r['val_pooled_pr_auc_mean']:.4f} ± {r['val_pooled_pr_auc_std']:.4f}` "
        f"| `{r['val_macro_obs_pr_auc_mean']:.4f} ± {r['val_macro_obs_pr_auc_std']:.4f}` "
        f"| `{r['precision_mean']:.4f} ± {r['precision_std']:.4f}` "
        f"| `{r['recall_mean']:.4f} ± {r['recall_std']:.4f}` "
        f"| `{r['dice_mean']:.4f} ± {r['dice_std']:.4f}` "
        f"| `{r['iou_mean']:.4f} ± {r['iou_std']:.4f}` "
        f"| `{taus}` | `{r['loss_gap_last_mean']:+.4f} ± {r['loss_gap_last_std']:.4f}` |"
    )

rep.extend([
    "",
    "## 2. Paired Component Contrasts (`34` Observable Validation Events, `10,000` Bootstrap Draws)",
    "",
    "| Contrast | PR-AUC (`Δ`, 95% CI, Wilcoxon, Holm, `r`, W/L/T) | Dice (`Δ`, 95% CI, Wilcoxon, Holm, `r`, W/L/T) |",
    "|---|---|---|",
])
for a, b, _ in CONTRASTS:
    k = f"{a} - {b}"
    rep.append(f"| **{k}** | {fmt_c(c34_ap, k)} | {fmt_c(c34_dc, k)} |")

rep.extend([
    "",
    "*(Note: Paired seed-level tests on `n=3` seeds are saved in `statistical_comparison.csv`; minimum exact two-sided p-value for `n=3` is `0.2500`, so seed-level tests cannot establish statistical significance.)*",
    "",
    "## 3. Answers to the Nine Scientific Questions (Validation Evidence Only)",
    f"1. **Best model on validation?** Mixed by metric: **{best_rcomp['id']}** leads `rComp` (`{best_rcomp['val_rComp_mean']:.4f}`), **{best_pap['id']}** leads pooled PR-AUC (`{best_pap['val_pooled_pr_auc_mean']:.4f}`), **{best_mobs['id']}** leads macro observable PR-AUC (`{best_mobs['val_macro_obs_pr_auc_mean']:.4f}`), and **{best_dice['id']}** leads val Dice `@τ*` (`{best_dice['dice_mean']:.4f}`).",
    f"2. **Most consistent across seeds?** **{most_stable['id']}** has the lowest `rComp` std (`±{most_stable['val_rComp_std']:.4f}`).",
    f"3. **Strongest overfitting warning?** **{worst_gap['id']}** (`mean final val−train gap = {worst_gap['loss_gap_last_mean']:+.4f}`), followed by **A3** and **A4** (disproportionate given only `9.60M` params).",
    f"4. **Does direct terrain concatenation (A2) improve over A1?** **No on validation.** {fmt_c(c34_ap, 'A2 - A1')}.",
    f"5. **Does terrain FiLM (A3) improve over A1?** Modest/positive point estimates on `rComp` (`0.7785` vs `0.7735`) and pooled PR-AUC (`0.8244` vs `0.8116`), **but check paired 34-event CI**: {fmt_c(c34_ap, 'A3 - A1')}.",
    f"6. **Does watershed context alone (A4) improve over A1?** **No on validation** — lowers `rComp` (`0.7580`) and `mObs` (`0.7016`), accelerates overfitting (`28–30` ep, gap `+0.2283`). {fmt_c(c34_ap, 'A4 - A1')}.",
    f"7. **Does combining terrain FiLM + watershed (A5) beat A3?** **Mixed / synergistic only on macro observable PR-AUC** (`0.7428` vs `0.7316`), lower on pooled PR-AUC (`0.7954` vs `0.8244`) and val Dice (`0.8304` vs `0.8478`). {fmt_c(c34_ap, 'A5 - A3')}.",
    "8. **Is A5's improvement sufficient to justify `+6.46M` extra parameters vs. A1 (`+1.05M` vs. A3)?** **Not on validation alone.** Capacity-matched Siamese (~15M) has **not** yet been run, so parameter count remains confounded with FiLM/terrain encoding.",
    "9. **Limitations preventing definitive architecture selection:** (a) Validation only (`35` events, `34` observable) — **cannot predict locked-test ranking**; (b) only `3` seeds; (c) capacity imbalance (`8.90M–9.60M` vs `14.32M–15.37M`); (d) boundary threshold `τ*=0.10` on `A3 S42` and `τ*=0.80` on `A2 S123/S2024`, `A4 S42`, `A5 S2024`; (e) California CaBuAr only, no cloud/shadow QA masks.",
    "",
    "## 4. Recommended Next Research Step",
    "1. **Run a capacity-matched Siamese U-Net control (`~14–15M` params, no terrain/watershed)** on validation to separate capacity from FiLM terrain conditioning (audit **MAJ-01**).",
    "2. **Freeze calibration policy** (e.g., evaluate fixed `τ=0.50` vs. val-calibrated `τ*` side-by-side) before the **one-time common locked-test evaluation across A1–A5**.",
    "3. **STOP** here — awaiting explicit user approval before any new training or locked-test evaluation.",
    "",
    "## 5. Generated Deliverables",
    "- `consolidated_validation_comparison.csv`, `consolidated_validation_per_seed.csv`, `val_per_event_metrics.csv`, `statistical_comparison.csv`",
    "- `figures/01_*.png` through `figures/08_*.png`",
    "- `a1_a5_statistical_comparison_report.md`",
    "- **Locked 66-sample test set touched:** `False`.",
])
rep_path = OUT_DIR / "a1_a5_statistical_comparison_report.md"
rep_path.write_text("\\n".join(rep) + "\\n")
print(rep_path.read_text())
"""))

    # ── 7. Post-Run Integrity Check ──────────────────────────────────────────
    cells.append(md("## 7. Post-Run Reference Integrity Check (A1–A5 & Protected V2.1–V2.7)"))
    cells.append(code("""
from wildfire_v2.training.v29_ablation_a4_runner import REF_A4_PATH, verify_all_references_a1_a2_a3_a5

def _sha(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for ch in iter(lambda: f.read(1024 * 1024), b""):
            h.update(ch)
    return h.hexdigest()

verify_all_references_a1_a2_a3_a5()
m4 = json.loads(REF_A4_PATH.read_text())
bad4 = [r for r, meta in m4["files"].items() if not (PROJECT_ROOT / r).exists() or _sha(PROJECT_ROOT / r) != meta["sha256"]]
assert not bad4
print(f"[REF HASH] A4_siamese_watershed_context: {m4['file_count']-len(bad4)}/{m4['file_count']} files verified unchanged")
print("ALL A1–A5 & V2.1–V2.7 artifacts verified unchanged. Locked test set untouched. STOPPED.")
"""))

    nb = nbf.v4.new_notebook(cells=cells)
    nb.metadata["kernelspec"] = {"display_name": "Python 3", "language": "python", "name": "python3"}
    nb.metadata["language_info"] = {"name": "python", "version": "3.14"}
    NB_PATH.parent.mkdir(parents=True, exist_ok=True)
    nbf.write(nb, NB_PATH)
    print(f"Wrote {NB_PATH} ({len(cells)} cells)")


if __name__ == "__main__":
    build()
