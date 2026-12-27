"""Builder for PyroTerra V2.9 Notebook 30: A3 and A6 Zero-Shot External Validation on FLOGA V2.

Extends completed Notebook 29 (`MTU-Net`, `A1`, `A5`, `A7`) by evaluating frozen CaBuAr-trained
checkpoints for:
  - A3: `SiameseTerrainFiLMUNet` (14,316,001 params, seeds 42/123/2024, tau*=0.10/0.20/0.40)
  - A6: `SiameseCapacityMatchedUNet` (14,518,513 params, seeds 42/123/2024, tau*=0.70/0.75/0.75)

Reuses exact verified NB29 protocol & outputs (read-only):
  - `wildfire_v2/results/v29_external_validation_floga_a3_a6/a3_a6_external_per_event_metrics.csv`
  - `wildfire_v2/results/v29_external_validation_floga_a3_a6/vis_cache_a3_a6.npz`
  - `wildfire_v2/results/v29_external_validation_floga_a3_a6/checkpoint_hash_manifest.json`
  - `wildfire_v2/results/v29_external_validation_floga/external_per_event_metrics.csv` (read-only)
  - `wildfire_v2/results/v29_external_validation_floga/vis_cache.npz` (read-only)

STRICT SAFEGUARDS:
  - ZERO CaBuAr locked-test access (66 samples untouched).
  - ZERO FLOGA locked-test access (2019/637342_48, 2021/887929_754 excluded).
  - ZERO retraining, ZERO fine-tuning, ZERO external normalization, ZERO threshold tuning.
  - ZERO modifications to NB29 outputs or A1-A7 code, checkpoints, configs, or manifests.
"""

from __future__ import annotations

from pathlib import Path
import nbformat as nbf

NB_PATH = (
    Path(__file__).resolve().parents[1]
    / "notebooks"
    / "30_v29_a3_a6_external_generalization.ipynb"
)


def md(text: str):
    return nbf.v4.new_markdown_cell(text.strip() + "\n")


def code(text: str):
    return nbf.v4.new_code_cell(text.strip() + "\n")


def build() -> None:
    cells = []

    cells.append(md("""
# PyroTerra V2.9 — A3 & A6 Zero-Shot External Geographic Generalization (CaBuAr → FLOGA V2)

**Objective:** Disentangle the root cause of `A5` (`WST-MTUNet`)'s strong zero-shot out-of-distribution (OOD) performance observed in Notebook 29 (`CaBuAr California → FLOGA V2 Greece/Aegean`, `0` bbox overlap, `IoU = 0.000000`) by evaluating two controlled ablations under the **exact same frozen protocol**:

- **A3 — `SiameseTerrainFiLMUNet` (`14,316,001` params):** Terrain encoder + FiLM conditioning, **no** watershed context (`τ* = 0.10, 0.20, 0.40`).
- **A6 — `SiameseCapacityMatchedUNet` (`14,518,513` params):** Spectral-only capacity-matched Siamese (`stage_channels=(40,80,160,328,656)`), **no** terrain, **no** watershed (`τ* = 0.70, 0.75, 0.75`).

Combined with Notebook 29's read-only results (`MTU-Net`, `A1: Siamese`, `A5: WST-MTUNet`, `A7: A5-Lite`), this creates a **6-model controlled external generalization study** isolating:
1. **Terrain FiLM effect at matched capacity:** `A3 vs A6`
2. **Terrain FiLM vs original baseline:** `A3 vs A1`
3. **Watershed + full conditioning beyond FiLM:** `A3 vs A5`
4. **Pure model capacity effect (spectral-only):** `A6 vs A1`
5. **Unbounded FiLM-only vs bounded/compact A5-Lite:** `A3 vs A7`

> **Strict Safeguards:** Zero training or fine-tuning; zero CaBuAr locked `66`-sample test access; zero FLOGA locked `2`-event test access (`2019/637342_48`, `2021/887929_754` strictly excluded); frozen CaBuAr train-only normalization statistics and locked validation `τ*` thresholds applied verbatim; header-name band loading (`CANONICAL_S2_9`); NB29 outputs and A1–A7 reference manifests strictly read-only.
"""))

    # ── 1. Load, Parity Checks & Checkpoint Provenance ──────────────────────
    cells.append(md("## 1. Load Frozen Results, Verify Checkpoint Hashes & Event-Set Parity"))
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
from matplotlib.colors import ListedColormap
import numpy as np
import pandas as pd

PROJECT_ROOT = Path.cwd().resolve()
while PROJECT_ROOT.name != "wildfire_project" and PROJECT_ROOT != PROJECT_ROOT.parent:
    PROJECT_ROOT = PROJECT_ROOT.parent
assert PROJECT_ROOT.name == "wildfire_project"
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from wildfire_v2.training.v29_ablation_a5_lite_runner import verify_all_references_a1_to_a6

V2_ROOT = PROJECT_ROOT / "wildfire_v2"
BASE = V2_ROOT / "results" / "v29_model_training"
NB29_DIR = V2_ROOT / "results" / "v29_external_validation_floga"
OUT_DIR = V2_ROOT / "results" / "v29_external_validation_floga_a3_a6"
FIG_DIR = OUT_DIR / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()

# 1) Load checkpoint provenance manifest
ckpt_mf = json.loads((OUT_DIR / "checkpoint_hash_manifest.json").read_text())
assert ckpt_mf["cabuar_locked_test_accessed"] is False
assert ckpt_mf["floga_locked_test_accessed"] is False
ckpt_df = pd.DataFrame(ckpt_mf["checkpoints"])
display(ckpt_df[["model", "seed", "selected_threshold_locked", "best_epoch", "bytes", "sha_verified_match", "sha256"]])

# Confirm norm stats SHA-256 match current configs verbatim
spec_norm_sha = sha256_file(PROJECT_ROOT / ckpt_mf["spectral_norm_path"])
ter_norm_sha = sha256_file(PROJECT_ROOT / ckpt_mf["terrain_norm_path"])
assert spec_norm_sha == ckpt_mf["spectral_norm_sha256"], "Spectral norm SHA mismatch!"
assert ter_norm_sha == ckpt_mf["terrain_norm_sha256"], "Terrain norm SHA mismatch!"
print(f"PASS: Norm stats verified | spectral={spec_norm_sha[:16]}... | terrain={ter_norm_sha[:16]}...")

# 2) Load A3/A6 CSV and read-only NB29 CSV
a36_df = pd.read_csv(OUT_DIR / "a3_a6_external_per_event_metrics.csv")
nb29_df = pd.read_csv(NB29_DIR / "external_per_event_metrics.csv")

assert len(a36_df) == 44 * 2 * 3, f"Expected 264 A3/A6 rows, got {len(a36_df)}"
assert len(nb29_df) == 44 * 4 * 3, f"Expected 528 NB29 rows, got {len(nb29_df)}"

# Strict FLOGA locked-test exclusion check
LOCKED_FLOGA_TEST = {"2019/637342_48", "2021/887929_754"}
for label, df in [("NB29", nb29_df), ("A3/A6", a36_df)]:
    assert "test" not in set(df["floga_split"].unique()), f"{label} leaked FLOGA test split!"
    assert LOCKED_FLOGA_TEST.isdisjoint(set(df["event_id"].unique())), f"{label} contains locked FLOGA test event!"

# Exact event-set, resolution, valid_px, valid_pos_px, and n_valid_tiles parity!
ev_nb29 = nb29_df.drop_duplicates("event_id")[["event_id", "floga_split", "resolution", "year", "n_valid_tiles", "valid_px", "valid_pos_px"]].sort_values("event_id").reset_index(drop=True)
ev_a36  = a36_df.drop_duplicates("event_id")[["event_id", "floga_split", "resolution", "year", "n_valid_tiles", "valid_px", "valid_pos_px"]].sort_values("event_id").reset_index(drop=True)
pd.testing.assert_frame_equal(ev_nb29, ev_a36)
print("PASS: Exact 44/44 event parity (IDs, split, resolution, year, valid tiles, valid_px, valid_pos_px) matches NB29 bit-for-bit.")

# Check TP+FP+TN+FN == valid_px for all A3/A6 rows
assert ((a36_df["tp_star"] + a36_df["fp_star"] + a36_df["tn_star"] + a36_df["fn_star"]) == a36_df["valid_px"]).all()
assert ((a36_df["tp_050"] + a36_df["fp_050"] + a36_df["tn_050"] + a36_df["fn_050"]) == a36_df["valid_px"]).all()
print("PASS: All 264 A3/A6 confusion-matrix rows sum exactly to valid_px (both @tau* and @0.50).")

# Merge into unified 6-model dataframe (read-only in memory; NB29 untouched on disk)
common_cols = [c for c in nb29_df.columns if c in a36_df.columns]
all_ext_df = pd.concat([nb29_df[common_cols], a36_df[common_cols]], ignore_index=True)
assert len(all_ext_df) == 44 * 6 * 3  # 792 rows

MODEL_ORDER = ["MTU-Net", "A1: Siamese", "A3: Terrain FiLM", "A5: WST-MTUNet", "A6: Cap-Matched", "A7: A5-Lite"]
MODEL_META = {
    "MTU-Net":          {"params": 7_853_921,  "color": "#64748b", "short": "MTU-Net", "terrain": False, "watershed": False},
    "A1: Siamese":      {"params": 8_900_865,  "color": "#0d9488", "short": "A1",      "terrain": False, "watershed": False},
    "A3: Terrain FiLM": {"params": 14_316_001, "color": "#2563eb", "short": "A3",      "terrain": True,  "watershed": False},
    "A5: WST-MTUNet":   {"params": 15_365_537, "color": "#7c3aed", "short": "A5",      "terrain": True,  "watershed": True},
    "A6: Cap-Matched":  {"params": 14_518_513, "color": "#f59e0b", "short": "A6",      "terrain": False, "watershed": False},
    "A7: A5-Lite":      {"params": 10_783_254, "color": "#16a34a", "short": "A7",      "terrain": True,  "watershed": True},
}
obs_ext = all_ext_df[all_ext_df["valid_pos_px"] > 0].copy()
zero_pos_evs = sorted(set(all_ext_df["event_id"]) - set(obs_ext["event_id"]))
n_all = int(obs_ext["event_id"].nunique())
n_20m = int(obs_ext[obs_ext["resolution"] == "20m"]["event_id"].nunique())
n_60m = int(obs_ext[obs_ext["resolution"] == "60m"]["event_id"].nunique())
print(f"Non-zero burned events: {n_all} ({n_20m} x 20 m native-res matched + {n_60m} x 60 m cross-resolution) | Excluded (0 valid burned px): {zero_pos_evs}")
print("Note on pooled pixel metrics: NB29 did not persist raw tp/fp/tn/fn, so pooled pixel metrics are computed cleanly for A3 & A6 only; cross-model comparisons use event-macro metrics.")
"""))

    # ── 2. Consolidated 6-Model Event-Macro & A3/A6 Pooled Pixel Tables ───────
    cells.append(md("## 2. Resolution-Stratified External Metrics: Event-Macro (All 6 Models) & Pooled Pixel (A3/A6)"))
    cells.append(code("""
N_BOOT = 10_000
BOOT_SEED = 2026

def boot_ci(vals, n_boot=N_BOOT, seed=BOOT_SEED):
    vals = np.asarray([v for v in vals if v is not None and np.isfinite(v)], dtype=np.float64)
    if len(vals) < 2:
        return (np.nan, np.nan)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(vals), size=(n_boot, len(vals)))
    bm = vals[idx].mean(axis=1)
    return float(np.quantile(bm, 0.025)), float(np.quantile(bm, 0.975))

COHORTS = [
    ("20m_native_matched", obs_ext[obs_ext["resolution"] == "20m"]),
    ("60m_cross_resolution", obs_ext[obs_ext["resolution"] == "60m"]),
    ("ALL_43_nonzero", obs_ext),
]

sum_rows = []
for cname, sub_df in COHORTS:
    for mname in MODEL_ORDER:
        m_sub = sub_df[sub_df["model"] == mname]
        # Seed-level mean ± std of event-macro metrics
        sg = m_sub.groupby("seed")[["pr_auc", "precision_star", "recall_star", "dice_star", "iou_star", "fp_rate_star", "precision_050", "recall_050", "dice_050", "iou_050"]].mean()
        # Event-level seed-averaged values for bootstrap CI
        eg = m_sub.groupby("event_id")[["pr_auc", "dice_star", "iou_star", "dice_050"]].mean()
        ap_lo, ap_hi = boot_ci(eg["pr_auc"].to_numpy())
        d_lo, d_hi = boot_ci(eg["dice_star"].to_numpy())
        i_lo, i_hi = boot_ci(eg["iou_star"].to_numpy())
        sum_rows.append({
            "cohort": cname, "n_events": int(len(eg)), "model": mname,
            "params": MODEL_META[mname]["params"],
            "macro_pr_auc_mean": float(sg["pr_auc"].mean()), "macro_pr_auc_std": float(sg["pr_auc"].std(ddof=1)),
            "pr_auc_boot_lo": ap_lo, "pr_auc_boot_hi": ap_hi,
            "macro_dice_star_mean": float(sg["dice_star"].mean()), "macro_dice_star_std": float(sg["dice_star"].std(ddof=1)),
            "dice_star_boot_lo": d_lo, "dice_star_boot_hi": d_hi,
            "macro_iou_star_mean": float(sg["iou_star"].mean()), "macro_iou_star_std": float(sg["iou_star"].std(ddof=1)),
            "iou_star_boot_lo": i_lo, "iou_star_boot_hi": i_hi,
            "macro_prec_star_mean": float(sg["precision_star"].mean()), "macro_prec_star_std": float(sg["precision_star"].std(ddof=1)),
            "macro_rec_star_mean": float(sg["recall_star"].mean()), "macro_rec_star_std": float(sg["recall_star"].std(ddof=1)),
            "macro_fp_rate_star_mean": float(sg["fp_rate_star"].mean()), "macro_fp_rate_star_std": float(sg["fp_rate_star"].std(ddof=1)),
            "macro_dice_050_mean": float(sg["dice_050"].mean()), "macro_dice_050_std": float(sg["dice_050"].std(ddof=1)),
            "macro_iou_050_mean": float(sg["iou_050"].mean()), "macro_iou_050_std": float(sg["iou_050"].std(ddof=1)),
            "macro_prec_050_mean": float(sg["precision_050"].mean()), "macro_rec_050_mean": float(sg["recall_050"].mean()),
        })

comp_df = pd.DataFrame(sum_rows)
comp_df.to_csv(OUT_DIR / "consolidated_six_model_external_comparison.csv", index=False)

for cname in ("20m_native_matched", "60m_cross_resolution", "ALL_43_nonzero"):
    print(f"\\n=== {cname} ===")
    display(comp_df[comp_df["cohort"] == cname][
        ["model", "n_events", "macro_pr_auc_mean", "macro_pr_auc_std", "macro_dice_star_mean", "macro_dice_star_std",
         "macro_iou_star_mean", "macro_prec_star_mean", "macro_rec_star_mean", "macro_dice_050_mean", "macro_fp_rate_star_mean"]
    ].round(4))

# Dedicated pooled pixel-level table for A3 & A6 (from exact saved TP/FP/TN/FN across ALL 43 non-zero events!)
def calc_pooled(df_sub, pfx):
    tp = int(df_sub[f"tp_{pfx}"].sum()); fp = int(df_sub[f"fp_{pfx}"].sum())
    tn = int(df_sub[f"tn_{pfx}"].sum()); fn = int(df_sub[f"fn_{pfx}"].sum())
    prec = tp / max(tp + fp, 1)
    rec = tp / max(tp + fn, 1)
    dice = (2 * tp) / max(2 * tp + fp + fn, 1)
    iou = tp / max(tp + fp + fn, 1)
    fpr = fp / max(fp + tn, 1)
    return {"tp": tp, "fp": fp, "tn": tn, "fn": fn, "precision": prec, "recall": rec, "dice": dice, "iou": iou, "fp_rate": fpr}

pooled_seed_rows = []
a36_obs = a36_df[a36_df["valid_pos_px"] > 0].copy()
for cname, sub_df in [
    ("20m_native_matched", a36_obs[a36_obs["resolution"] == "20m"]),
    ("60m_cross_resolution", a36_obs[a36_obs["resolution"] == "60m"]),
    ("ALL_43_nonzero", a36_obs),
]:
    for mname in ("A3: Terrain FiLM", "A6: Cap-Matched"):
        for s in (42, 123, 2024):
            ss = sub_df[(sub_df["model"] == mname) & (sub_df["seed"] == s)]
            ms = calc_pooled(ss, "star")
            m5 = calc_pooled(ss, "050")
            pooled_seed_rows.append({
                "cohort": cname, "n_events": int(len(ss)), "model": mname, "seed": s,
                "tau_star": float(ss["tau_star"].iloc[0]),
                "valid_px": int(ss["valid_px"].sum()), "valid_pos_px": int(ss["valid_pos_px"].sum()),
                "tp_star": ms["tp"], "fp_star": ms["fp"], "tn_star": ms["tn"], "fn_star": ms["fn"],
                "pooled_prec_star": ms["precision"], "pooled_rec_star": ms["recall"],
                "pooled_dice_star": ms["dice"], "pooled_iou_star": ms["iou"], "pooled_fpr_star": ms["fp_rate"],
                "pooled_prec_050": m5["precision"], "pooled_rec_050": m5["recall"],
                "pooled_dice_050": m5["dice"], "pooled_iou_050": m5["iou"],
            })
pooled_seed_df = pd.DataFrame(pooled_seed_rows)
pooled_seed_df.to_csv(OUT_DIR / "a3_a6_pooled_pixel_metrics.csv", index=False)

print("\\n=== A3 & A6 POOLED PIXEL-LEVEL METRICS (3-Seed Mean ± Std, Exact Saved TP/FP/TN/FN) ===")
display(pooled_seed_df.groupby(["cohort", "model"], sort=False)[
    ["pooled_dice_star", "pooled_iou_star", "pooled_prec_star", "pooled_rec_star", "pooled_dice_050", "pooled_fpr_star"]
].agg(["mean", "std"]).round(4))

# Per-seed event-macro summary for ALL 6 models (important for tau* sensitivity check!)
per_seed_macro = obs_ext.groupby(["model", "seed", "tau_star"], as_index=False)[
    ["pr_auc", "precision_star", "recall_star", "dice_star", "iou_star", "dice_050", "iou_050", "precision_050", "recall_050", "fp_rate_star"]
].mean()
per_seed_macro["dice_delta_star_minus_050"] = per_seed_macro["dice_star"] - per_seed_macro["dice_050"]
per_seed_macro["sort_k"] = per_seed_macro["model"].map({m: i for i, m in enumerate(MODEL_ORDER)})
per_seed_macro = per_seed_macro.sort_values(["sort_k", "seed"]).drop(columns="sort_k").reset_index(drop=True)
per_seed_macro.to_csv(OUT_DIR / "six_model_per_seed_event_macro.csv", index=False)
print("\\n=== PER-SEED EVENT-MACRO SUMMARY (ALL 43 EVENTS): LOCKED τ* vs FIXED 0.50 ===")
display(per_seed_macro[["model", "seed", "tau_star", "pr_auc", "dice_star", "dice_050", "dice_delta_star_minus_050", "precision_star", "recall_star", "fp_rate_star"]].round(4))
"""))

    # ── 3. Paired Event-Level Statistical Comparisons ────────────────────────
    cells.append(md("## 3. Paired Event-Level Statistical Comparisons (Wilcoxon + 10,000-Draw Event Bootstrap + Holm)"))
    cells.append(code("""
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

# Prioritized 5-contrast primary family (exact specification)
PRIMARY_CONTRASTS = [
    ("A3 - A6", "A3: Terrain FiLM", "A6: Cap-Matched", "Terrain FiLM vs capacity-matched Siamese"),
    ("A3 - A1", "A3: Terrain FiLM", "A1: Siamese",     "Terrain FiLM vs original Siamese"),
    ("A3 - A5", "A3: Terrain FiLM", "A5: WST-MTUNet",  "FiLM-only vs full terrain+watershed"),
    ("A6 - A1", "A6: Cap-Matched",  "A1: Siamese",     "Pure capacity effect (spectral-only)"),
    ("A3 - A7", "A3: Terrain FiLM", "A7: A5-Lite",     "FiLM-only vs A5-Lite"),
]
SUPP_CONTRASTS = [
    ("A5 - A6",      "A5: WST-MTUNet",   "A6: Cap-Matched", "Full WST-MTUNet vs capacity-matched Siamese"),
    ("A5 - A1",      "A5: WST-MTUNet",   "A1: Siamese",     "Full WST-MTUNet vs original Siamese"),
    ("A7 - A5",      "A7: A5-Lite",      "A5: WST-MTUNet",  "A5-Lite vs full WST-MTUNet"),
    ("A7 - A6",      "A7: A5-Lite",      "A6: Cap-Matched", "A5-Lite vs capacity-matched Siamese"),
    ("A7 - A1",      "A7: A5-Lite",      "A1: Siamese",     "A5-Lite vs original Siamese"),
    ("A5 - A7",      "A5: WST-MTUNet",   "A7: A5-Lite",     "Full WST-MTUNet vs A5-Lite"),
    ("A3 - MTU-Net", "A3: Terrain FiLM", "MTU-Net",         "Terrain FiLM vs MTU-Net baseline"),
    ("A5 - MTU-Net", "A5: WST-MTUNet",   "MTU-Net",         "Full WST-MTUNet vs MTU-Net baseline"),
]

# Event-level seed-averaged matrix
stat_rows = []
for cname, sub_df in COHORTS:
    ev_mean = sub_df.groupby(["model", "event_id"], as_index=False)[["pr_auc", "dice_star", "iou_star", "dice_050"]].mean()
    for fam_name, clist in [("primary", PRIMARY_CONTRASTS), ("supplementary", SUPP_CONTRASTS)]:
        for metric in ("pr_auc", "dice_star", "iou_star", "dice_050"):
            fam_rows, pvals = [], []
            for label, lhs, rhs, desc in clist:
                ml = ev_mean[ev_mean["model"] == lhs].set_index("event_id")[metric]
                mr = ev_mean[ev_mean["model"] == rhs].set_index("event_id")[metric]
                common = sorted(set(ml.index) & set(mr.index))
                diffs = np.array([float(ml[e] - mr[e]) for e in common], dtype=np.float64)
                res = paired_bootstrap_wilcoxon(diffs)
                row = {"cohort": cname, "family": fam_name, "contrast": label, "description": desc, "metric": metric, **res}
                fam_rows.append(row)
                pvals.append(res["p_raw"])
            for row, pa in zip(fam_rows, holm_adjust(pvals)):
                row["p_holm"] = pa
                row["significant_holm_005"] = bool(pa < 0.05)
            stat_rows.extend(fam_rows)

stat_df = pd.DataFrame(stat_rows)
stat_df.to_csv(OUT_DIR / "paired_statistical_comparison.csv", index=False)

for cname in ("ALL_43_nonzero", "60m_cross_resolution", "20m_native_matched"):
    print(f"\\n=== PRIMARY 5 CONTRASTS — {cname} (PR-AUC & Dice @τ*, Holm within 5 contrasts) ===")
    display(stat_df[(stat_df["cohort"] == cname) & (stat_df["family"] == "primary") & (stat_df["metric"].isin(["pr_auc", "dice_star"]))][
        ["contrast", "metric", "n", "mean_diff", "median_diff", "ci_lo", "ci_hi", "p_raw", "p_holm", "r_rb", "w", "l", "t", "significant_holm_005"]
    ].round(4))

print("\\n=== SUPPLEMENTARY CONTRASTS — ALL_43_nonzero (PR-AUC & Dice @τ*, Holm within 8 supp. contrasts) ===")
display(stat_df[(stat_df["cohort"] == "ALL_43_nonzero") & (stat_df["family"] == "supplementary") & (stat_df["metric"].isin(["pr_auc", "dice_star"]))][
    ["contrast", "metric", "n", "mean_diff", "ci_lo", "ci_hi", "p_raw", "p_holm", "r_rb", "w", "l", "t", "significant_holm_005"]
].round(4))
"""))

    # ── 4. Five Publication-Quality Figures ──────────────────────────────────
    cells.append(md("## 4. Publication-Quality Figures (5 Figures)"))
    cells.append(code("""
plt.rcParams.update({"font.size": 9.8, "axes.titlesize": 11.2, "axes.labelsize": 9.8})

def save_show(fig, name):
    p = FIG_DIR / name
    fig.savefig(p, dpi=180, bbox_inches="tight")
    plt.close(fig)
    display(IPyImage(filename=str(p)))

# Fig 1: 6-model Macro PR-AUC and Dice (@tau* and @0.50 marker) across 20m / 60m / All 43
fig, axes = plt.subplots(1, 2, figsize=(16.0, 5.2))
c_plot = [("20m_native_matched", "20 m Native (n=6)"), ("60m_cross_resolution", "60 m Cross-Res (n=37)"), ("ALL_43_nonzero", "All Non-Zero (n=43)")]
xc = np.arange(len(c_plot)); bw = 0.13
for ax, col_m, col_s, ttl, add_050 in [
    (axes[0], "macro_pr_auc_mean", "macro_pr_auc_std", "Zero-Shot FLOGA Event-Macro PR-AUC (6 Models)", False),
    (axes[1], "macro_dice_star_mean", "macro_dice_star_std", "Zero-Shot FLOGA Event-Macro Dice (@τ* bars, ◇ = @0.50)", True),
]:
    for i, mname in enumerate(MODEL_ORDER):
        off = (i - 2.5) * bw
        vals = [comp_df.loc[(comp_df["cohort"] == c) & (comp_df["model"] == mname), col_m].iloc[0] for c, _ in c_plot]
        errs = [comp_df.loc[(comp_df["cohort"] == c) & (comp_df["model"] == mname), col_s].iloc[0] for c, _ in c_plot]
        ax.bar(xc + off, vals, yerr=errs, width=bw, capsize=2.5, color=MODEL_META[mname]["color"],
               label=f"{MODEL_META[mname]['short']} ({MODEL_META[mname]['params']/1e6:.1f}M)", edgecolor="#1e293b", lw=0.45)
        if add_050:
            v50 = [comp_df.loc[(comp_df["cohort"] == c) & (comp_df["model"] == mname), "macro_dice_050_mean"].iloc[0] for c, _ in c_plot]
            ax.scatter(xc + off, v50, marker="D", s=22, color="white", edgecolor="#0f172a", lw=0.9, zorder=5)
        for j, v in enumerate(vals):
            ax.text(xc[j] + off, v + errs[j] + 0.012, f"{v:.2f}", ha="center", va="bottom", fontsize=6.4, rotation=90)
    ax.set_xticks(xc); ax.set_xticklabels([l for _, l in c_plot]); ax.set_ylim(0, 0.72)
    ax.set_title(ttl); ax.set_ylabel("Event-Macro Score (Mean ± Seed Std)"); ax.grid(axis="y", alpha=0.3)
axes[0].legend(fontsize=7.8, ncol=2, loc="upper right")
plt.tight_layout()
save_show(fig, "01_six_model_20m_60m_all_pr_auc_dice.png")

# Fig 2: Paired Forest Plot — Primary 5 Contrasts (All 43 PR-AUC, All 43 Dice, 20m PR-AUC, 60m PR-AUC)
fig, axes = plt.subplots(2, 2, figsize=(14.5, 8.2))
panels = [
    (axes[0, 0], "ALL_43_nonzero",       "pr_auc",    "All 43 Events — Δ Event PR-AUC"),
    (axes[0, 1], "ALL_43_nonzero",       "dice_star", "All 43 Events — Δ Event Dice (@τ*)"),
    (axes[1, 0], "20m_native_matched",   "pr_auc",    "20 m Native (n=6) — Δ Event PR-AUC"),
    (axes[1, 1], "60m_cross_resolution", "pr_auc",    "60 m Cross-Res (n=37) — Δ Event PR-AUC"),
]
c_labels = [c[0] for c in PRIMARY_CONTRASTS]
yp = np.arange(len(c_labels))[::-1]
for ax, cname, metric, ttl in panels:
    sub = stat_df[(stat_df["cohort"] == cname) & (stat_df["family"] == "primary") & (stat_df["metric"] == metric)].set_index("contrast").loc[c_labels]
    ax.axvline(0.0, color="#0f172a", ls="--", lw=1.0)
    for idx_r, (lbl, row) in enumerate(sub.iterrows()):
        y = yp[idx_r]
        sig = bool(row["significant_holm_005"])
        col = "#dc2626" if sig else "#475569"
        ax.plot([row["ci_lo"], row["ci_hi"]], [y, y], color=col, lw=2.2)
        ax.scatter([row["mean_diff"]], [y], color=col, s=55, zorder=5)
        tag = f"Δ={row['mean_diff']:+.3f}, pH={row['p_holm']:.3f}{'*' if sig else ''}"
        ax.text(row["ci_hi"] + 0.008, y, tag, va="center", fontsize=7.8, color=col, fontweight="bold" if sig else "normal")
    ax.set_yticks(yp); ax.set_yticklabels(c_labels, fontweight="bold")
    xmin = min(float(sub["ci_lo"].min()), -0.05) - 0.02
    xmax = max(float(sub["ci_hi"].max()), 0.05) + 0.14
    ax.set_xlim(xmin, xmax); ax.set_title(ttl); ax.grid(axis="x", alpha=0.3)
    ax.set_xlabel("Paired Mean Difference (95% Event Bootstrap CI)")
fig.suptitle("Primary 5-Contrast Paired Forest Plot (Holm-Corrected Within Family, Red* = p_holm < 0.05)", fontsize=12, y=1.01)
plt.tight_layout()
save_show(fig, "02_paired_forest_plot_primary_contrasts.png")

# Fig 3: 6-Model Per-Event PR-AUC Heatmap (43 events) + (A3 - A6) Delta Strip
piv = obs_ext.groupby(["event_id", "resolution", "model"])["pr_auc"].mean().unstack("model")[MODEL_ORDER]
piv = piv.loc[piv.mean(axis=1).sort_values(ascending=False).index]
delta_a3_a6 = (piv["A3: Terrain FiLM"] - piv["A6: Cap-Matched"]).to_numpy()[:, None]

fig, (ax_h, ax_d) = plt.subplots(1, 2, figsize=(11.8, max(8.2, 0.25 * len(piv))), gridspec_kw={"width_ratios": [6, 1.15]}, sharey=True)
im = ax_h.imshow(piv.to_numpy(), aspect="auto", cmap="viridis", vmin=0.0, vmax=1.0)
ax_h.set_xticks(range(len(MODEL_ORDER)))
ax_h.set_xticklabels([MODEL_META[m]["short"] for m in MODEL_ORDER], fontweight="bold")
ax_h.set_yticks(range(len(piv)))
ax_h.set_yticklabels([f"{e} ({r})" for e, r in piv.index], fontsize=7.0)
plt.colorbar(im, ax=ax_h, shrink=0.55, pad=0.02, label="3-Seed Mean Event PR-AUC")
ax_h.set_title("Zero-Shot FLOGA Per-Event PR-AUC (43 Events × 6 Models)")

lim_d = max(0.35, float(np.abs(delta_a3_a6).max()))
im_d = ax_d.imshow(delta_a3_a6, aspect="auto", cmap="RdBu", vmin=-lim_d, vmax=lim_d)
ax_d.set_xticks([0]); ax_d.set_xticklabels(["A3−A6"], fontweight="bold")
plt.colorbar(im_d, ax=ax_d, shrink=0.55, pad=0.08, label="PR-AUC Δ (FiLM−Cap)")
ax_d.set_title("FiLM Δ")
plt.tight_layout()
save_show(fig, "03_six_model_per_event_pr_auc_heatmap.png")

# Fig 4: Visual Prediction Overlays Matching NB29's Exact 4 Tiles (Seed 42: Pre | Post | GT | A1 | A3 | A5 | A6 | A7)
vis29 = np.load(NB29_DIR / "vis_cache.npz", allow_pickle=True)
vis30 = np.load(OUT_DIR / "vis_cache_a3_a6.npz", allow_pickle=True)

def stretch_rgb(arr):
    rgb = np.stack([arr[2], arr[1], arr[0]], axis=-1)
    lo, hi = np.percentile(rgb[rgb > 0], [2, 98]) if (rgb > 0).any() else (0.0, 0.3)
    return np.clip((rgb - lo) / max(hi - lo, 1e-6), 0.0, 1.0)

cmap_ov = ListedColormap(["#000000", "#16a34a", "#dc2626", "#2563eb"])  # 0=TN, 1=TP, 2=FP, 3=FN
tiles_4 = []
for res in ("20m", "60m"):
    cnt = int(vis29[f"{res}_count"][0])
    for k in range(cnt):
        pfx = f"{res}_{k}"
        eid_v, pos_s = str(vis29[f"{pfx}_meta"][0]), int(vis29[f"{pfx}_meta"][1])
        safe = eid_v.replace("/", "_")
        assert f"{safe}_p_a3" in vis30.files and f"{safe}_p_a6" in vis30.files, f"Missing {safe} in vis_cache_a3_a6.npz!"
        tiles_4.append((
            res, eid_v, pos_s,
            vis29[f"{pfx}_pre"].astype(np.float32),
            vis29[f"{pfx}_post"].astype(np.float32),
            vis29[f"{pfx}_vm"].astype(bool),
            vis29[f"{pfx}_gt"].astype(np.uint8),
            {
                "A1": (vis29[f"{pfx}_p_A1"].astype(np.float32), 0.75),
                "A3": (vis30[f"{safe}_p_a3"].astype(np.float32), 0.10),
                "A5": (vis29[f"{pfx}_p_A5"].astype(np.float32), 0.45),
                "A6": (vis30[f"{safe}_p_a6"].astype(np.float32), 0.70),
                "A7": (vis29[f"{pfx}_p_A7"].astype(np.float32), 0.30),
            },
        ))

fig, axes = plt.subplots(len(tiles_4), 8, figsize=(24.0, 3.15 * len(tiles_4)))
for ri, (res, eid_v, pos_s, pre_r, post_r, vm, gt, preds) in enumerate(tiles_4):
    axes[ri, 0].imshow(stretch_rgb(pre_r)); axes[ri, 0].set_title(f"{eid_v} ({res})\\nPre-Fire RGB", fontsize=8.5)
    axes[ri, 1].imshow(stretch_rgb(post_r)); axes[ri, 1].set_title(f"Post-Fire RGB", fontsize=8.5)
    axes[ri, 2].imshow(np.where(vm, gt, np.nan), cmap="Reds", vmin=0, vmax=1); axes[ri, 2].set_title(f"GT ({pos_s:,} px)", fontsize=8.5)
    for ci, key in enumerate(["A1", "A3", "A5", "A6", "A7"]):
        pr, tau_s = preds[key]
        pb = (pr >= tau_s) & vm
        ov = np.zeros_like(gt, dtype=np.uint8)
        ov[pb & (gt == 1)] = 1
        ov[pb & (gt == 0)] = 2
        ov[(~pb) & (gt == 1) & vm] = 3
        tp_i = int((ov == 1).sum()); fp_i = int((ov == 2).sum()); fn_i = int((ov == 3).sum())
        d_i = (2 * tp_i) / max(2 * tp_i + fp_i + fn_i, 1)
        axes[ri, 3 + ci].imshow(ov, cmap=cmap_ov, vmin=0, vmax=3)
        axes[ri, 3 + ci].set_title(f"{key} S42 (τ*={tau_s:.2f})\\nDice={d_i:.3f}", fontsize=8.5)
    for ax in axes[ri]: ax.axis("off")
fig.suptitle("Matching NB29 Fire-Rich Tiles — Seed 42 Overlays (Black=TN, Green=TP, Red=FP, Blue=FN)", fontsize=12, y=1.005)
plt.tight_layout()
save_show(fig, "04_visual_predictions_six_models_seed42.png")

# Fig 5: Threshold Sensitivity (locked τ* vs fixed 0.50) & Capacity vs External PR-AUC
fig, axes = plt.subplots(1, 2, figsize=(14.5, 4.9))
# (a) Per-seed Dice @tau* vs @0.50
x_m = np.arange(len(MODEL_ORDER))
for i, mname in enumerate(MODEL_ORDER):
    sub = per_seed_macro[per_seed_macro["model"] == mname]
    for j, (_, r) in enumerate(sub.iterrows()):
        ox = (j - 1) * 0.22
        axes[0].scatter([i + ox], [r["dice_star"]], color=MODEL_META[mname]["color"], s=48, zorder=5,
                        label="Locked τ*" if (i == 0 and j == 0) else None)
        axes[0].scatter([i + ox], [r["dice_050"]], marker="D", facecolor="white", edgecolor=MODEL_META[mname]["color"], s=34, lw=1.2, zorder=4,
                        label="Fixed τ=0.50" if (i == 0 and j == 0) else None)
        axes[0].plot([i + ox, i + ox], [r["dice_star"], r["dice_050"]], color=MODEL_META[mname]["color"], lw=1.0, alpha=0.6)
axes[0].set_xticks(x_m); axes[0].set_xticklabels([MODEL_META[m]["short"] for m in MODEL_ORDER], fontweight="bold")
axes[0].set_ylabel("All-43 Event-Macro Dice"); axes[0].set_title("(a) Per-Seed Sensitivity: Locked CaBuAr τ* vs Fixed τ=0.50")
axes[0].grid(axis="y", alpha=0.3); axes[0].legend(fontsize=8.2)

# (b) Params (M) vs All-43 Event-Macro PR-AUC (color-coded by conditioning)
for mname in MODEL_ORDER:
    meta = MODEL_META[mname]
    r = comp_df[(comp_df["cohort"] == "ALL_43_nonzero") & (comp_df["model"] == mname)].iloc[0]
    mk = "^" if (meta["terrain"] and meta["watershed"]) else ("s" if meta["terrain"] else "o")
    axes[1].errorbar([meta["params"] / 1e6], [r["macro_pr_auc_mean"]], yerr=[r["macro_pr_auc_std"]],
                     fmt=mk, ms=10, color=meta["color"], capsize=4, lw=1.5)
    ann_offsets = {
        "MTU-Net": (6, -12),
        "A1: Siamese": (6, 6),
        "A3: Terrain FiLM": (-58, 12),
        "A5: WST-MTUNet": (6, 12),
        "A6: Cap-Matched": (7, -6),
        "A7: A5-Lite": (7, 6),
    }
    axes[1].annotate(f"{meta['short']} ({r['macro_pr_auc_mean']:.3f})", (meta["params"]/1e6, r["macro_pr_auc_mean"]),
                     xytext=ann_offsets[mname], textcoords="offset points", fontsize=8.3, fontweight="bold")
axes[1].set_xlabel("Trainable Parameters (Millions)"); axes[1].set_ylabel("All-43 Event-Macro PR-AUC (Mean ± Seed Std)")
axes[1].set_title("(b) Capacity vs Zero-Shot FLOGA PR-AUC (● Spec | ■ +FiLM | ▲ +FiLM+WS)")
axes[1].set_xlim(6.8, 17.2); axes[1].set_ylim(0.05, 0.50); axes[1].grid(alpha=0.3)
plt.tight_layout()
save_show(fig, "05_threshold_sensitivity_and_capacity_vs_prauc.png")
"""))

    # ── 5. Dynamic IEEE-Ready Report & 8-Manifest Hash Verification ──────────
    cells.append(md("## 5. Generate IEEE-Ready External Generalization Report & Verify All 8 Immutable Manifests"))
    cells.append(code("""
def get_sum(cohort, model, col):
    return float(comp_df.loc[(comp_df["cohort"] == cohort) & (comp_df["model"] == model), col].iloc[0])

def get_stat(cohort, fam, contrast, metric):
    return stat_df.loc[(stat_df["cohort"] == cohort) & (stat_df["family"] == fam) & (stat_df["contrast"] == contrast) & (stat_df["metric"] == metric)].iloc[0]

def fmt_stat_line(r):
    sig = "**SIG***" if r["significant_holm_005"] else "NS"
    return (f"`{r['contrast']}` ({r['metric']}): `Δ={r['mean_diff']:+.4f}` "
            f"(`95% CI [{r['ci_lo']:+.4f}, {r['ci_hi']:+.4f}]`), "
            f"`p_raw={r['p_raw']:.4f}`, `p_holm={r['p_holm']:.4f}` ({sig}), "
            f"`r_rb={r['r_rb']:+.3f}`, `W/L/T={int(r['w'])}/{int(r['l'])}/{int(r['t'])}`")

def make_md_table(cohort, title):
    lines = [
        title, "",
        "| Model | Params | Macro PR-AUC (`95% CI`) | Macro Dice `@τ*` (`95% CI`) | Macro IoU `@τ*` | Macro Prec `@τ*` | Macro Rec `@τ*` | Macro Dice `@0.50` |",
        "|---|---:|---|---|---:|---:|---:|---:|",
    ]
    sub = comp_df[comp_df["cohort"] == cohort]
    for _, r in sub.iterrows():
        lines.append(
            f"| **{r['model']}** | `{int(r['params']):,}` "
            f"| `{r['macro_pr_auc_mean']:.4f} ± {r['macro_pr_auc_std']:.4f}` (`[{r['pr_auc_boot_lo']:.3f}, {r['pr_auc_boot_hi']:.3f}]`) "
            f"| `{r['macro_dice_star_mean']:.4f} ± {r['macro_dice_star_std']:.4f}` (`[{r['dice_star_boot_lo']:.3f}, {r['dice_star_boot_hi']:.3f}]`) "
            f"| `{r['macro_iou_star_mean']:.4f}` | `{r['macro_prec_star_mean']:.4f}` | `{r['macro_rec_star_mean']:.4f}` | `{r['macro_dice_050_mean']:.4f}` |"
        )
    lines.append("")
    return lines

# Build data-driven evidence summary for recommendation (never fabricate!)
s_a3_a6_ap = get_stat("ALL_43_nonzero", "primary", "A3 - A6", "pr_auc")
s_a3_a6_d  = get_stat("ALL_43_nonzero", "primary", "A3 - A6", "dice_star")
s_a3_a1_ap = get_stat("ALL_43_nonzero", "primary", "A3 - A1", "pr_auc")
s_a3_a1_d  = get_stat("ALL_43_nonzero", "primary", "A3 - A1", "dice_star")
s_a3_a5_ap = get_stat("ALL_43_nonzero", "primary", "A3 - A5", "pr_auc")
s_a3_a5_d  = get_stat("ALL_43_nonzero", "primary", "A3 - A5", "dice_star")
s_a6_a1_ap = get_stat("ALL_43_nonzero", "primary", "A6 - A1", "pr_auc")
s_a6_a1_d  = get_stat("ALL_43_nonzero", "primary", "A6 - A1", "dice_star")
s_a3_a7_ap = get_stat("ALL_43_nonzero", "primary", "A3 - A7", "pr_auc")
s_a3_a7_d  = get_stat("ALL_43_nonzero", "primary", "A3 - A7", "dice_star")
s_a5_a6_ap = get_stat("ALL_43_nonzero", "supplementary", "A5 - A6", "pr_auc")
s_a5_a6_d  = get_stat("ALL_43_nonzero", "supplementary", "A5 - A6", "dice_star")
s_a5_a7_ap = get_stat("ALL_43_nonzero", "supplementary", "A5 - A7", "pr_auc")
s_a5_a7_d  = get_stat("ALL_43_nonzero", "supplementary", "A5 - A7", "dice_star")
s_a5_a1_ap = get_stat("ALL_43_nonzero", "supplementary", "A5 - A1", "pr_auc")
s_a5_a1_d  = get_stat("ALL_43_nonzero", "supplementary", "A5 - A1", "dice_star")
s_a7_a6_ap = get_stat("ALL_43_nonzero", "supplementary", "A7 - A6", "pr_auc")
s_a7_a6_d  = get_stat("ALL_43_nonzero", "supplementary", "A7 - A6", "dice_star")

# A3/A6 pooled pixel summary rows
p_lines = [
    "### D. Pooled Pixel-Level Metrics — A3 & A6 Only (Exact Saved `TP/FP/TN/FN`)",
    "> Note: Notebook 29's `external_per_event_metrics.csv` did not persist raw `tp/fp/tn/fn`, so pooled pixel metrics are reported strictly for **A3** and **A6** here. Cross-model comparisons use event-macro metrics (Sections 2A–2C).",
    "",
    "| Cohort | Model | Pooled Dice `@τ*` | Pooled IoU `@τ*` | Pooled Prec `@τ*` | Pooled Rec `@τ*` | Pooled FP Rate `@τ*` | Pooled Dice `@0.50` |",
    "|---|---|---:|---:|---:|---:|---:|---:|",
]
for cname in ("20m_native_matched", "60m_cross_resolution", "ALL_43_nonzero"):
    for mname in ("A3: Terrain FiLM", "A6: Cap-Matched"):
        ps = pooled_seed_df[(pooled_seed_df["cohort"] == cname) & (pooled_seed_df["model"] == mname)]
        p_lines.append(
            f"| `{cname}` | **{mname}** "
            f"| `{ps['pooled_dice_star'].mean():.4f} ± {ps['pooled_dice_star'].std(ddof=1):.4f}` "
            f"| `{ps['pooled_iou_star'].mean():.4f} ± {ps['pooled_iou_star'].std(ddof=1):.4f}` "
            f"| `{ps['pooled_prec_star'].mean():.4f}` | `{ps['pooled_rec_star'].mean():.4f}` "
            f"| `{ps['pooled_fpr_star'].mean():.5f}` | `{ps['pooled_dice_050'].mean():.4f}` |"
        )
p_lines.append("")

# Dynamic best-model identification on All 43 & 20 m (purely factual ranking)
sub_all = comp_df[comp_df["cohort"] == "ALL_43_nonzero"].sort_values("macro_pr_auc_mean", ascending=False)
top1_all = sub_all.iloc[0]
top2_all = sub_all.iloc[1]
sub_20 = comp_df[comp_df["cohort"] == "20m_native_matched"].sort_values("macro_pr_auc_mean", ascending=False)
top1_20 = sub_20.iloc[0]

rep = [
    "# PyroTerra V2.9 — A3 & A6 Zero-Shot External Geographic Generalization Report (Notebook 30)",
    "",
    "> **Study Scope:** Extends Notebook 29 (`CaBuAr California → FLOGA V2 Greece/Aegean`, `0` bbox overlap, `IoU = 0.000000`) by evaluating frozen checkpoints for **A3 (`SiameseTerrainFiLMUNet`, `14.32M`)** and **A6 (`SiameseCapacityMatchedUNet`, `14.52M`)** under the **exact same protocol**. Zero retraining, zero fine-tuning, zero external normalization, zero threshold tuning, zero CaBuAr or FLOGA locked-test access.",
    "",
    "## 1. Provenance & Protocol Parity",
    f"- **Evaluated events:** `44` non-test FLOGA V2 events (`43` non-zero burned: **`6 × 20 m`** native-resolution matched + **`37 × 60 m`** cross-resolution). Zero-burned event excluded from macro averages: `{zero_pos_evs}`.",
    "- **Locked-test protection:** FLOGA test events (`2019/637342_48`, `2021/887929_754`) and CaBuAr `66`-sample test set were **never accessed**.",
    "- **Checkpoint SHA-256 verification:** All `6` A3/A6 checkpoints verified bit-identical against `reference_manifest_A3.json` and `reference_manifest_A6.json` (`checkpoint_hash_manifest.json`).",
    "- **Locked CaBuAr thresholds `τ*` (42 / 123 / 2024):** `MTU-Net (0.45, 0.50, 0.60)`, `A1 (0.75, 0.60, 0.60)`, `A3 (0.10, 0.20, 0.40)`, `A5 (0.45, 0.40, 0.80)`, `A6 (0.70, 0.75, 0.75)`, `A7 (0.30, 0.70, 0.75)`.",
    "- **Normalization:** Frozen CaBuAr train-only spectral & terrain stats verbatim (zero FLOGA stats computed). Bands loaded strictly by header name (`CANONICAL_S2_9`).",
    "",
    "## 2. Consolidated Six-Model Zero-Shot External Results",
    "",
]
rep.extend(make_md_table("20m_native_matched", "### A. Native `20 m` Resolution Matched (`n = 6` events — isolates cross-region + radiometric shift)"))
rep.extend(make_md_table("60m_cross_resolution", "### B. Cross-Resolution `60 m` (`n = 37` non-zero events — adds `3×` spatial coarsening)"))
rep.extend(make_md_table("ALL_43_nonzero", "### C. All Non-Zero Non-Test FLOGA Events Combined (`n = 43`)"))
rep.extend(p_lines)

rep.extend([
    "## 3. Prioritized Paired Event-Level Statistical Comparisons (`ALL_43_nonzero`, Holm Within 5-Contrast Primary Family)",
    "",
    "### Primary 5-Contrast Family",
    f"1. {fmt_stat_line(s_a3_a6_ap)} | {fmt_stat_line(s_a3_a6_d)}",
    f"2. {fmt_stat_line(s_a3_a1_ap)} | {fmt_stat_line(s_a3_a1_d)}",
    f"3. {fmt_stat_line(s_a3_a5_ap)} | {fmt_stat_line(s_a3_a5_d)}",
    f"4. {fmt_stat_line(s_a6_a1_ap)} | {fmt_stat_line(s_a6_a1_d)}",
    f"5. {fmt_stat_line(s_a3_a7_ap)} | {fmt_stat_line(s_a3_a7_d)}",
    "",
    "### Supplementary Contrasts (Separately Holm-Adjusted Within 8 Contrasts)",
    f"- {fmt_stat_line(s_a5_a6_ap)} | {fmt_stat_line(s_a5_a6_d)}",
    f"- {fmt_stat_line(s_a5_a1_ap)} | {fmt_stat_line(s_a5_a1_d)}",
    f"- {fmt_stat_line(s_a5_a7_ap)} | {fmt_stat_line(s_a5_a7_d)}",
    f"- {fmt_stat_line(s_a7_a6_ap)} | {fmt_stat_line(s_a7_a6_d)}",
    "",
    "*(Full cohort-by-metric tables for `ALL_43_nonzero`, `60m_cross_resolution`, and `20m_native_matched` saved in `paired_statistical_comparison.csv`.)*",
    "",
    "## 4. Direct Answers to the Six Scientific Questions",
    f"1. **Does terrain FiLM beat capacity-matched spectral-only (`A3 vs A6`)?** On `All 43`, PR-AUC `Δ = {s_a3_a6_ap['mean_diff']:+.4f}` (`p_holm = {s_a3_a6_ap['p_holm']:.4f}`, `W/L/T = {int(s_a3_a6_ap['w'])}/{int(s_a3_a6_ap['l'])}/{int(s_a3_a6_ap['t'])}`), Dice `@τ*` `Δ = {s_a3_a6_d['mean_diff']:+.4f}` (`p_holm = {s_a3_a6_d['p_holm']:.4f}`). Compare `@0.50` in `six_model_per_seed_event_macro.csv` because `A3`'s locked `τ*` (`0.10–0.40`) is far below `A6`'s (`0.70–0.75`).",
    f"2. **Is capacity (`8.9M → 14.5M`) responsible for OOD gains (`A6 vs A1`)?** On `All 43`, `A6 - A1` PR-AUC `Δ = {s_a6_a1_ap['mean_diff']:+.4f}` (`p_holm = {s_a6_a1_ap['p_holm']:.4f}`), Dice `@τ*` `Δ = {s_a6_a1_d['mean_diff']:+.4f}` (`p_holm = {s_a6_a1_d['p_holm']:.4f}`).",
    f"3. **Does watershed + full conditioning add beyond FiLM alone (`A5 vs A3`)?** On `All 43`, `A3 - A5` PR-AUC `Δ = {s_a3_a5_ap['mean_diff']:+.4f}` (`p_holm = {s_a3_a5_ap['p_holm']:.4f}`), Dice `@τ*` `Δ = {s_a3_a5_d['mean_diff']:+.4f}` (`p_holm = {s_a3_a5_d['p_holm']:.4f}`).",
    f"4. **How does unbounded FiLM-only (`A3`) compare to bounded/compact `A5-Lite` (`A7`)?** On `All 43`, `A3 - A7` PR-AUC `Δ = {s_a3_a7_ap['mean_diff']:+.4f}` (`p_holm = {s_a3_a7_ap['p_holm']:.4f}`), Dice `@τ*` `Δ = {s_a3_a7_d['mean_diff']:+.4f}` (`p_holm = {s_a3_a7_d['p_holm']:.4f}`).",
    f"5. **Highest descriptive external ranker:** On `All 43`, **{top1_all['model']}** (`PR-AUC = {top1_all['macro_pr_auc_mean']:.4f} ± {top1_all['macro_pr_auc_std']:.4f}`, `Dice @τ* = {top1_all['macro_dice_star_mean']:.4f}`) ahead of **{top2_all['model']}** (`{top2_all['macro_pr_auc_mean']:.4f} ± {top2_all['macro_pr_auc_std']:.4f}`). On native `20 m (n=6)`, **{top1_20['model']}** leads descriptively (`PR-AUC = {top1_20['macro_pr_auc_mean']:.4f}`).",
    "6. **Key Limitations:** (a) Small native `20 m` sample (`n = 6` → wide CIs, low statistical power); (b) severe radiometric shift (`FLOGA` `+1.08σ..+1.80σ` brighter under frozen CaBuAr stats); (c) `A3` exhibits much wider/lower locked `τ*` (`0.10, 0.20, 0.40`) than `A6` (`0.70, 0.75, 0.75`), making `@0.50` comparisons essential alongside `@τ*` and threshold-free `PR-AUC`; (d) NB29 did not persist raw `tp/fp/tn/fn`, so pooled pixel-level metrics are restricted to `A3` & `A6`; (e) single external region (Mediterranean Greece); zero validation of severity, recovery, or Indian forests (Similipal); (f) `A4` (watershed-only) and `A2` (terrain concat) were not included in this external sweep.",
    "",
    "## 5. Evidence-Based Recommendation",
    f"- **Primary descriptive ranking (`All 43`):** `{top1_all['model']}` (`PR-AUC = {top1_all['macro_pr_auc_mean']:.4f}`), `{top2_all['model']}` (`{top2_all['macro_pr_auc_mean']:.4f}`).",
    "- Interpret **paired Holm-corrected significance** together with **threshold stability (`@τ*` vs `@0.50`)** and **in-domain overfitting gaps** (`A5`: best gap `+0.1631`, γ explosion vs `A7`: best gap `+0.0961`, `10.8M` params vs `A3`: best gap `+0.1007`, `14.3M` params, `τ*=0.10–0.40`).",
    "- **Before making any final architectural lock for the manuscript:** inspect Section 3's `p_holm` outcomes carefully — **do not** claim superiority from descriptive gaps alone if Holm-corrected tests remain non-significant; evaluate `A4` (watershed-only) externally only if `A5 vs A3` shows a watershed-driven gain that cannot be explained by capacity or FiLM alone.",
])
(OUT_DIR / "a3_a6_external_generalization_report.md").write_text("\\n".join(rep) + "\\n")

# Verify ALL 8 immutable reference manifests remain bit-identical!
status = verify_all_references_a1_to_a6()
m7 = json.loads((BASE / "ablations" / "reference_manifest_A5_lite.json").read_text())
bad7 = [r for r, meta in m7["files"].items() if not (PROJECT_ROOT / r).exists() or sha256_file(PROJECT_ROOT / r) != meta["sha256"]]
status["A7_A5_lite_wst_mtunet_v2"] = f"{m7['file_count']-len(bad7)}/{m7['file_count']} files verified unchanged" if not bad7 else f"FAIL: {bad7[:5]}"
assert not bad7
print("\\n=== ALL 8 IMMUTABLE MANIFESTS (A1–A7 + V2.1–V2.7) VERIFIED UNCHANGED ===")
for k, v in status.items():
    print(f"  {k}: {v}")
print(f"\\nDONE — NB30 outputs saved to {OUT_DIR}")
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
