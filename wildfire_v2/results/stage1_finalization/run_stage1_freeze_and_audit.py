"""Standalone READ-ONLY Stage 1 Freeze & Independent Reproducibility/Statistical Audit.

Writes ONLY inside `wildfire_v2/results/stage1_finalization/`:
  - `floga_v1_freeze_manifest.json`
  - `stage1_audit_results.json`

NEVER modifies any existing source code, dataset, checkpoint, manifest, notebook, or report.
NEVER reruns model inference. NEVER accesses locked CaBuAr or FLOGA test sets.
"""

from __future__ import annotations

import hashlib
import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

V2_ROOT = Path(__file__).resolve().parents[2]
PROJECT_ROOT = V2_ROOT.parent
OUT_DIR = Path(__file__).resolve().parent
OUT_DIR.mkdir(parents=True, exist_ok=True)

MODEL_ORDER = [
    "MTU-Net",
    "A1: Siamese",
    "A3: Terrain FiLM",
    "A5: WST-MTUNet",
    "A6: Cap-Matched",
    "A7: A5-Lite",
]
SEEDS = [42, 123, 2024]
BOOT_N = 10_000
BOOT_SEED = 2026
LOCKED_FLOGA_TEST = {"2019/637342_48", "2021/887929_754"}


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _exact_wilcoxon_p(w_obs: float, n: int) -> float:
    total = 1 << n
    max_s = n * (n + 1) // 2
    dp = np.zeros(max_s + 1, dtype=np.float64)
    dp[0] = 1.0
    for r in range(1, n + 1):
        dp[r:] = dp[r:] + dp[:-r]
    return float(min(1.0, 2.0 * float(dp[: int(round(w_obs)) + 1].sum()) / total))


def indep_wilcoxon(a: np.ndarray, b: np.ndarray) -> Dict:
    d = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    d = d[np.isfinite(d)]
    wins = int(np.sum(d > 1e-12))
    losses = int(np.sum(d < -1e-12))
    ties = int(d.size) - wins - losses
    nz = d[np.abs(d) > 1e-12]
    if nz.size == 0:
        return {"n": int(d.size), "nz": 0, "stat": 0.0, "p_raw": 1.0, "r_rb": 0.0, "w": wins, "l": losses, "t": ties}
    n_nz = int(nz.size)
    abs_s = pd.Series(np.abs(nz))
    ranks = abs_s.rank(method="average").to_numpy()
    w_pos = float(np.sum(ranks[nz > 0]))
    w_neg = float(np.sum(ranks[nz < 0]))
    w_min = min(w_pos, w_neg)
    r_rb = (w_pos - w_neg) / (n_nz * (n_nz + 1) / 2.0)
    tc = abs_s.value_counts().to_numpy()
    has_ties = bool(np.any(tc > 1))
    if (not has_ties) and n_nz <= 20:
        p_raw = _exact_wilcoxon_p(w_min, n_nz)
    else:
        mu = n_nz * (n_nz + 1) / 4.0
        var = n_nz * (n_nz + 1) * (2 * n_nz + 1) / 24.0
        if has_ties:
            var -= float(np.sum(tc * (tc ** 2 - 1))) / 48.0
        z = (w_min - mu) / math.sqrt(var) if var > 0 else 0.0
        p_raw = float(min(1.0, math.erfc(abs(z) / math.sqrt(2.0)))) if var > 0 else 1.0
    return {"n": int(d.size), "nz": n_nz, "stat": float(w_min), "p_raw": p_raw, "r_rb": float(r_rb), "w": wins, "l": losses, "t": ties}


def holm(pvals: List[float]) -> List[float]:
    m = len(pvals)
    order = np.argsort(pvals)
    adj = np.empty(m, dtype=np.float64)
    run = 0.0
    for k, i in enumerate(order):
        run = max(run, (m - k) * pvals[i])
        adj[i] = min(1.0, run)
    return adj.tolist()


def boot_ci(vals: np.ndarray, rng: np.random.Generator, n_boot: int = BOOT_N) -> Tuple[float, float]:
    v = np.asarray(vals, dtype=np.float64)
    v = v[np.isfinite(v)]
    idx = rng.integers(0, v.size, size=(n_boot, v.size))
    lo, hi = np.percentile(v[idx].mean(axis=1), [2.5, 97.5])
    return (float(lo), float(hi))


def main() -> None:
    now_utc = datetime.now(timezone.utc).isoformat()
    print("[STAGE 1] Running read-only freeze verification & independent audit...", flush=True)

    # ------------------------------------------------------------------
    # TASK 1: Complete SHA-256 Freeze Verification
    # ------------------------------------------------------------------
    eval_dir = V2_ROOT / "results/floga_harmonized_v1_evaluation"
    data_dir = V2_ROOT / "data/processed/floga_harmonized_v1"

    dm = json.loads((data_dir / "dataset_manifest.json").read_text())
    hm = json.loads((eval_dir / "harmonization_manifest.json").read_text())
    ca = json.loads((eval_dir / "checkpoint_sha256_pre_post.json").read_text())
    p1 = json.loads((eval_dir / "phase1_integrity_snapshot.json").read_text())
    cfm = json.loads((V2_ROOT / "results/final_protocol/checkpoint_freeze_manifest.json").read_text())
    fep = json.loads((V2_ROOT / "results/final_protocol/final_evaluation_protocol.json").read_text())

    # Enumerate all FLOGA-Harmonized V1 code, test, data-manifest, and eval files
    frozen_files: Dict[str, Dict] = {}

    def rec_file(cat: str, p: Path, expected: str | None = None):
        rel = str(p.relative_to(PROJECT_ROOT))
        h = sha256_file(p)
        frozen_files[rel] = {
            "category": cat,
            "bytes": p.stat().st_size,
            "sha256": h,
            "expected_sha256": expected,
            "match_expected": (h == expected) if expected is not None else None,
        }
        return h

    rec_file("adapter", V2_ROOT / "preprocessing/floga_harmonized_v1.py", dm["adapter_sha256"])
    rec_file("original_adapter_reference", V2_ROOT / "preprocessing/floga_io.py")
    rec_file("unit_tests", V2_ROOT / "tests/test_floga_harmonized_v1.py")
    rec_file("dataset_manifest", data_dir / "dataset_manifest.json")
    rec_file("scene_provenance", data_dir / "scene_provenance_manifest.csv")
    for p in sorted(eval_dir.iterdir()):
        if p.is_file():
            rec_file("evaluation_artifact", p)
    for p in sorted((eval_dir / "figures").iterdir()):
        if p.is_file():
            rec_file("evaluation_figure", p)

    # Check frozen configs, protocols, NB27-NB30, prior reports
    ref_paths = [
        ("frozen_norm", V2_ROOT / "configs/cabuar_harmonized_v1_norm_stats.json"),
        ("frozen_norm", V2_ROOT / "configs/cabuar_terrain_norm_stats.json"),
        ("floga_norm_ref", V2_ROOT / "configs/floga_v2_train_norm_stats.json"),
        ("floga_norm_ref", V2_ROOT / "configs/floga_v23_terrain_norm_stats.json"),
        ("split_manifest", V2_ROOT / "data/processed/cabuar_harmonized_v1/metadata/cabuar_split_manifest.csv"),
        ("split_manifest", V2_ROOT / "results/v22_data_expansion/expanded_event_manifest.csv"),
        ("frozen_protocol", V2_ROOT / "results/final_protocol/checkpoint_freeze_manifest.json"),
        ("frozen_protocol", V2_ROOT / "results/final_protocol/preprocessing_freeze_manifest.json"),
        ("frozen_protocol", V2_ROOT / "results/final_protocol/final_evaluation_protocol.json"),
        ("prior_audit", V2_ROOT / "results/floga_radiometric_provenance_audit/radiometric_provenance_manifest.json"),
        ("prior_audit", V2_ROOT / "results/floga_upstream_lineage_verification/upstream_lineage_verification_manifest.json"),
        ("prior_eval", V2_ROOT / "results/v29_external_validation_floga/external_per_event_metrics.csv"),
        ("prior_eval", V2_ROOT / "results/v29_external_validation_floga/external_generalization_report.md"),
        ("prior_eval", V2_ROOT / "results/v29_external_validation_floga_a3_a6/a3_a6_external_per_event_metrics.csv"),
        ("prior_eval", V2_ROOT / "results/v29_external_validation_floga_a3_a6/a3_a6_external_generalization_report.md"),
        ("notebook", V2_ROOT / "notebooks/27_v29_a1_a7_statistical_comparison.ipynb"),
        ("notebook", V2_ROOT / "notebooks/28_v29_a7_architecture_contribution_diagnostic.ipynb"),
        ("notebook", V2_ROOT / "notebooks/29_v29_external_generalization_floga.ipynb"),
        ("notebook", V2_ROOT / "notebooks/30_v29_a3_a6_external_generalization.ipynb"),
    ]
    p1_hash_map = {r["path"]: r["sha256"] for r in p1["checks"] if r["sha256"] is not None}
    for cat, p in ref_paths:
        rel = str(p.relative_to(PROJECT_ROOT))
        rec_file(cat, p, p1_hash_map.get(rel))

    # Check all 18 frozen checkpoints
    cfm_map = {e["checkpoint_relative_path"]: e["sha256"] for e in cfm.get("checkpoints", [])}
    ckpt_freeze = []
    ckpt_all_ok = True
    for c in ca["checkpoints"]:
        p = PROJECT_ROOT / c["path"]
        h = sha256_file(p)
        m_pre_post = (h == c["sha256_pre"] == c["sha256_post"])
        m_p1 = (h == p1_hash_map.get(c["path"], h))
        m_cfm = (h == cfm_map[c["path"]]) if c["path"] in cfm_map else None
        ok = m_pre_post and m_p1 and (m_cfm is not False)
        if not ok:
            ckpt_all_ok = False
        ckpt_freeze.append({
            "model": c["model"],
            "role": c["role"],
            "seed": int(c["seed"]),
            "tau_star": float(c["tau_star"]),
            "best_epoch": int(c["best_epoch"]),
            "path": c["path"],
            "bytes": p.stat().st_size,
            "sha256": h,
            "matches_pre_post_audit": m_pre_post,
            "matches_phase1_snapshot": m_p1,
            "matches_checkpoint_freeze_manifest": m_cfm,
            "status": "PASS" if ok else "FAIL",
        })

    # Re-hash all 88 FLOGA non-test source GeoTIFFs
    floga_ok = 0
    floga_bad = []
    for rel, exp in dm["floga_source_geotiff_sha256"].items():
        got = sha256_file(PROJECT_ROOT / rel)
        if got == exp:
            floga_ok += 1
        else:
            floga_bad.append(rel)

    # Check CaBuAr split manifest hash vs final_evaluation_protocol.json
    fep_hashes = fep.get("source_hashes") or fep.get("artifact_hashes") or {}
    cabuar_hash_checks = {}
    for k, v in fep_hashes.items():
        if isinstance(v, dict) and "path" in v and "sha256" in v:
            p = PROJECT_ROOT / v["path"]
            if p.exists():
                cabuar_hash_checks[k] = (sha256_file(p) == v["sha256"])

    # Check duplicate source GeoTIFF SHA-256 pairs across the 44 events!
    sp_df = pd.read_csv(data_dir / "scene_provenance_manifest.csv")
    sp_df["pair_sha"] = sp_df["before_sha256"] + "|" + sp_df["after_sha256"]
    dup_groups = []
    for pair_sha, g in sp_df.groupby("pair_sha"):
        if len(g) > 1:
            dup_groups.append({
                "events": sorted(g["event_id"].astype(str).tolist()),
                "splits": g["floga_split"].astype(str).tolist(),
                "resolutions": g["resolution"].astype(str).tolist(),
                "source_pre_safe": str(g["source_pre_safe"].iloc[0]),
                "source_post_safe": str(g["source_post_safe"].iloc[0]),
                "before_sha256": str(g["before_sha256"].iloc[0]),
                "after_sha256": str(g["after_sha256"].iloc[0]),
                "distinct_burned_counts": [int(x) for x in g["valid_pos_px"].tolist()],
            })
    # Also check shared single pre or post image SHA-256
    shared_pre = []
    for h_pre, g in sp_df.groupby("before_sha256"):
        if len(g) > 1:
            shared_pre.append(sorted(g["event_id"].astype(str).tolist()))
    shared_post = []
    for h_post, g in sp_df.groupby("after_sha256"):
        if len(g) > 1:
            shared_post.append(sorted(g["event_id"].astype(str).tolist()))

    # ------------------------------------------------------------------
    # TASK 2: Independent Reproducibility & Statistical Audit
    # ------------------------------------------------------------------
    nb29 = pd.read_csv(V2_ROOT / "results/v29_external_validation_floga/external_per_event_metrics.csv")
    nb30 = pd.read_csv(V2_ROOT / "results/v29_external_validation_floga_a3_a6/a3_a6_external_per_event_metrics.csv")
    orig = pd.concat([nb29, nb30], ignore_index=True, sort=False)
    harm = pd.read_csv(eval_dir / "per_event_metrics.csv")
    smp = pd.read_csv(eval_dir / "per_sample_metrics.csv")
    saved_seed = pd.read_csv(eval_dir / "per_seed_metrics.csv")
    saved_macro = pd.read_csv(eval_dir / "event_macro_metrics.csv")
    saved_pooled = pd.read_csv(eval_dir / "pooled_metrics.csv")
    saved_paired = pd.read_csv(eval_dir / "paired_original_vs_corrected.csv")
    saved_stats = pd.read_csv(eval_dir / "paired_statistical_tests.csv")

    # A. Dataset & sample parity
    orig_evs = set(orig["event_id"].astype(str))
    harm_evs = set(harm["event_id"].astype(str))
    ev_pos_h = harm.groupby("event_id")["valid_pos_px"].first()
    ev_pos_o = orig.groupby("event_id")["valid_pos_px"].first()
    ev_val_h = harm.groupby("event_id")["valid_px"].first()
    ev_val_o = orig.groupby("event_id")["valid_px"].first()

    val_px_diffs = []
    pos_px_diffs = []
    for eid in sorted(harm_evs & orig_evs):
        dv = int(ev_val_h[eid] - ev_val_o[eid])
        dp = int(ev_pos_h[eid] - ev_pos_o[eid])
        if dv != 0:
            val_px_diffs.append({"event_id": eid, "harm_valid_px": int(ev_val_h[eid]), "orig_valid_px": int(ev_val_o[eid]), "diff": dv})
        if dp != 0:
            pos_px_diffs.append({"event_id": eid, "harm_pos_px": int(ev_pos_h[eid]), "orig_pos_px": int(ev_pos_o[eid]), "diff": dp})

    zero_evs = sorted(ev_pos_h[ev_pos_h == 0].index.tolist())
    nz_evs = sorted(ev_pos_h[ev_pos_h > 0].index.tolist())
    res_map = harm.groupby("event_id")["resolution"].first().to_dict()
    e20 = sorted([e for e in nz_evs if res_map[e] == "20m"])
    e60 = sorted([e for e in nz_evs if res_map[e] == "60m"])
    locked_leaked = sorted((orig_evs | harm_evs) & LOCKED_FLOGA_TEST)

    # Check per_sample_metrics sums == per_event_metrics
    smp_sum = smp.groupby(["event_id", "model", "seed"])[["valid_px", "valid_pos_px", "tp_star", "fp_star", "tn_star", "fn_star"]].sum().reset_index()
    ev_chk = harm[["event_id", "model", "seed", "valid_px", "valid_pos_px", "tp_star", "fp_star", "tn_star", "fn_star"]]
    m_smp_ev = pd.merge(smp_sum, ev_chk, on=["event_id", "model", "seed"], suffixes=("_smp", "_ev"))
    smp_ev_mismatch = 0
    for col in ("valid_px", "valid_pos_px", "tp_star", "fp_star", "tn_star", "fn_star"):
        smp_ev_mismatch += int((m_smp_ev[f"{col}_smp"] != m_smp_ev[f"{col}_ev"]).sum())
    dup_sample_rows = int(smp.duplicated(subset=["sample_id", "model", "seed"]).sum())
    dup_event_rows = int(harm.duplicated(subset=["event_id", "model", "seed"]).sum())

    # Check NB29/NB30 threshold & seed parity against checkpoints
    tau_mismatch = 0
    ck_tau_map = {(c["model"], int(c["seed"])): float(c["tau_star"]) for c in ckpt_freeze}
    for name, df_c in [("orig", orig), ("harm", harm)]:
        for _, r in df_c[["model", "seed", "tau_star"]].drop_duplicates().iterrows():
            if abs(float(r["tau_star"]) - ck_tau_map[(r["model"], int(r["seed"]))]) > 1e-9:
                tau_mismatch += 1

    # B. Metric recalculation from stored TP/FP/TN/FN across ALL 792 rows of per_event_metrics.csv
    max_metric_err = {"dice_star": 0.0, "iou_star": 0.0, "precision_star": 0.0, "recall_star": 0.0, "fp_rate_star": 0.0,
                      "dice_050": 0.0, "iou_050": 0.0, "precision_050": 0.0, "recall_050": 0.0}
    for _, r in harm.iterrows():
        for sfx in ("star", "050"):
            tp, fp, tn, fn = float(r[f"tp_{sfx}"]), float(r[f"fp_{sfx}"]), float(r[f"tn_{sfx}"]), float(r[f"fn_{sfx}"])
            assert int(tp + fp + tn + fn) == int(r["valid_px"])
            assert int(tp + fn) == int(r["valid_pos_px"])
            dice = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 0.0
            iou = tp / (tp + fp + fn) if (tp + fp + fn) > 0 else 0.0
            prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
            rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
            max_metric_err[f"dice_{sfx}"] = max(max_metric_err[f"dice_{sfx}"], abs(dice - float(r[f"dice_{sfx}"])))
            max_metric_err[f"iou_{sfx}"] = max(max_metric_err[f"iou_{sfx}"], abs(iou - float(r[f"iou_{sfx}"])))
            max_metric_err[f"precision_{sfx}"] = max(max_metric_err[f"precision_{sfx}"], abs(prec - float(r[f"precision_{sfx}"])))
            max_metric_err[f"recall_{sfx}"] = max(max_metric_err[f"recall_{sfx}"], abs(rec - float(r[f"recall_{sfx}"])))
            if sfx == "star":
                fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
                max_metric_err["fp_rate_star"] = max(max_metric_err["fp_rate_star"], abs(fpr - float(r["fp_rate_star"])))

    # Independently check event_macro_metrics.csv vs groupby per_event_metrics.csv
    nz_h = harm[harm["event_id"].isin(nz_evs)]
    nz_o = orig[orig["event_id"].isin(nz_evs)]
    cohorts = {"ALL_43_nonzero": nz_evs, "20m_native_matched": e20, "60m_cross_resolution": e60}
    max_macro_err = 0.0
    max_seed_err = 0.0
    for cond, df_s in [("original_unharmonized", nz_o), ("floga_harmonized_v1", nz_h)]:
        for cname, eids in cohorts.items():
            sub_c = df_s[df_s["event_id"].isin(eids)]
            for m in MODEL_ORDER:
                sm_vals = []
                for s in SEEDS:
                    sub = sub_c[(sub_c["model"] == m) & (sub_c["seed"] == s)]
                    row_sv = saved_seed[(saved_seed["condition"] == cond) & (saved_seed["cohort"] == cname) & (saved_seed["model"] == m) & (saved_seed["seed"] == s)].iloc[0]
                    for col_ev, col_sv in [("pr_auc", "macro_pr_auc"), ("dice_star", "macro_dice_star"), ("iou_star", "macro_iou_star"), ("dice_050", "macro_dice_050")]:
                        max_seed_err = max(max_seed_err, abs(float(sub[col_ev].mean()) - float(row_sv[col_sv])))
                    sm_vals.append(float(sub["pr_auc"].mean()))
                row_mv = saved_macro[(saved_macro["condition"] == cond) & (saved_macro["cohort"] == cname) & (saved_macro["model"] == m)].iloc[0]
                max_macro_err = max(max_macro_err, abs(float(np.mean(sm_vals)) - float(row_mv["pr_auc_mean"])))
                max_macro_err = max(max_macro_err, abs(float(np.std(sm_vals, ddof=1)) - float(row_mv["pr_auc_std"])))

    # Independently check pooled_metrics.csv
    max_pooled_err = 0.0
    for _, r in saved_pooled.iterrows():
        df_s = nz_h if r["condition"] == "floga_harmonized_v1" else nz_o
        sub_c = df_s[(df_s["event_id"].isin(cohorts[r["cohort"]])) & (df_s["model"] == r["model"])]
        d_s, i_s, p_s, rc_s, fpr_s, d5_s = [], [], [], [], [], []
        for s in SEEDS:
            sub = sub_c[sub_c["seed"] == s]
            tp, fp, tn, fn = float(sub["tp_star"].sum()), float(sub["fp_star"].sum()), float(sub["tn_star"].sum()), float(sub["fn_star"].sum())
            tp5, fp5, fn5 = float(sub["tp_050"].sum()), float(sub["fp_050"].sum()), float(sub["fn_050"].sum())
            d_s.append(2 * tp / (2 * tp + fp + fn))
            i_s.append(tp / (tp + fp + fn))
            p_s.append(tp / (tp + fp))
            rc_s.append(tp / (tp + fn))
            fpr_s.append(fp / (fp + tn))
            d5_s.append(2 * tp5 / (2 * tp5 + fp5 + fn5))
        max_pooled_err = max(
            max_pooled_err,
            abs(float(np.mean(d_s)) - float(r["pooled_dice_star_mean"])),
            abs(float(np.mean(i_s)) - float(r["pooled_iou_star_mean"])),
            abs(float(np.mean(p_s)) - float(r["pooled_precision_star_mean"])),
            abs(float(np.mean(rc_s)) - float(r["pooled_recall_star_mean"])),
            abs(float(np.mean(fpr_s)) - float(r["pooled_fp_rate_star_mean"])),
            abs(float(np.mean(d5_s)) - float(r["pooled_dice_050_mean"])),
        )

    # C. Independent statistical recalculation (Wilcoxon, Holm, r_rb, W/L/T, delta means, boot CIs)
    merged = pd.merge(
        nz_h,
        nz_o[["event_id", "model", "seed", "pr_auc", "dice_star", "iou_star", "precision_star", "recall_star", "dice_050", "iou_050"]],
        on=["event_id", "model", "seed"],
        suffixes=("_harm", "_orig"),
    )
    rng = np.random.default_rng(BOOT_SEED)
    max_stat_err = {"mean_delta": 0.0, "wilcoxon_stat": 0.0, "p_raw": 0.0, "p_holm": 0.0, "r_rb": 0.0}
    wlt_mismatches = 0
    ci_check_max_diff = 0.0
    for cname, eids in cohorts.items():
        sub_c = merged[merged["event_id"].isin(eids)]
        for m in MODEL_ORDER:
            sub_m = sub_c[sub_c["model"] == m]
            ev_h = sub_m.groupby("event_id")[["pr_auc_harm", "dice_star_harm", "iou_star_harm"]].mean().sort_index()
            ev_o = sub_m.groupby("event_id")[["pr_auc_orig", "dice_star_orig", "iou_star_orig"]].mean().sort_index()
            recs = []
            for k in ("pr_auc", "dice_star", "iou_star"):
                ws = indep_wilcoxon(ev_h[f"{k}_harm"].to_numpy(), ev_o[f"{k}_orig"].to_numpy())
                lo, hi = boot_ci(ev_h[f"{k}_harm"].to_numpy() - ev_o[f"{k}_orig"].to_numpy(), rng)
                recs.append((k, ws, float((ev_h[f"{k}_harm"] - ev_o[f"{k}_orig"]).mean()), lo, hi))
            p_adjs = holm([r[1]["p_raw"] for r in recs])
            for (k, ws, md, lo, hi), pa in zip(recs, p_adjs):
                sr = saved_stats[(saved_stats["comparison_type"] == "harmonized_vs_original") & (saved_stats["cohort"] == cname) & (saved_stats["contrast"] == f"{m}: HARM - ORIG") & (saved_stats["metric"] == k)].iloc[0]
                max_stat_err["mean_delta"] = max(max_stat_err["mean_delta"], abs(md - float(sr["mean_delta"])))
                max_stat_err["wilcoxon_stat"] = max(max_stat_err["wilcoxon_stat"], abs(ws["stat"] - float(sr["wilcoxon_stat"])))
                max_stat_err["p_raw"] = max(max_stat_err["p_raw"], abs(ws["p_raw"] - float(sr["p_raw"])))
                max_stat_err["p_holm"] = max(max_stat_err["p_holm"], abs(pa - float(sr["p_holm"])))
                max_stat_err["r_rb"] = max(max_stat_err["r_rb"], abs(ws["r_rb"] - float(sr["r_rb"])))
                if (ws["w"], ws["l"], ws["t"]) != (int(sr["wins"]), int(sr["losses"]), int(sr["ties"])):
                    wlt_mismatches += 1
                # Compare Monte Carlo boot CI (different RNG draw order -> small MC tol expected)
                ci_check_max_diff = max(ci_check_max_diff, abs(lo - float(sr["ci95_lo"])), abs(hi - float(sr["ci95_hi"])))

    # Sensitivity check: Deduplicate shared-scene-tile event pairs (keep 1 representative per unique pair_sha)
    seen_sha = set()
    unique_scene_eids = []
    for _, r in sp_df.sort_values("event_id").iterrows():
        eid = str(r["event_id"])
        if eid not in nz_evs:
            continue
        ps = str(r["before_sha256"]) + "|" + str(r["after_sha256"])
        if ps not in seen_sha:
            seen_sha.add(ps)
            unique_scene_eids.append(eid)

    dedup_sensitivity = []
    sub_d = merged[merged["event_id"].isin(unique_scene_eids)]
    for m in MODEL_ORDER:
        sub_m = sub_d[sub_d["model"] == m]
        eh = sub_m.groupby("event_id")[["pr_auc_harm", "dice_star_harm"]].mean().sort_index()
        eo = sub_m.groupby("event_id")[["pr_auc_orig", "dice_star_orig"]].mean().sort_index()
        w_ap = indep_wilcoxon(eh["pr_auc_harm"].to_numpy(), eo["pr_auc_orig"].to_numpy())
        w_dc = indep_wilcoxon(eh["dice_star_harm"].to_numpy(), eo["dice_star_orig"].to_numpy())
        dedup_sensitivity.append({
            "model": m,
            "n_unique_scene_pairs": len(unique_scene_eids),
            "harm_pr_auc_mean": float(eh["pr_auc_harm"].mean()),
            "delta_pr_auc": float((eh["pr_auc_harm"] - eo["pr_auc_orig"]).mean()),
            "pr_auc_p_raw": w_ap["p_raw"],
            "harm_dice_mean": float(eh["dice_star_harm"].mean()),
            "delta_dice": float((eh["dice_star_harm"] - eo["dice_star_orig"]).mean()),
            "dice_p_raw": w_dc["p_raw"],
        })

    # Write floga_v1_freeze_manifest.json
    freeze_manifest = {
        "freeze_id": "PyroTerra_FLOGA_Harmonized_V1_Stage1_Freeze",
        "created_utc": now_utc,
        "status": "FROZEN_VERIFIED" if (ckpt_all_ok and len(floga_bad) == 0 and all(v is not False for d in [frozen_files] for x in d.values() for v in [x["match_expected"]])) else "FROZEN_WITH_DISCREPANCY",
        "dataset_version": "FLOGA-Harmonized-V1",
        "original_dataset_version": "FLOGA V2 (unharmonized, wildfire_v2/preprocessing/floga_io.py)",
        "conversion_formula": "rho = (DN - 1000.0) / 10000.0",
        "normalization_policy": "Frozen CaBuAr train-only stats verbatim (cabuar_harmonized_v1_norm_stats.json + cabuar_terrain_norm_stats.json); zero FLOGA fitting.",
        "counts": {
            "n_nontest_events": 44,
            "n_nonzero_events": len(nz_evs),
            "n_zero_burned_events": len(zero_evs),
            "zero_burned_events": zero_evs,
            "n_20m_events": len(e20),
            "n_60m_events": len(e60),
            "excluded_locked_test_events": sorted(LOCKED_FLOGA_TEST),
            "n_models": len(MODEL_ORDER),
            "n_seeds_per_model": len(SEEDS),
            "n_frozen_checkpoints": len(ckpt_freeze),
            "n_floga_source_geotiffs_verified": floga_ok,
            "n_floga_source_geotiffs_total": len(dm["floga_source_geotiff_sha256"]),
        },
        "all_18_checkpoints_verified": ckpt_all_ok,
        "floga_source_geotiff_mismatches": floga_bad,
        "cabuar_protocol_hash_checks": cabuar_hash_checks,
        "known_limitations": [
            "1 single pixel out of 6,241,268 in 2021/877515_493 (0.000016%) had partial-band DN=0 and is masked as NaN in FLOGA-Harmonized-V1.",
            "Original ESA .SAFE MTD_MSIL2A.xml files are absent locally; offset provenance relies on 2,347/2,347 N0500 DBF records + 5-scene GEE pixel-to-pixel proof.",
            f"{len(dup_groups)} event pair(s) share identical pre/post GeoTIFF SHA-256 rasters (distinct fire keys/polygon labels over same S2 scene).",
            "NB29 did not persist raw tp/fp/tn/fn for MTU-Net/A1/A5/A7, restricting paired pooled pixel comparisons to A3/A6.",
            "Only 6 native 20m events (low statistical power); 37 events are 60m cross-resolution.",
        ],
        "frozen_checkpoints": ckpt_freeze,
        "frozen_files": frozen_files,
    }
    (OUT_DIR / "floga_v1_freeze_manifest.json").write_text(json.dumps(freeze_manifest, indent=2))

    # Write stage1_audit_results.json
    audit_results = {
        "created_utc": now_utc,
        "parity": {
            "orig_events_count": len(orig_evs),
            "harm_events_count": len(harm_evs),
            "event_sets_identical": (orig_evs == harm_evs),
            "nonzero_count": len(nz_evs),
            "zero_burned_events": zero_evs,
            "count_20m": len(e20),
            "count_60m": len(e60),
            "locked_test_events_leaked": locked_leaked,
            "valid_px_diffs": val_px_diffs,
            "pos_px_diffs": pos_px_diffs,
            "sample_to_event_sum_mismatches": smp_ev_mismatch,
            "duplicate_sample_rows": dup_sample_rows,
            "duplicate_event_rows": dup_event_rows,
            "threshold_mismatches_vs_checkpoints": tau_mismatch,
            "duplicate_source_geotiff_scene_pairs": dup_groups,
            "shared_pre_geotiff_groups": shared_pre,
            "shared_post_geotiff_groups": shared_post,
            "n_unique_nonzero_scene_pairs": len(unique_scene_eids),
        },
        "metric_verification": {
            "rows_checked_per_event": int(len(harm)),
            "max_confusion_metric_err": max_metric_err,
            "max_per_seed_err": max_seed_err,
            "max_event_macro_err": max_macro_err,
            "max_pooled_metric_err": max_pooled_err,
            "pr_auc_raw_pixel_recomputable_from_saved_files": False,
        },
        "statistical_verification": {
            "max_errors": max_stat_err,
            "wlt_mismatches": wlt_mismatches,
            "boot_ci_mc_max_diff_independent_rng": ci_check_max_diff,
            "dedup_unique_scene_pairs_sensitivity": dedup_sensitivity,
        },
        "freeze_status": freeze_manifest["status"],
        "floga_source_geotiffs_ok": f"{floga_ok}/{len(dm['floga_source_geotiff_sha256'])}",
        "all_18_checkpoints_verified": ckpt_all_ok,
    }
    (OUT_DIR / "stage1_audit_results.json").write_text(json.dumps(audit_results, indent=2))

    # Print crisp audit summary
    print(f"[FREEZE] status={freeze_manifest['status']} | ckpts_ok={ckpt_all_ok} | floga_tiffs={floga_ok}/{len(dm['floga_source_geotiff_sha256'])}")
    print(f"[PARITY] ev_eq={orig_evs==harm_evs} | nz={len(nz_evs)} (20m={len(e20)}, 60m={len(e60)}) | zero={zero_evs} | locked_leak={locked_leaked}")
    print(f"[PARITY] valid_px_diffs={val_px_diffs} | pos_px_diffs={pos_px_diffs} | smp_ev_mismatch={smp_ev_mismatch} | tau_mismatch={tau_mismatch}")
    print(f"[DUP-SCENES] n_dup_pairs={len(dup_groups)} | unique_nonzero_scene_pairs={len(unique_scene_eids)}")
    for dg in dup_groups:
        print(f"  DUP PAIR: {dg['events']} | splits={dg['splits']} | res={dg['resolutions']} | pos={dg['distinct_burned_counts']}")
    print(f"[METRICS] max_conf_err={max(max_metric_err.values()):.2e} | max_seed_err={max_seed_err:.2e} | max_macro_err={max_macro_err:.2e} | max_pooled_err={max_pooled_err:.2e}")
    print(f"[STATS] max_stat_err={max_stat_err} | wlt_mismatches={wlt_mismatches} | boot_ci_mc_max_diff={ci_check_max_diff:.5f}")
    print("[DEDUP SENSITIVITY]")
    for r in dedup_sensitivity:
        print(f"  {r['model']:17s} (n={r['n_unique_scene_pairs']}): ΔPR-AUC={r['delta_pr_auc']:+.4f} (p={r['pr_auc_p_raw']:.2e}) | ΔDice={r['delta_dice']:+.4f} (p={r['dice_p_raw']:.2e})")


if __name__ == "__main__":
    main()
