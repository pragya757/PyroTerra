"""Read-only A5 (Full WST-MTUNet) overfitting & model-quality diagnostic script.

STRICT ISOLATION:
  - Reads ONLY `split='val'` (`63` samples / `35` events). LOCKED TEST SET NEVER INSTANTIATED OR READ.
  - Does NOT modify any A1–A6 code, checkpoints, histories, configs, reports, or manifests.
  - Saves all outputs strictly inside `A5_overfitting_diagnostic/`.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

V2_ROOT = Path(__file__).resolve().parents[4]
PROJECT_ROOT = V2_ROOT.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from wildfire_v2.evaluation.validation_reporting import (
    compute_average_precision,
    compute_binary_confusion_metrics,
)
from wildfire_v2.models.ablations.siamese_capacity_matched import SiameseCapacityMatchedUNet
from wildfire_v2.models.ablations.siamese_terrain_film import SiameseTerrainFiLMUNet
from wildfire_v2.models.siamese_unet import SiameseUNet
from wildfire_v2.models.wst_mtunet import WSTMTUNet
from wildfire_v2.preprocessing.cabuar_io import CaBuArDataset
from wildfire_v2.training.v29_mtu_net_runner import (
    MIN_DNBR_COHEN_D,
    MIN_VALID_POS_PX,
    SEEDS,
    THRESHOLD_GRID,
    compute_event_dnbr_cohen_d,
)

PROC_ROOT = V2_ROOT / "data" / "processed" / "cabuar_harmonized_v1"
SPLIT_CSV = PROC_ROOT / "metadata" / "cabuar_split_manifest.csv"
SPEC_NORM = V2_ROOT / "configs" / "cabuar_harmonized_v1_norm_stats.json"
TER_NORM = V2_ROOT / "configs" / "cabuar_terrain_norm_stats.json"

MODEL_ROOT = V2_ROOT / "results" / "v29_model_training"
ABL_ROOT = MODEL_ROOT / "ablations"
OUT_DIR = ABL_ROOT / "A5_overfitting_diagnostic"
FIG_DIR = OUT_DIR / "figures"

EXP_DIRS = {
    "A1": MODEL_ROOT / "siamese_unet_harmonized_v1",
    "A2": ABL_ROOT / "A2_siamese_terrain_concat",
    "A3": ABL_ROOT / "A3_siamese_terrain_film",
    "A4": ABL_ROOT / "A4_siamese_watershed_context",
    "A5": MODEL_ROOT / "wst_mtunet_harmonized_v1",
    "A6": ABL_ROOT / "A6_siamese_capacity_matched",
}

CKPT_PREFIX = {
    "A1": "siamese_unet",
    "A3": "a3",
    "A5": "wst_mtunet",
    "A6": "a6",
}


def compute_ece_brier(y: np.ndarray, p: np.ndarray, n_bins: int = 10) -> Dict[str, float]:
    y = y.astype(np.float64)
    p = np.clip(p.astype(np.float64), 0.0, 1.0)
    brier = float(np.mean((p - y) ** 2))
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y)
    bins = []
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        mask = (p >= lo) & (p <= hi if i == n_bins - 1 else p < hi)
        cnt = int(mask.sum())
        if cnt > 0:
            conf = float(p[mask].mean())
            acc = float(y[mask].mean())
            ece += (cnt / n) * abs(acc - conf)
            bins.append({"bin": i, "lo": round(lo, 2), "hi": round(hi, 2), "count": cnt, "mean_prob": conf, "pos_rate": acc})
        else:
            bins.append({"bin": i, "lo": round(lo, 2), "hi": round(hi, 2), "count": 0, "mean_prob": None, "pos_rate": None})
    return {
        "ece_10": ece,
        "brier": brier,
        "mean_pred_prob": float(p.mean()),
        "true_prevalence": float(y.mean()),
        "calibration_bias": float(p.mean() - y.mean()),
        "bins": bins,
    }


def compute_pr_curve_points(y: np.ndarray, p: np.ndarray, n_pts: int = 200) -> Tuple[np.ndarray, np.ndarray]:
    # Pure-NumPy PR curve sampled at quantiles/thresholds
    thrs = np.unique(np.concatenate([np.linspace(0.0, 1.0, n_pts), np.quantile(p, np.linspace(0.0, 1.0, n_pts))]))
    thrs = np.sort(thrs)[::-1]
    pos = max(int((y == 1).sum()), 1)
    precs, recs = [], []
    for t in thrs:
        pred = p >= t
        tp = int(((pred) & (y == 1)).sum())
        fp = int(((pred) & (y == 0)).sum())
        if tp + fp == 0:
            continue
        precs.append(tp / (tp + fp))
        recs.append(tp / pos)
    return np.array(recs), np.array(precs)


def paired_wilcoxon_and_bootstrap(diffs: np.ndarray, n_boot: int = 10_000, seed: int = 2026) -> Dict:
    diffs = np.asarray(diffs, dtype=np.float64)
    n = len(diffs)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    boot_means = diffs[idx].mean(axis=1)
    ci_lo, ci_hi = float(np.quantile(boot_means, 0.025)), float(np.quantile(boot_means, 0.975))

    # Pure-NumPy Wilcoxon signed-rank normal approx with tie correction + rank-biserial r
    nz = diffs[diffs != 0]
    w_count = int((diffs > 0).sum())
    l_count = int((diffs < 0).sum())
    t_count = int((diffs == 0).sum())
    if len(nz) == 0:
        return {"mean_diff": 0.0, "ci_lo": 0.0, "ci_hi": 0.0, "p_raw": 1.0, "r_rb": 0.0, "w": w_count, "l": l_count, "t": t_count}
    abs_d = np.abs(nz)
    order = np.argsort(abs_d)
    ranks = np.empty_like(abs_d, dtype=np.float64)
    i = 0
    tie_corr = 0.0
    m = len(abs_d)
    while i < m:
        j = i
        while j + 1 < m and abs_d[order[j + 1]] == abs_d[order[i]]:
            j += 1
        avg_r = 0.5 * (i + j) + 1.0
        ranks[order[i : j + 1]] = avg_r
        tc = j - i + 1
        if tc > 1:
            tie_corr += tc ** 3 - tc
        i = j + 1
    w_pos = float(ranks[nz > 0].sum())
    w_neg = float(ranks[nz < 0].sum())
    tot_r = m * (m + 1) / 2.0
    r_rb = (w_pos - w_neg) / tot_r
    mu = m * (m + 1) / 4.0
    var = (m * (m + 1) * (2 * m + 1) - 0.5 * tie_corr) / 24.0
    if var <= 0:
        p_raw = 1.0
    else:
        z = (min(w_pos, w_neg) - mu) / math.sqrt(var)
        p_raw = float(math.erfc(abs(z) / math.sqrt(2.0)))
    return {
        "mean_diff": float(diffs.mean()),
        "ci_lo": ci_lo,
        "ci_hi": ci_hi,
        "p_raw": p_raw,
        "r_rb": float(r_rb),
        "w": w_count,
        "l": l_count,
        "t": t_count,
    }


def holm_adjust(pvals: List[float]) -> List[float]:
    k = len(pvals)
    order = np.argsort(pvals)
    adj = np.empty(k, dtype=np.float64)
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, (k - rank) * pvals[idx])
        running_max = max(running_max, val)
        adj[idx] = running_max
    return [float(x) for x in adj]


def module_param_breakdown(model: nn.Module) -> Dict[str, int]:
    out: Dict[str, int] = {}
    for name, child in model.named_children():
        out[name] = int(sum(p.numel() for p in child.parameters()))
    out["TOTAL"] = int(sum(p.numel() for p in model.parameters()))
    return out


def collect_a5_detailed_val(
    model: WSTMTUNet,
    loader: DataLoader,
    device: torch.device,
    mode: str = "normal",
    collect_internal_stats: bool = False,
) -> Tuple[Dict[str, Dict[str, np.ndarray]], Dict]:
    """Read-only val inference.

    mode:
      - 'normal'        : unmodified A5 forward
      - 'zero_ws'       : sets f_ws = 0 (watershed sensitivity probe)
      - 'neutral_film'  : sets f_film = f_temp (gamma=1, beta=0; watershed pools f_temp)
      - 'neutral_both'  : f_film = f_temp AND f_ws = 0
    """
    model.eval()
    ev_probs: Dict[str, List[np.ndarray]] = {}
    ev_tgts: Dict[str, List[np.ndarray]] = {}
    ev_vms: Dict[str, List[np.ndarray]] = {}

    film_stats = {l: {"gamma": [], "beta": []} for l in range(5)}
    feat_norms = {l: {"f_temp": [], "f_film": [], "f_ws": [], "f_fused": [], "ws_to_temp_ratio": [], "film_to_temp_ratio": [], "ws_std_frac": []} for l in range(5)}

    with torch.no_grad():
        for batch in loader:
            xp = batch["x_pre"].to(device)
            xq = batch["x_post"].to(device)
            xt = batch["x_terrain"].to(device)
            wi = batch["watershed_ids"].to(device)
            wv = batch["watershed_valid_mask"].to(device)
            y = batch["mask"]
            vm = batch["valid_mask"]

            skips_pre, bot_pre = model.temporal_encoder(xp)
            skips_post, bot_post = model.temporal_encoder(xq)
            skips_ter, bot_ter = model.terrain_encoder(xt)
            fp_all = list(skips_pre) + [bot_pre]
            fq_all = list(skips_post) + [bot_post]
            ft_all = list(skips_ter) + [bot_ter]

            fused_levels = []
            for l in range(5):
                f_temp = model.temp_fusions[l](fp_all[l], fq_all[l])
                f_film, gamma, beta = model.film_blocks[l](f_temp, ft_all[l])
                if mode in ("neutral_film", "neutral_both"):
                    f_film_use = f_temp
                else:
                    f_film_use = f_film
                if mode in ("zero_ws", "neutral_both"):
                    f_ws = torch.zeros_like(f_film_use)
                else:
                    f_ws = model.watershed_pool(f_film_use, wi, wv)
                f_fused = model.tri_fusions[l](f_temp, f_film_use, f_ws)
                fused_levels.append(f_fused)

                if collect_internal_stats:
                    g_np = gamma.detach().cpu().numpy().ravel()
                    b_np = beta.detach().cpu().numpy().ravel()
                    # Downsample large tensors deterministically for percentile stats
                    if g_np.size > 200_000:
                        step = max(g_np.size // 200_000, 1)
                        g_np = g_np[::step]
                        b_np = b_np[::step]
                    film_stats[l]["gamma"].append(g_np)
                    film_stats[l]["beta"].append(b_np)

                    nt = float(f_temp.norm(dim=1).mean().item())
                    nf = float(f_film.norm(dim=1).mean().item())
                    nw = float(f_ws.norm(dim=1).mean().item())
                    nu = float(f_fused.norm(dim=1).mean().item())
                    feat_norms[l]["f_temp"].append(nt)
                    feat_norms[l]["f_film"].append(nf)
                    feat_norms[l]["f_ws"].append(nw)
                    feat_norms[l]["f_fused"].append(nu)
                    feat_norms[l]["ws_to_temp_ratio"].append(nw / max(nt, 1e-8))
                    feat_norms[l]["film_to_temp_ratio"].append(nf / max(nt, 1e-8))
                    # Ratio of spatial variation in f_ws vs f_temp
                    feat_norms[l]["ws_std_frac"].append(float(f_ws.std().item()) / max(float(f_temp.std().item()), 1e-8))

            dec_out = model.decoder(fused_levels[4], fused_levels[:4])
            probs = torch.sigmoid(model.burn_head(dec_out)).detach().cpu().numpy()[:, 0]
            y_np = y.numpy()[:, 0].astype(np.uint8)
            v_np = vm.numpy().astype(bool)
            for b_i, eid in enumerate(batch["event_id"]):
                ev_probs.setdefault(eid, []).append(probs[b_i])
                ev_tgts.setdefault(eid, []).append(y_np[b_i])
                ev_vms.setdefault(eid, []).append(v_np[b_i])

    per_event = {
        eid: {
            "probs": np.concatenate([a[None] for a in ev_probs[eid]], axis=0),
            "targets": np.concatenate([a[None] for a in ev_tgts[eid]], axis=0),
            "valid_mask": np.concatenate([a[None] for a in ev_vms[eid]], axis=0),
        }
        for eid in sorted(ev_probs.keys())
    }
    internals = {}
    if collect_internal_stats:
        for l in range(5):
            g = np.concatenate(film_stats[l]["gamma"])
            b = np.concatenate(film_stats[l]["beta"])
            internals[f"L{l}"] = {
                "gamma_mean": float(g.mean()),
                "gamma_std": float(g.std()),
                "gamma_min": float(g.min()),
                "gamma_p05": float(np.quantile(g, 0.05)),
                "gamma_p95": float(np.quantile(g, 0.95)),
                "gamma_max": float(g.max()),
                "gamma_abs_dev_mean": float(np.abs(g - 1.0).mean()),
                "beta_mean": float(b.mean()),
                "beta_std": float(b.std()),
                "beta_min": float(b.min()),
                "beta_p05": float(np.quantile(b, 0.05)),
                "beta_p95": float(np.quantile(b, 0.95)),
                "beta_max": float(b.max()),
                "beta_abs_mean": float(np.abs(b).mean()),
                "norm_f_temp": float(np.mean(feat_norms[l]["f_temp"])),
                "norm_f_film": float(np.mean(feat_norms[l]["f_film"])),
                "norm_f_ws": float(np.mean(feat_norms[l]["f_ws"])),
                "norm_f_fused": float(np.mean(feat_norms[l]["f_fused"])),
                "ws_to_temp_ratio": float(np.mean(feat_norms[l]["ws_to_temp_ratio"])),
                "film_to_temp_ratio": float(np.mean(feat_norms[l]["film_to_temp_ratio"])),
                "ws_to_temp_std_ratio": float(np.mean(feat_norms[l]["ws_std_frac"])),
            }
    return per_event, internals


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    device = torch.device("mps") if torch.backends.mps.is_available() else torch.device("cpu")
    print(f"[DIAG] Running READ-ONLY A5 validation diagnostic on device={device}", flush=True)

    # 1. Exact architecture parameter breakdown across A1, A3, A4, A5, A6
    from wildfire_v2.models.ablations.siamese_watershed_context import SiameseWatershedContextUNet
    arch_breakdown = {
        "A1_SiameseUNet": module_param_breakdown(SiameseUNet(base_filters=32)),
        "A3_SiameseTerrainFiLM": module_param_breakdown(SiameseTerrainFiLMUNet(base_filters=32)),
        "A4_SiameseWatershedOnly": module_param_breakdown(SiameseWatershedContextUNet(base_filters=32)),
        "A5_WSTMTUNet": module_param_breakdown(WSTMTUNet(base_filters=32)),
        "A6_SiameseCapacityMatched": module_param_breakdown(SiameseCapacityMatchedUNet()),
    }
    print("\n=== PARAMETER BREAKDOWN ===", flush=True)
    for k, v in arch_breakdown.items():
        print(f"  {k}: {v}", flush=True)

    # 2. Load VALIDATION split ONLY (strictly zero test access!)
    ds_va = CaBuArDataset(
        PROC_ROOT, SPLIT_CSV, "val", "wst_mtunet", SPEC_NORM, TER_NORM,
        require_terrain=True, scale_aspect_trig=False,
    )
    assert ds_va.split == "val" and len(ds_va) == 63
    val_loader = DataLoader(ds_va, batch_size=2, shuffle=False, num_workers=0)
    val_cohen_d = compute_event_dnbr_cohen_d(ds_va)

    # Inspect manifest metadata strictly for the 63 loaded val rows (zero unpaired / test rows!)
    val_meta = ds_va.manifest.copy()
    assert len(val_meta) == 63 and set(val_meta["split"].unique()) == {"val"}

    # Inspect terrain, watershed, and burned pixel stats per val event
    ev_data_stats: Dict[str, Dict] = {}
    for idx in range(len(ds_va)):
        s = ds_va[idx]
        eid = str(s["event_id"])
        y = s["mask"].numpy()[0]
        vm = s["valid_mask"].numpy().astype(bool)
        xt = s["x_terrain"].numpy()  # [5, H, W] (elev, slope, sin, cos, rel_elev)
        tvm = s["terrain_valid_mask"].numpy().astype(bool)
        wi = s["watershed_ids"].numpy()
        wvm = s["watershed_valid_mask"].numpy().astype(bool) & (wi > 0)
        uniq_b = set(int(x) for x in np.unique(wi[wvm])) if wvm.any() else set()
        rec = ev_data_stats.setdefault(eid, {
            "n_patches": 0, "valid_px": 0, "pos_px": 0,
            "ws_valid_px": 0, "total_px": 0, "basins": set(),
            "elev_vals": [], "slope_vals": [], "rel_elev_vals": [],
            "ter_valid_px": 0,
        })
        rec["n_patches"] += 1
        rec["valid_px"] += int(vm.sum())
        rec["pos_px"] += int((y[vm] == 1).sum())
        rec["ws_valid_px"] += int(wvm.sum())
        rec["total_px"] += int(wi.size)
        rec["basins"].update(uniq_b)
        rec["ter_valid_px"] += int(tvm.sum())
        if tvm.any():
            step = max(int(tvm.sum()) // 2000, 1)
            rec["elev_vals"].append(xt[0][tvm][::step])
            rec["slope_vals"].append(xt[1][tvm][::step])
            rec["rel_elev_vals"].append(xt[4][tvm][::step])

    val_event_meta_rows = {}
    total_val_pos = sum(r["pos_px"] for r in ev_data_stats.values())
    for eid, r in sorted(ev_data_stats.items()):
        elev = np.concatenate(r["elev_vals"]) if r["elev_vals"] else np.array([np.nan])
        slope = np.concatenate(r["slope_vals"]) if r["slope_vals"] else np.array([np.nan])
        rel = np.concatenate(r["rel_elev_vals"]) if r["rel_elev_vals"] else np.array([np.nan])
        cd = val_cohen_d.get(eid)
        obs = bool(r["pos_px"] >= MIN_VALID_POS_PX and (cd is not None and cd >= MIN_DNBR_COHEN_D))
        sz = "small (<1k)" if r["pos_px"] < 1_000 else ("medium (1k–50k)" if r["pos_px"] < 50_000 else "large (>=50k)")
        # N0400 check if present in val_meta
        sub_m = val_meta[val_meta["event_id"].astype(str) == eid]
        n0400_cnt = int(sub_m["post_processing_baseline"].astype(str).str.contains("0400", na=False).sum()) if "post_processing_baseline" in sub_m.columns else 0
        val_event_meta_rows[eid] = {
            "event_id": eid,
            "n_patches": r["n_patches"],
            "valid_px": r["valid_px"],
            "pos_px": r["pos_px"],
            "pos_frac_of_val_total": r["pos_px"] / max(total_val_pos, 1),
            "event_prevalence": r["pos_px"] / max(r["valid_px"], 1),
            "fire_size_bin": sz,
            "dnbr_cohen_d": None if cd is None else float(cd),
            "observable": obs,
            "n_unique_basins": len(r["basins"]),
            "ws_valid_frac": r["ws_valid_px"] / max(r["total_px"], 1),
            "ter_valid_frac": r["ter_valid_px"] / max(r["total_px"], 1),
            "elev_z_mean": float(np.nanmean(elev)),
            "elev_z_std": float(np.nanstd(elev)),
            "slope_z_mean": float(np.nanmean(slope)),
            "slope_z_std": float(np.nanstd(slope)),
            "rel_elev_z_std": float(np.nanstd(rel)),
            "n0400_patches": n0400_cnt,
        }

    # 3. Inspect A5 best & last checkpoints: internal FiLM, feature norms, TriContextFusion weight share, and sensitivity probes
    a5_val_json = json.loads((EXP_DIRS["A5"] / "validation" / "validation_metrics.json").read_text())
    a5_internals = {}
    tri_weight_shares = {}
    sensitivity_probes = {}
    a5_seed_pr_curves = {}
    a5_seed_cal = {}
    a5_seed_event_metrics: Dict[int, Dict[str, Dict]] = {}

    for s in SEEDS:
        tau = float(a5_val_json["per_seed"][str(s)]["selected_threshold"])
        best_ck = torch.load(EXP_DIRS["A5"] / "checkpoints" / f"wst_mtunet_seed_{s}_best.pt", map_location="cpu", weights_only=False)
        last_ck = torch.load(EXP_DIRS["A5"] / "checkpoints" / f"wst_mtunet_seed_{s}_last.pt", map_location="cpu", weights_only=False)

        model = WSTMTUNet(base_filters=32).to(device)
        model.load_state_dict(best_ck["model_state_dict"])
        model.eval()

        # TriContextFusion 1x1 conv weight-norm shares: [f_temp, f_film, f_ws]
        w_shares_s = {}
        for l in range(5):
            w = model.tri_fusions[l].proj[0].weight.detach().cpu().numpy()  # [C, 3C, 1, 1]
            c = w.shape[0]
            nt = float(np.linalg.norm(w[:, :c]))
            nf = float(np.linalg.norm(w[:, c:2*c]))
            nw = float(np.linalg.norm(w[:, 2*c:]))
            tot = nt + nf + nw
            w_shares_s[f"L{l}"] = {
                "f_temp_norm": nt, "f_film_norm": nf, "f_ws_norm": nw,
                "f_temp_share": nt / tot, "f_film_share": nf / tot, "f_ws_share": nw / tot,
            }
        tri_weight_shares[str(s)] = w_shares_s

        # Normal validation pass with internal FiLM + feature norm stats
        ev_preds, ints_best = collect_a5_detailed_val(model, val_loader, device, mode="normal", collect_internal_stats=True)
        pooled_y = np.concatenate([d["targets"][d["valid_mask"]].ravel() for d in ev_preds.values()])
        pooled_p = np.concatenate([d["probs"][d["valid_mask"]].ravel() for d in ev_preds.values()])
        ap_check = compute_average_precision(pooled_y, pooled_p)
        saved_ap = float(a5_val_json["per_seed"][str(s)]["val_pooled_pr_auc"])
        assert abs(ap_check - saved_ap) < 5e-4, f"Parity mismatch S{s}: {ap_check} vs {saved_ap}"

        a5_seed_cal[str(s)] = compute_ece_brier(pooled_y, pooled_p, n_bins=10)
        recs, precs = compute_pr_curve_points(pooled_y, pooled_p, n_pts=200)
        a5_seed_pr_curves[str(s)] = (recs, precs, ap_check)

        # Per-event metrics for this seed
        a5_seed_event_metrics[s] = {}
        for eid, d in ev_preds.items():
            yv = d["targets"][d["valid_mask"]].ravel()
            pv = d["probs"][d["valid_mask"]].ravel()
            e_ap = compute_average_precision(yv, pv)
            cm_star = compute_binary_confusion_metrics(yv, pv, threshold=tau)
            cm_50 = compute_binary_confusion_metrics(yv, pv, threshold=0.50)
            a5_seed_event_metrics[s][eid] = {
                "pr_auc": e_ap,
                "dice_star": cm_star["dice"],
                "iou_star": cm_star["iou"],
                "prec_star": cm_star["precision"],
                "rec_star": cm_star["recall"],
                "dice_050": cm_50["dice"],
                "mean_prob": float(pv.mean()),
                "pos_mean_prob": float(pv[yv == 1].mean()) if (yv == 1).any() else None,
                "neg_mean_prob": float(pv[yv == 0].mean()) if (yv == 0).any() else None,
            }

        # Read-only inference-time perturbation sensitivity probes
        probe_res = {}
        for pmode in ("zero_ws", "neutral_film", "neutral_both"):
            ep_p, _ = collect_a5_detailed_val(model, val_loader, device, mode=pmode, collect_internal_stats=False)
            py = np.concatenate([d["targets"][d["valid_mask"]].ravel() for d in ep_p.values()])
            pp = np.concatenate([d["probs"][d["valid_mask"]].ravel() for d in ep_p.values()])
            cm_s = compute_binary_confusion_metrics(py, pp, threshold=tau)
            cm_5 = compute_binary_confusion_metrics(py, pp, threshold=0.50)
            obs_aps = []
            for eid, d in ep_p.items():
                if val_event_meta_rows[eid]["observable"]:
                    a = compute_average_precision(d["targets"][d["valid_mask"]].ravel(), d["probs"][d["valid_mask"]].ravel())
                    if a is not None:
                        obs_aps.append(a)
            probe_res[pmode] = {
                "pooled_pr_auc": float(compute_average_precision(py, pp)),
                "macro_obs_pr_auc": float(np.mean(obs_aps)),
                "dice_at_tau_star": cm_s["dice"],
                "dice_at_050": cm_5["dice"],
                "delta_pooled_pr_auc": float(compute_average_precision(py, pp)) - ap_check,
                "delta_macro_obs_pr_auc": float(np.mean(obs_aps)) - float(a5_val_json["per_seed"][str(s)]["val_macro_observable_pr_auc"]),
            }
        sensitivity_probes[str(s)] = probe_res

        # Internal FiLM + norm stats on LAST checkpoint too (shows overfitting drift!)
        model.load_state_dict(last_ck["model_state_dict"])
        _, ints_last = collect_a5_detailed_val(model, val_loader, device, mode="normal", collect_internal_stats=True)
        a5_internals[str(s)] = {"best": ints_best, "last": ints_last}
        print(f"[DIAG] A5 S{s} done | pAP parity {ap_check:.6f} vs {saved_ap:.6f} | ECE={a5_seed_cal[str(s)]['ece_10']:.4f} | Brier={a5_seed_cal[str(s)]['brier']:.4f}", flush=True)

    # 4. Also compute read-only per-event validation metrics for A6 (so we can do A5 vs A6, A3 vs A6, A6 vs A1 paired 34-ev tests!)
    a6_val_json = json.loads((EXP_DIRS["A6"] / "validation" / "validation_metrics.json").read_text())
    ds_va_siam = CaBuArDataset(PROC_ROOT, SPLIT_CSV, "val", "siamese", SPEC_NORM, terrain_norm_json=None, require_terrain=True)
    va_loader_siam = DataLoader(ds_va_siam, batch_size=2, shuffle=False, num_workers=0)
    a6_seed_event_metrics: Dict[int, Dict[str, Dict]] = {}
    for s in SEEDS:
        tau = float(a6_val_json["per_seed"][str(s)]["selected_threshold"])
        ck = torch.load(EXP_DIRS["A6"] / "checkpoints" / f"a6_seed_{s}_best.pt", map_location="cpu", weights_only=False)
        cfg = ck["model_config"]
        m6 = SiameseCapacityMatchedUNet(
            in_channels_per_branch=int(cfg["in_channels_per_branch"]),
            stage_channels=cfg["stage_channels"],
            base_filters=None,
            norm=str(cfg["norm"]),
            bottleneck_dropout=float(cfg["bottleneck_dropout"]),
            fusion_mode=str(cfg["fusion_mode"]),
        ).to(device)
        m6.load_state_dict(ck["model_state_dict"])
        m6.eval()
        ev_p, ev_y, ev_v = {}, {}, {}
        with torch.no_grad():
            for batch in va_loader_siam:
                out = m6(batch["x_pre"].to(device), batch["x_post"].to(device))
                pn = out["burn_probs"].detach().cpu().numpy()[:, 0]
                yn = batch["mask"].numpy()[:, 0].astype(np.uint8)
                vn = batch["valid_mask"].numpy().astype(bool)
                for b_i, eid in enumerate(batch["event_id"]):
                    ev_p.setdefault(eid, []).append(pn[b_i])
                    ev_y.setdefault(eid, []).append(yn[b_i])
                    ev_v.setdefault(eid, []).append(vn[b_i])
        a6_seed_event_metrics[s] = {}
        for eid in sorted(ev_p.keys()):
            yv = np.concatenate([a[None] for a in ev_y[eid]], axis=0)[np.concatenate([a[None] for a in ev_v[eid]], axis=0)].ravel()
            pv = np.concatenate([a[None] for a in ev_p[eid]], axis=0)[np.concatenate([a[None] for a in ev_v[eid]], axis=0)].ravel()
            a6_seed_event_metrics[s][eid] = {
                "pr_auc": compute_average_precision(yv, pv),
                "dice_star": compute_binary_confusion_metrics(yv, pv, threshold=tau)["dice"],
                "dice_050": compute_binary_confusion_metrics(yv, pv, threshold=0.50)["dice"],
            }
        print(f"[DIAG] A6 S{s} val per-event collected.", flush=True)

    # Load NB26 val_per_event_metrics.csv for A1, A3 (already computed read-only on val!)
    nb26_ev_df = pd.read_csv(MODEL_ROOT / "ablation_comparison_A1_A5" / "val_per_event_metrics.csv")
    print(f"[DIAG] NB26 CSV cols: {list(nb26_ev_df.columns)}", flush=True)

    def get_mean_event_metric(model_id: str, metric: str) -> Dict[str, float]:
        if model_id == "A5":
            src = a5_seed_event_metrics
            return {
                eid: float(np.mean([src[s][eid][metric] for s in SEEDS if src[s][eid][metric] is not None]))
                for eid in val_event_meta_rows if val_event_meta_rows[eid]["observable"]
            }
        if model_id == "A6":
            src = a6_seed_event_metrics
            return {
                eid: float(np.mean([src[s][eid][metric] for s in SEEDS if src[s][eid][metric] is not None]))
                for eid in val_event_meta_rows if val_event_meta_rows[eid]["observable"]
            }
        sub = nb26_ev_df[nb26_ev_df["id"] == model_id]
        col = "dice" if metric == "dice_star" else metric
        out = {}
        for eid in val_event_meta_rows:
            if not val_event_meta_rows[eid]["observable"]:
                continue
            vals = sub[sub["event_id"] == eid][col].dropna()
            if len(vals) > 0:
                out[eid] = float(vals.mean())
        return out

    # Compute paired 34-observable-event contrasts including A6
    contrasts_spec = [
        ("A6 - A1", "A6", "A1"),
        ("A3 - A6", "A3", "A6"),
        ("A5 - A6", "A5", "A6"),
        ("A5 - A3", "A5", "A3"),
        ("A5 - A1", "A5", "A1"),
    ]
    paired_results = {}
    for metric in ("pr_auc", "dice_star"):
        rows_m = []
        raw_ps = []
        for label, lhs, rhs in contrasts_spec:
            ml = get_mean_event_metric(lhs, metric)
            mr = get_mean_event_metric(rhs, metric)
            evs = sorted(set(ml.keys()) & set(mr.keys()))
            diffs = np.array([ml[e] - mr[e] for e in evs], dtype=np.float64)
            res = paired_wilcoxon_and_bootstrap(diffs, n_boot=10_000, seed=2026)
            res["contrast"] = label
            res["n_events"] = len(evs)
            rows_m.append(res)
            raw_ps.append(res["p_raw"])
        adj_ps = holm_adjust(raw_ps)
        for r, pa in zip(rows_m, adj_ps):
            r["p_holm"] = pa
        paired_results[metric] = rows_m

    # 5. Build a5_seed_comparison.csv
    seed_rows = []
    for aid in ("A1", "A3", "A5", "A6"):
        vp = json.loads((EXP_DIRS[aid] / "validation" / "validation_metrics.json").read_text())
        for s in SEEDS:
            h = pd.read_csv(EXP_DIRS[aid] / "histories" / f"seed_{s}_history.csv")
            ve = vp["per_seed"][str(s)]
            be = int(ve["best_epoch"])
            rb = h[h["epoch"] == be].iloc[0]
            rf = h.iloc[-1]
            cm = ve["metrics_at_selected_threshold"]
            gap_col = h["loss_gap_val_minus_train"] if "loss_gap_val_minus_train" in h.columns else (h["val_loss"] - h["train_loss"])
            # First epoch where val_loss - train_loss stays > 0.05 for >= 3 consecutive epochs
            onset_ep = None
            vals = gap_col.to_numpy()
            eps = h["epoch"].to_numpy()
            for idx_e in range(len(vals) - 2):
                if vals[idx_e] > 0.05 and vals[idx_e + 1] > 0.05 and vals[idx_e + 2] > 0.05:
                    onset_ep = int(eps[idx_e])
                    break
            # Min val_loss epoch
            min_vl_idx = h["val_loss"].idxmin()
            grid = {round(r["threshold"], 2): float(r["dice"]) for r in ve["threshold_grid"]}
            ts = float(ve["selected_threshold"])
            ds = grid[round(ts, 2)]
            flat = [t for t, d in grid.items() if ds - d <= 0.01]
            row = {
                "ablation_id": aid,
                "seed": s,
                "epochs_completed": len(h),
                "best_epoch": be,
                "min_val_loss_epoch": int(h.loc[min_vl_idx, "epoch"]),
                "min_val_loss": float(h.loc[min_vl_idx, "val_loss"]),
                "peak_pAP_epoch": int(h.loc[h["val_pooled_pr_auc"].idxmax(), "epoch"]),
                "peak_pAP": float(h["val_pooled_pr_auc"].max()),
                "overfit_onset_epoch_gap_gt_005_3ep": onset_ep,
                "train_loss_at_best": float(rb["train_loss"]),
                "val_loss_at_best": float(rb["val_loss"]),
                "gap_at_best": float(rb["val_loss"] - rb["train_loss"]),
                "train_loss_final": float(rf["train_loss"]),
                "val_loss_final": float(rf["val_loss"]),
                "gap_final": float(rf["val_loss"] - rf["train_loss"]),
                "val_loss_rebound_after_best": float(rf["val_loss"] - rb["val_loss"]),
                "rComp_at_best": float(ve["val_rolling_composite"]),
                "rComp_final": float(rf["val_rolling_composite"]),
                "rComp_drop_after_best": float(ve["val_rolling_composite"] - rf["val_rolling_composite"]),
                "pAP_at_best": float(ve["val_pooled_pr_auc"]),
                "pAP_final": float(rf["val_pooled_pr_auc"]),
                "mObs_at_best": float(ve["val_macro_observable_pr_auc"]),
                "mObs_final": float(rf["val_macro_observable_pr_auc"]),
                "lr_drops": int((h["next_lr"] < h["lr"]).sum()),
                "final_lr": float(rf["lr"]),
                "tau_star": ts,
                "dice_at_tau_star": float(cm["dice"]),
                "iou_at_tau_star": float(cm["iou"]),
                "precision_at_tau_star": float(cm["precision"]),
                "recall_at_tau_star": float(cm["recall"]),
                "dice_at_050": grid[0.50],
                "dice_gain_tau_vs_050": ds - grid[0.50],
                "plateau_001_lo": min(flat),
                "plateau_001_hi": max(flat),
                "plateau_001_count": len(flat),
                "ece_10": a5_seed_cal[str(s)]["ece_10"] if aid == "A5" else None,
                "brier": a5_seed_cal[str(s)]["brier"] if aid == "A5" else None,
                "mean_pred_prob": a5_seed_cal[str(s)]["mean_pred_prob"] if aid == "A5" else None,
                "calibration_bias": a5_seed_cal[str(s)]["calibration_bias"] if aid == "A5" else None,
            }
            seed_rows.append(row)
    seed_df = pd.DataFrame(seed_rows)
    seed_df.to_csv(OUT_DIR / "a5_seed_comparison.csv", index=False)

    # 6. Build a5_event_level_validation_analysis.csv (35 val events with A5 S42/S123/S2024 + A1/A3/A6 mean)
    ev_rows = []
    for eid, meta in sorted(val_event_meta_rows.items(), key=lambda kv: -kv[1]["pos_px"]):
        row = dict(meta)
        for s in SEEDS:
            m = a5_seed_event_metrics[s][eid]
            row[f"a5_s{s}_pr_auc"] = m["pr_auc"]
            row[f"a5_s{s}_dice_star"] = m["dice_star"]
            row[f"a5_s{s}_dice_050"] = m["dice_050"]
            row[f"a5_s{s}_prec_star"] = m["prec_star"]
            row[f"a5_s{s}_rec_star"] = m["rec_star"]
            row[f"a5_s{s}_pos_prob"] = m["pos_mean_prob"]
            row[f"a5_s{s}_neg_prob"] = m["neg_mean_prob"]
        aps = [a5_seed_event_metrics[s][eid]["pr_auc"] for s in SEEDS if a5_seed_event_metrics[s][eid]["pr_auc"] is not None]
        dcs = [a5_seed_event_metrics[s][eid]["dice_star"] for s in SEEDS if a5_seed_event_metrics[s][eid]["dice_star"] is not None]
        row["a5_mean_pr_auc"] = float(np.mean(aps)) if aps else None
        row["a5_std_pr_auc"] = float(np.std(aps, ddof=1)) if len(aps) > 1 else None
        row["a5_mean_dice_star"] = float(np.mean(dcs)) if dcs else None
        row["a5_std_dice_star"] = float(np.std(dcs, ddof=1)) if len(dcs) > 1 else None
        row["a5_dice_range"] = float(max(dcs) - min(dcs)) if len(dcs) > 1 else None

        # Join A1, A3, A6 means
        for ref_id in ("A1", "A3"):
            sub = nb26_ev_df[(nb26_ev_df["id"] == ref_id) & (nb26_ev_df["event_id"] == eid)]
            row[f"{ref_id.lower()}_mean_pr_auc"] = float(sub["pr_auc"].mean()) if len(sub) else None
            row[f"{ref_id.lower()}_mean_dice_star"] = float(sub["dice"].mean()) if len(sub) else None
        a6_aps = [a6_seed_event_metrics[s][eid]["pr_auc"] for s in SEEDS if a6_seed_event_metrics[s][eid]["pr_auc"] is not None]
        a6_dcs = [a6_seed_event_metrics[s][eid]["dice_star"] for s in SEEDS if a6_seed_event_metrics[s][eid]["dice_star"] is not None]
        row["a6_mean_pr_auc"] = float(np.mean(a6_aps)) if a6_aps else None
        row["a6_mean_dice_star"] = float(np.mean(a6_dcs)) if a6_dcs else None
        if row["a5_mean_pr_auc"] is not None and row["a3_mean_pr_auc"] is not None:
            row["delta_a5_minus_a3_pr_auc"] = row["a5_mean_pr_auc"] - row["a3_mean_pr_auc"]
        if row["a5_mean_pr_auc"] is not None and row["a6_mean_pr_auc"] is not None:
            row["delta_a5_minus_a6_pr_auc"] = row["a5_mean_pr_auc"] - row["a6_mean_pr_auc"]
        ev_rows.append(row)
    ev_df = pd.DataFrame(ev_rows)
    ev_df.to_csv(OUT_DIR / "a5_event_level_validation_analysis.csv", index=False)

    # Save structured JSON summary of all architecture & statistical diagnostics
    diag_json = {
        "split_inspected": "val_only",
        "test_set_accessed": False,
        "unavailable_during_training": [
            "Per-epoch intermediate activation histograms/norms (only final best & last checkpoint hooks measured here)",
            "Per-layer gradient norms (only global mean_grad_norm logged in history CSVs)",
            "A5 FiLM gamma/beta standard deviations per epoch (history CSVs logged means only; full distributions extracted from saved best/last checkpoints here)",
            "Per-event validation .npz predictions on disk (recomputed read-only from val split)",
        ],
        "parameter_breakdown": arch_breakdown,
        "a5_internal_stats_best_and_last": a5_internals,
        "tri_fusion_weight_shares": tri_weight_shares,
        "inference_sensitivity_probes": sensitivity_probes,
        "a5_calibration": a5_seed_cal,
        "paired_34_observable_event_contrasts": paired_results,
    }
    (OUT_DIR / "a5_architecture_diagnostic.json").write_text(json.dumps(diag_json, indent=2))

    # 7. Generate diagnostic figures
    # Fig 1: Train vs Val Loss + Overfitting Gap + Composite + Pooled PR-AUC comparing A1, A3, A5, A6 (3-seed mean ± std)
    fig, axes = plt.subplots(2, 2, figsize=(14.5, 10.0))
    pal = {"A1": "#2563eb", "A3": "#16a34a", "A5": "#dc2626", "A6": "#7c3aed"}
    labels = {
        "A1": "A1 Siamese (8.90M)",
        "A3": "A3 + Terrain FiLM (14.32M)",
        "A5": "A5 Full WST-MTUNet (15.37M)",
        "A6": "A6 Cap-Matched Siamese (14.52M)",
    }
    for aid in ("A1", "A3", "A5", "A6"):
        dfs = [pd.read_csv(EXP_DIRS[aid] / "histories" / f"seed_{s}_history.csv") for s in SEEDS]
        max_ep = max(len(d) for d in dfs)
        ep_grid = np.arange(1, max_ep + 1)
        for ax, col, ls, alpha_f in [
            (axes[0, 0], "train_loss", "-", 0.10),
            (axes[0, 0], "val_loss", "--", 0.08),
            (axes[0, 1], "gap", "-", 0.14),
            (axes[1, 0], "val_rolling_composite", "-", 0.14),
            (axes[1, 1], "val_pooled_pr_auc", "-", 0.12),
        ]:
            mat = np.full((len(dfs), max_ep), np.nan)
            for k, d in enumerate(dfs):
                v = (d["val_loss"] - d["train_loss"]).to_numpy() if col == "gap" else d[col].to_numpy()
                mat[k, : len(v)] = v
            mean = np.nanmean(mat, axis=0)
            std = np.nanstd(mat, axis=0)
            lbl = f"{labels[aid]} ({'tr' if col=='train_loss' else 'va'})" if ax is axes[0, 0] else labels[aid]
            ax.plot(ep_grid, mean, color=pal[aid], ls=ls, lw=2.0, label=lbl)
            ax.fill_between(ep_grid, mean - std, mean + std, color=pal[aid], alpha=alpha_f)
    axes[0, 0].set_title("Train (solid) vs. Val (dashed) Loss — 3-Seed Mean ± Std")
    axes[0, 0].set_ylabel("Loss"); axes[0, 0].set_xlabel("Epoch"); axes[0, 0].grid(alpha=0.3); axes[0, 0].legend(fontsize=7, ncol=2)
    axes[0, 1].axhline(0, color="#64748b", ls=":", lw=1.0)
    axes[0, 1].axhline(0.05, color="#f59e0b", ls="--", lw=1.0, label="Gap = +0.05")
    axes[0, 1].set_title("Generalization Gap (val_loss − train_loss)")
    axes[0, 1].set_ylabel("Δ Loss"); axes[0, 1].set_xlabel("Epoch"); axes[0, 1].grid(alpha=0.3); axes[0, 1].legend(fontsize=8)
    axes[1, 0].set_title("Validation 3-Epoch Rolling Composite (rComp)")
    axes[1, 0].set_ylabel("rComp"); axes[1, 0].set_xlabel("Epoch"); axes[1, 0].grid(alpha=0.3); axes[1, 0].legend(fontsize=8)
    axes[1, 1].set_title("Pooled Validation PR-AUC")
    axes[1, 1].set_ylabel("PR-AUC"); axes[1, 1].set_xlabel("Epoch"); axes[1, 1].grid(alpha=0.3); axes[1, 1].legend(fontsize=8)
    plt.tight_layout()
    fig.savefig(FIG_DIR / "01_a5_vs_a1_a3_a6_learning_curves.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    # Fig 2: Per-seed A5 detailed curves (BCE/Dice split, Gap, LR, best_epoch marker)
    fig, axes = plt.subplots(1, 3, figsize=(17.5, 4.8))
    for i, s in enumerate(SEEDS):
        h = pd.read_csv(EXP_DIRS["A5"] / "histories" / f"seed_{s}_history.csv")
        be = int(a5_val_json["per_seed"][str(s)]["best_epoch"])
        ax = axes[i]
        ax.plot(h["epoch"], h["train_bce"], color="#2563eb", ls="-", lw=1.7, label="Train BCE")
        ax.plot(h["epoch"], h["val_bce"], color="#2563eb", ls="--", lw=1.7, label="Val BCE")
        ax.plot(h["epoch"], h["train_dice_loss"], color="#dc2626", ls="-", lw=1.7, label="Train Dice Loss")
        ax.plot(h["epoch"], h["val_dice_loss"], color="#dc2626", ls="--", lw=1.7, label="Val Dice Loss")
        ax.axvline(be, color="#16a34a", ls=":", lw=2.0, label=f"Best ep={be}")
        # Mark LR drops
        for ep_lr in h.loc[h["next_lr"] < h["lr"], "epoch"].tolist():
            ax.axvline(ep_lr, color="#64748b", ls="-.", lw=0.9, alpha=0.6)
        ax.set_title(f"A5 Seed {s}: BCE vs Dice Loss Decomposition")
        ax.set_xlabel("Epoch"); ax.set_ylabel("Loss Component"); ax.grid(alpha=0.3); ax.legend(fontsize=7.5)
    plt.tight_layout()
    fig.savefig(FIG_DIR / "02_a5_per_seed_bce_dice_decomposition.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    # Fig 3: A5 Seed-specific Threshold Sweeps, PR Curves, and Reliability Diagrams
    fig, axes = plt.subplots(1, 3, figsize=(17.5, 4.8))
    scol = {42: "#2563eb", 123: "#16a34a", 2024: "#dc2626"}
    for s in SEEDS:
        ve = a5_val_json["per_seed"][str(s)]
        g = pd.DataFrame(ve["threshold_grid"])
        ts = float(ve["selected_threshold"])
        ds = float(ve["metrics_at_selected_threshold"]["dice"])
        axes[0].plot(g["threshold"], g["dice"], color=scol[s], lw=2.1, label=f"S{s} (τ*={ts:.2f}, D={ds:.4f})")
        axes[0].scatter([ts], [ds], color=scol[s], s=55, zorder=5)
        r_c, p_c, ap_v = a5_seed_pr_curves[str(s)]
        axes[1].plot(r_c, p_c, color=scol[s], lw=2.0, label=f"S{s} (AP={ap_v:.4f})")
        bins = [b for b in a5_seed_cal[str(s)]["bins"] if b["count"] > 0]
        axes[2].plot([b["mean_prob"] for b in bins], [b["pos_rate"] for b in bins], "o-", color=scol[s], lw=1.8,
                     label=f"S{s} (ECE={a5_seed_cal[str(s)]['ece_10']:.3f}, Brier={a5_seed_cal[str(s)]['brier']:.3f})")
    axes[0].set_title("A5 Validation Dice vs. Threshold τ (Plateaus)")
    axes[0].set_xlabel("Threshold τ"); axes[0].set_ylabel("Pooled Val Dice"); axes[0].set_ylim(0.75, 0.88); axes[0].grid(alpha=0.3); axes[0].legend(fontsize=8)
    axes[1].set_title("A5 Validation Precision–Recall Curves")
    axes[1].set_xlabel("Recall"); axes[1].set_ylabel("Precision"); axes[1].set_xlim(0, 1); axes[1].set_ylim(0, 1.02); axes[1].grid(alpha=0.3); axes[1].legend(fontsize=8)
    axes[2].plot([0, 1], [0, 1], "--", color="#64748b", lw=1.1, label="Perfect calibration")
    axes[2].set_title("A5 Validation Reliability Diagrams (10-Bin)")
    axes[2].set_xlabel("Mean Predicted Probability"); axes[2].set_ylabel("Observed Burned Fraction"); axes[2].grid(alpha=0.3); axes[2].legend(fontsize=7.5)
    plt.tight_layout()
    fig.savefig(FIG_DIR / "03_a5_threshold_pr_calibration.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    # Fig 4: Architecture Diagnostics — FiLM γ/β spreads, TriContextFusion weight shares, and inference perturbation deltas
    fig, axes = plt.subplots(1, 3, figsize=(18.0, 4.9))
    lvls = np.arange(5)
    x_off = {42: -0.14, 123: 0.0, 2024: 0.14}
    for s in SEEDS:
        b_int = a5_internals[str(s)]["best"]
        axes[0].errorbar(lvls + x_off[s], [b_int[f"L{l}"]["gamma_mean"] for l in range(5)],
                         yerr=[b_int[f"L{l}"]["gamma_std"] for l in range(5)], fmt="o-", capsize=3, color=scol[s], label=f"S{s} γ (best)")
    axes[0].axhline(1.0, color="#64748b", ls=":", lw=1.2)
    axes[0].set_xticks(lvls); axes[0].set_xticklabels([f"L{l}" for l in range(5)])
    axes[0].set_title("A5 FiLM γ Mean ± Std Across Scales (Val, Best)")
    axes[0].set_ylabel("γ"); axes[0].grid(alpha=0.3); axes[0].legend(fontsize=8)

    # Mean TriContextFusion weight-norm share across 3 seeds
    mt = [np.mean([tri_weight_shares[str(s)][f"L{l}"]["f_temp_share"] for s in SEEDS]) for l in range(5)]
    mf = [np.mean([tri_weight_shares[str(s)][f"L{l}"]["f_film_share"] for s in SEEDS]) for l in range(5)]
    mw = [np.mean([tri_weight_shares[str(s)][f"L{l}"]["f_ws_share"] for s in SEEDS]) for l in range(5)]
    axes[1].bar(lvls, mt, label="f_temp weight share", color="#2563eb")
    axes[1].bar(lvls, mf, bottom=mt, label="f_film weight share", color="#16a34a")
    axes[1].bar(lvls, mw, bottom=np.array(mt) + np.array(mf), label="f_ws weight share", color="#f59e0b")
    axes[1].set_xticks(lvls); axes[1].set_xticklabels([f"L{l}" for l in range(5)])
    axes[1].set_title("TriContextFusion 1×1 Conv Weight-Norm Share")
    axes[1].set_ylabel("Normalized L2 Norm Share"); axes[1].set_ylim(0, 1.05); axes[1].legend(fontsize=8)

    # Inference-time perturbation probe deltas (mean across 3 seeds)
    pmodes = ["zero_ws", "neutral_film", "neutral_both"]
    p_labels = ["Zero f_ws\n(no watershed)", "Neutral FiLM\n(γ=1, β=0)", "Neutral Both\n(temporal only)"]
    x = np.arange(len(pmodes))
    dp_m = [np.mean([sensitivity_probes[str(s)][pm]["delta_pooled_pr_auc"] for s in SEEDS]) for pm in pmodes]
    dm_m = [np.mean([sensitivity_probes[str(s)][pm]["delta_macro_obs_pr_auc"] for s in SEEDS]) for pm in pmodes]
    axes[2].bar(x - 0.18, dp_m, width=0.35, label="Δ Pooled PR-AUC", color="#2563eb")
    axes[2].bar(x + 0.18, dm_m, width=0.35, label="Δ Macro Obs PR-AUC", color="#dc2626")
    axes[2].axhline(0, color="#64748b", ls=":", lw=1.1)
    axes[2].set_xticks(x); axes[2].set_xticklabels(p_labels, fontsize=8.5)
    axes[2].set_title("A5 Inference-Time Component Sensitivity (Val)")
    axes[2].set_ylabel("Δ PR-AUC vs. Intact A5"); axes[2].grid(axis="y", alpha=0.3); axes[2].legend(fontsize=8)
    plt.tight_layout()
    fig.savefig(FIG_DIR / "04_a5_architecture_film_watershed_diagnostics.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    # Fig 5: Event-level variance & size-bin performance (34 observable val events)
    obs_df = ev_df[ev_df["observable"]].copy()
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.0))
    sc = axes[0].scatter(np.log10(obs_df["pos_px"].clip(lower=1)), obs_df["a5_mean_pr_auc"], c=obs_df["a5_std_pr_auc"], cmap="plasma", s=60, edgecolor="k", lw=0.4)
    plt.colorbar(sc, ax=axes[0], label="A5 PR-AUC Seed Std")
    axes[0].set_xlabel("log10(Valid Burned Pixels)"); axes[0].set_ylabel("A5 3-Seed Mean Event PR-AUC")
    axes[0].set_title("A5 Event PR-AUC vs. Fire Size (34 Observable Val Events)"); axes[0].grid(alpha=0.3)

    bins_order = ["small (<1k)", "medium (1k–50k)", "large (>=50k)"]
    x_b = np.arange(len(bins_order))
    for offset, (col_m, lbl, clr) in enumerate([
        ("a1_mean_pr_auc", "A1", "#2563eb"),
        ("a3_mean_pr_auc", "A3", "#16a34a"),
        ("a5_mean_pr_auc", "A5", "#dc2626"),
        ("a6_mean_pr_auc", "A6", "#7c3aed"),
    ]):
        vals = [obs_df.loc[obs_df["fire_size_bin"] == b, col_m].mean() for b in bins_order]
        axes[1].bar(x_b + (offset - 1.5) * 0.19, vals, width=0.18, label=lbl, color=clr)
    counts = [int((obs_df["fire_size_bin"] == b).sum()) for b in bins_order]
    axes[1].set_xticks(x_b); axes[1].set_xticklabels([f"{b}\n(n={c})" for b, c in zip(bins_order, counts)])
    axes[1].set_ylabel("Mean Event PR-AUC"); axes[1].set_ylim(0, 1.0)
    axes[1].set_title("Val Event PR-AUC by Fire Size: A1 vs A3 vs A5 vs A6"); axes[1].grid(axis="y", alpha=0.3); axes[1].legend(fontsize=8)
    plt.tight_layout()
    fig.savefig(FIG_DIR / "05_a5_event_size_and_variance_val.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    print(f"\n[DONE] Read-only diagnostic outputs saved to {OUT_DIR}", flush=True)


if __name__ == "__main__":
    main()
