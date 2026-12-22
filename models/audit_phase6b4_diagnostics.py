"""Phase 6B.4 — Read-Only Root-Cause Diagnostic Audit (Investigations A, B, C).

Strict rules:
  - READ-ONLY: zero training, zero dataset/label/checkpoint/config edits.
  - Train + Validation splits ONLY (test split HARD-BLOCKED, never accessed!).
  - Saves all outputs under results/phase6b4_diagnostic_audit/.
"""

from __future__ import annotations

import csv
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import rasterio
import torch
from torch.utils.data import DataLoader

PROJ = Path("/Users/pragya/Downloads/Papers major/wildfire_project")
sys.path.insert(0, str(PROJ / "models"))

from multi_task_unet import build_from_config  # noqa: E402
from wildfire_datasets import FlogaS2Dataset  # noqa: E402

DATA_ROOT = PROJ / "datasets" / "phase5_patches"
NORM_PATH = DATA_ROOT / "norm_stats.json"
CFG_PATH = PROJ / "models" / "multi_task_unet_config.json"
MANIFEST_CSV = PROJ / "results" / "phase5b_patch_manifest.csv"
FQ_JSON = PROJ / "results" / "floga_phase1_quality.json"
RUNS_DIR = PROJ / "results" / "phase6b3_runs"
STAGE3_DIR = PROJ / "results" / "phase6b3_stage3"
OUT_DIR = PROJ / "results" / "phase6b4_diagnostic_audit"

SCL_BAD = np.array([0, 1, 3, 8, 9, 10], dtype=np.uint8)
SCL_CLOUD_SHADOW = np.array([3, 8, 9, 10], dtype=np.uint8)
S2_9 = ["B02", "B03", "B04", "B05", "B06", "B07", "B8A", "B11", "B12"]

VAL_EVENTS = [
    "2017/499999_8",
    "2021/869091_219",
    "2020/786775_345",
    "2020/794018_404",
    "2020/743489_37",
]
DIFFICULT_60M = ["2017/499999_8", "2021/869091_219", "2020/786775_345"]
CLOUD_EV = "2020/743489_37"


def exact_ap(y: np.ndarray, s: np.ndarray) -> Optional[float]:
    tp = int(y.sum())
    if tp == 0 or y.size == 0:
        return None
    o = np.argsort(-s, kind="mergesort")
    ys, ss = y[o], s[o]
    d = np.where(np.diff(ss) != 0)[0]
    ti = np.r_[d, ys.size - 1]
    tps = np.cumsum(ys, dtype=np.int64)[ti]
    fps = (ti + 1) - tps
    p = tps / (tps + fps)
    r = tps / float(tp)
    return float(np.sum(np.diff(np.r_[0.0, r]) * p))


def safe_nd(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    den = a + b
    out = np.full(a.shape, np.nan, dtype=np.float32)
    ok = np.isfinite(den) & (np.abs(den) > 1e-6)
    out[ok] = (a[ok] - b[ok]) / den[ok]
    return np.clip(out, -1.0, 1.0)


def dist_to_mask_fast(target_mask: np.ndarray, query_mask: np.ndarray, max_r: int = 15) -> np.ndarray:
    """Pure-NumPy Chebyshev/Euclidean distance (capped at max_r+1) from query pixels to nearest target pixel."""
    if not np.any(query_mask):
        return np.array([], dtype=np.float32)
    if not np.any(target_mask):
        return np.full(int(query_mask.sum()), float(max_r + 1), dtype=np.float32)
    qy, qx = np.where(query_mask)
    ty, tx = np.where(target_mask)
    # Chunked exact Euclidean min distance (safe even for large rasters)
    out = np.full(qy.size, float(max_r + 1), dtype=np.float32)
    for i in range(0, qy.size, 256):
        dy = qy[i:i+256, None] - ty[None, :]
        dx = qx[i:i+256, None] - tx[None, :]
        dmin = np.sqrt(np.min(dy * dy + dx * dx, axis=1))
        out[i:i+256] = np.minimum(dmin, float(max_r + 1))
    return out


def connected_components_4(mask: np.ndarray) -> List[int]:
    """Pure-NumPy/Python BFS 4-connected component pixel sizes (handles small burn masks cleanly)."""
    ys, xs = np.where(mask)
    pts = set(zip(ys.tolist(), xs.tolist()))
    sizes: List[int] = []
    while pts:
        seed = pts.pop()
        stack = [seed]
        cnt = 0
        while stack:
            y, x = stack.pop()
            cnt += 1
            for ny, nx in ((y - 1, x), (y + 1, x), (y, x - 1), (y, x + 1)):
                if (ny, nx) in pts:
                    pts.remove((ny, nx))
                    stack.append((ny, nx))
        sizes.append(cnt)
    return sorted(sizes, reverse=True)


def investigation_a(ev_map: Dict, mf: pd.DataFrame) -> Dict:
    print("\n=== INVESTIGATION A: EVENT-LEVEL RAW RASTER & SPECTRAL AUDIT (VAL + TRAIN SUMMARY) ===")
    val_mf = mf[(mf["dataset"] == "floga_s2") & (mf["split"] == "val")].copy()
    tr_mf = mf[(mf["dataset"] == "floga_s2") & (mf["split"] == "train")].copy()

    # Load FLOGA annotation CSV/JSON if available for exact fire/acquisition dates
    ann_meta = {}
    for p in sorted((PROJ / "datasets" / "floga").rglob("*.csv")):
        if "info" in p.name.lower() or "meta" in p.name.lower() or "data" in p.name.lower():
            try:
                adf = pd.read_csv(p)
                ann_meta[p.name] = {"cols": list(adf.columns), "rows": len(adf)}
            except Exception:
                pass

    results = {"val_events": {}, "train_events_dnbr": {}, "annotation_files_found": ann_meta}
    dnbr_plot_data = {}

    for ev in VAL_EVENTS:
        e = ev_map[ev]
        d = Path(e["dir"])
        st = "20" if "sen2_20" in e["collection"] else "60"
        p_bef = sorted(d.glob(f"*SEN2_2a_{st}_before.tiff"))[0]
        p_aft = sorted(d.glob(f"*SEN2_2a_{st}_after.tiff"))[0]
        p_lbl = sorted(d.glob(f"*SEN2_2a_{st}_label.tiff"))[0]
        p_cb = sorted(d.glob(f"*SEN2_2a_cloud_mask_{st}_before.tiff"))[0]
        p_ca = sorted(d.glob(f"*SEN2_2a_cloud_mask_{st}_after.tiff"))[0]
        p_sb = sorted(d.glob(f"*SEN2_2a_{st}_sea_mask_before.tiff"))[0]
        p_sa = sorted(d.glob(f"*SEN2_2a_{st}_sea_mask_after.tiff"))[0]

        with rasterio.open(p_bef) as sb, rasterio.open(p_aft) as sa, \
             rasterio.open(p_lbl) as sl, rasterio.open(p_cb) as scb, \
             rasterio.open(p_ca) as sca, rasterio.open(p_sb) as ssb, rasterio.open(p_sa) as ssa:
            H, W = sl.height, sl.width
            res_m = round(float(sl.res[0]) * 111320.0, 1)
            raw_b = sb.read([list(sb.descriptions).index(n) + 1 for n in S2_9])
            raw_a = sa.read([list(sa.descriptions).index(n) + 1 for n in S2_9])
            lbl = sl.read(1)
            cb = scb.read(1); ca = sca.read(1)
            sea = (ssb.read(1) != 0) | (ssa.read(1) != 0)
            tags_b, tags_a = dict(sb.tags()), dict(sa.tags())
            bounds = [round(float(x), 5) for x in (sl.bounds.left, sl.bounds.bottom, sl.bounds.right, sl.bounds.top)]

        nd_b = np.any(raw_b == 65535, axis=0) | np.all(raw_b == 0, axis=0)
        nd_a = np.any(raw_a == 65535, axis=0) | np.all(raw_a == 0, axis=0)
        nd_any = nd_b | nd_a
        cld_b = np.isin(cb, [8, 9, 10]); shd_b = (cb == 3)
        cld_a = np.isin(ca, [8, 9, 10]); shd_a = (ca == 3)
        bad_b = np.isin(cb, SCL_BAD); bad_a = np.isin(ca, SCL_BAD)
        vf = (~nd_any) & (~bad_b) & (~bad_a) & (~sea) & (lbl != 2)

        img_b = raw_b.astype(np.float32) * 0.0001
        img_a = raw_a.astype(np.float32) * 0.0001
        nbr_b = safe_nd(img_b[6], img_b[8]); nbr_a = safe_nd(img_a[6], img_a[8])
        ndvi_b = safe_nd(img_b[6], img_b[2]); ndvi_a = safe_nd(img_a[6], img_a[2])
        dnbr = nbr_b - nbr_a
        dndvi = ndvi_b - ndvi_a

        g_mf = val_mf[val_mf["event_id"] == ev]
        n_total_px = H * W
        m1_val = vf & (lbl == 1)
        m0_val = vf & (lbl == 0)

        entry = {
            "collection": e["collection"],
            "raster_hw": [H, W],
            "approx_res_m": res_m,
            "bounds_lonlat": bounds,
            "filenames": {"before": p_bef.name, "after": p_aft.name, "label": p_lbl.name},
            "geotiff_tags": {"before": tags_b, "after": tags_a},
            "metadata_from_phase1": {k: e[k] for k in e if k in ("year", "fire_id", "dates", "pre_date", "post_date", "collection")},
            "patches": {
                "total_grid": int(len(g_mf)),
                "valid_gt0": int((g_mf["valid_px"] > 0).sum()),
                "empty_valid": int((g_mf["valid_px"] == 0).sum()),
                "pos_patches": int((g_mf["is_positive"] == 1).sum()),
            },
            "raw_pixel_counts": {
                "total_px": int(n_total_px),
                "label_0": int((lbl == 0).sum()),
                "label_1": int((lbl == 1).sum()),
                "label_2_other_fire": int((lbl == 2).sum()),
                "sea_any": int(sea.sum()),
                "nodata_any": int(nd_any.sum()),
                "cloud_before_pct": round(100.0 * cld_b.sum() / n_total_px, 2),
                "shadow_before_pct": round(100.0 * shd_b.sum() / n_total_px, 2),
                "cloud_after_pct": round(100.0 * cld_a.sum() / n_total_px, 2),
                "shadow_after_pct": round(100.0 * shd_a.sum() / n_total_px, 2),
                "nodata_pct": round(100.0 * nd_any.sum() / n_total_px, 2),
                "sea_pct": round(100.0 * sea.sum() / n_total_px, 2),
                "label_2_pct": round(100.0 * (lbl == 2).sum() / n_total_px, 2),
                "valid_px": int(vf.sum()),
                "valid_pct": round(100.0 * vf.sum() / n_total_px, 2),
                "valid_pos_px": int(m1_val.sum()),
                "valid_neg_px": int(m0_val.sum()),
            },
            "scl_on_raw_label1": {},
            "spatial_label1": {},
            "spectral_separability": {},
        }

        if (lbl == 1).sum() > 0:
            ub, uc = np.unique(cb[lbl == 1], return_counts=True)
            ua, uca = np.unique(ca[lbl == 1], return_counts=True)
            entry["scl_on_raw_label1"] = {
                "before": {int(k): int(v) for k, v in zip(ub, uc)},
                "after": {int(k): int(v) for k, v in zip(ua, uca)},
                "pct_valid_after_mask": round(100.0 * m1_val.sum() / max(1, int((lbl == 1).sum())), 2),
            }
            ys, xs = np.where(lbl == 1)
            comps_raw = connected_components_4(lbl == 1)
            entry["spatial_label1"] = {
                "raw_bbox_y": [int(ys.min()), int(ys.max())],
                "raw_bbox_x": [int(xs.min()), int(xs.max())],
                "raw_span_hw": [int(ys.max() - ys.min() + 1), int(xs.max() - xs.min() + 1)],
                "raw_num_components": len(comps_raw),
                "raw_top5_comp_sizes": comps_raw[:5],
            }
            if np.any(m1_val):
                ysv, xsv = np.where(m1_val)
                comps_val = connected_components_4(m1_val)
                entry["spatial_label1"].update({
                    "valid_bbox_y": [int(ysv.min()), int(ysv.max())],
                    "valid_bbox_x": [int(xsv.min()), int(xsv.max())],
                    "valid_num_components": len(comps_val),
                    "valid_top5_comp_sizes": comps_val[:5],
                    "valid_touches_image_edge": bool(ysv.min() == 0 or xsv.min() == 0 or ysv.max() == H - 1 or xsv.max() == W - 1),
                    "valid_dist_to_cloud_shadow_median_px": round(float(np.median(dist_to_mask_fast(cld_b | shd_b | cld_a | shd_a, m1_val, max_r=30))), 2),
                })

        if np.any(m1_val) and np.any(m0_val):
            d1 = dnbr[m1_val]; d1 = d1[np.isfinite(d1)]
            d0 = dnbr[m0_val]; d0 = d0[np.isfinite(d0)]
            n1 = dndvi[m1_val]; n1 = n1[np.isfinite(n1)]
            n0 = dndvi[m0_val]; n0 = n0[np.isfinite(n0)]
            cd_dnbr = float((d1.mean() - d0.mean()) / (np.sqrt(0.5 * (d1.var() + d0.var())) + 1e-8))
            cd_dndvi = float((n1.mean() - n0.mean()) / (np.sqrt(0.5 * (n1.var() + n0.var())) + 1e-8))
            ap_dnbr = exact_ap(np.r_[np.ones(d1.size, np.uint8), np.zeros(d0.size, np.uint8)], np.r_[d1, d0])
            # Also check SWIR2 diff (B12_after - B12_before)
            sw1 = img_a[8, m1_val] - img_b[8, m1_val]
            sw0 = img_a[8, m0_val] - img_b[8, m0_val]
            cd_swir2 = float((sw1.mean() - sw0.mean()) / (np.sqrt(0.5 * (sw1.var() + sw0.var())) + 1e-8))
            prev = float(d1.size / (d1.size + d0.size))
            entry["spectral_separability"] = {
                "dnbr_pos_mean": round(float(d1.mean()), 4), "dnbr_pos_std": round(float(d1.std()), 4),
                "dnbr_pos_median": round(float(np.median(d1)), 4),
                "dnbr_pos_p10": round(float(np.percentile(d1, 10)), 4),
                "dnbr_pos_p90": round(float(np.percentile(d1, 90)), 4),
                "dnbr_neg_mean": round(float(d0.mean()), 4), "dnbr_neg_std": round(float(d0.std()), 4),
                "dnbr_neg_median": round(float(np.median(d0)), 4),
                "dnbr_neg_p99": round(float(np.percentile(d0, 99)), 4),
                "nbr_pre_pos_mean": round(float(np.nanmean(nbr_b[m1_val])), 4),
                "nbr_post_pos_mean": round(float(np.nanmean(nbr_a[m1_val])), 4),
                "cohen_d_dnbr": round(cd_dnbr, 3),
                "cohen_d_dndvi": round(cd_dndvi, 3),
                "cohen_d_delta_swir2": round(cd_swir2, 3),
                "raw_dnbr_pr_auc": round(ap_dnbr, 6),
                "prevalence_baseline": round(prev, 6),
                "raw_dnbr_lift_vs_random": round(ap_dnbr / max(1e-9, prev), 2),
            }
            dnbr_plot_data[ev] = (d1, d0[:50000] if d0.size > 50000 else d0)
        elif np.any(m0_val):
            d0 = dnbr[m0_val]; d0 = d0[np.isfinite(d0)]
            entry["spectral_separability"] = {
                "dnbr_neg_mean": round(float(d0.mean()), 4),
                "dnbr_neg_std": round(float(d0.std()), 4),
                "dnbr_neg_p99": round(float(np.percentile(d0, 99)), 4),
                "note": "zero_valid_pos_pixels_due_to_cloud_occlusion",
            }

        results["val_events"][ev] = entry
        sp = entry["spectral_separability"]
        print(
            f"  {ev:16s} ({st}m, {H}x{W}) valid={vf.sum():,} ({entry['raw_pixel_counts']['valid_pct']}%) | "
            f"pos={m1_val.sum():,}/{int((lbl==1).sum()):,} raw | cldA={entry['raw_pixel_counts']['cloud_after_pct']}% | "
            f"dNBR_d={sp.get('cohen_d_dnbr')} | raw_dNBR_AP={sp.get('raw_dnbr_pr_auc')} (lift={sp.get('raw_dnbr_lift_vs_random')}x)"
        )

    # Also compute dNBR Cohen's d for all 9 TRAIN events (for comparison — NO test!)
    for ev, g in tr_mf.groupby("event_id"):
        d1_l, d0_l = [], []
        for _, r in g.iterrows():
            with np.load(r["path"], allow_pickle=False) as z:
                vm, lbl, dn = z["valid_mask"], z["label"], z["dnbr"]
            if np.any(vm & (lbl == 1)): d1_l.append(dn[vm & (lbl == 1)])
            if np.any(vm & (lbl == 0)): d0_l.append(dn[vm & (lbl == 0)])
        d1 = np.concatenate(d1_l); d0 = np.concatenate(d0_l)
        d1 = d1[np.isfinite(d1)]; d0 = d0[np.isfinite(d0)]
        cd = float((d1.mean() - d0.mean()) / (np.sqrt(0.5 * (d1.var() + d0.var())) + 1e-8))
        results["train_events_dnbr"][ev] = {
            "sensor": g["sensor"].iloc[0], "pos_patches": int((g["is_positive"] == 1).sum()),
            "pos_px": int(d1.size), "dnbr_pos_mean": round(float(d1.mean()), 4),
            "dnbr_neg_mean": round(float(d0.mean()), 4), "cohen_d_dnbr": round(cd, 3),
        }
        print(f"  [TRAIN] {ev:16s} ({g['sensor'].iloc[0]:14s}) pos_px={d1.size:6,d} dNBR pos={d1.mean():+.3f} neg={d0.mean():+.3f} d={cd:+.2f}")

    # Plot dNBR distributions for the 4 burn-present validation events
    fig, axes = plt.subplots(2, 2, figsize=(12.2, 8.0), dpi=140)
    for ax, ev in zip(axes.flatten(), ["2017/499999_8", "2021/869091_219", "2020/786775_345", "2020/794018_404"]):
        d1, d0 = dnbr_plot_data[ev]
        sp = results["val_events"][ev]["spectral_separability"]
        bins = np.linspace(-0.35, 0.70, 55)
        ax.hist(d0, bins=bins, density=True, alpha=0.55, label=f"Unburned (n={results['val_events'][ev]['raw_pixel_counts']['valid_neg_px']:,})", color="steelblue")
        ax.hist(d1, bins=bins, density=True, alpha=0.65, label=f"Burned label=1 (n={d1.size:,})", color="crimson")
        ax.set_title(f"{ev} ({results['val_events'][ev]['approx_res_m']:.0f}m) | Cohen's d={sp['cohen_d_dnbr']:+.2f} | raw dNBR AP={sp['raw_dnbr_pr_auc']:.4f}")
        ax.set_xlabel("dNBR (NBR_pre - NBR_post)"); ax.set_ylabel("Density")
        ax.grid(True, alpha=0.3); ax.legend(fontsize=8)
    fig.suptitle("Phase 6B.4 Investigation A — Optical dNBR Separability on FLOGA Validation Events", fontsize=12)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "inv_a_dnbr_separability.png", dpi=140)
    plt.close(fig)
    return results


def investigation_b(mf: pd.DataFrame) -> Dict:
    print("\n=== INVESTIGATION B: OVERFITTING, POSITIVE-PATCH OVERLAP & SEED VARIABILITY ===")
    tr_pos = mf[(mf["dataset"] == "floga_s2") & (mf["split"] == "train") & (mf["is_positive"] == 1)].copy()
    # Compute exact pairwise spatial pixel overlap among stride-128 / fire-centered positive patches inside each train event!
    ev_overlap = {}
    tot_raw_pos_px = 0
    tot_unique_pos_px = 0
    for ev, g in tr_pos.groupby("event_id"):
        # Use stored y0, x0 inside npz
        coords = []
        burn_coords = set()
        for _, r in g.iterrows():
            with np.load(r["path"], allow_pickle=False) as z:
                y0, x0 = int(z["y0"]), int(z["x0"])
                m = z["valid_mask"] & (z["label"] == 1)
                ys, xs = np.where(m)
                for y, x in zip((ys + y0).tolist(), (xs + x0).tolist()):
                    burn_coords.add((y, x))
                coords.append((y0, x0))
        sum_px = int(g["burned_px"].sum())
        uniq_px = len(burn_coords)
        dup_factor = sum_px / max(1, uniq_px)
        tot_raw_pos_px += sum_px
        tot_unique_pos_px += uniq_px
        ev_overlap[ev] = {
            "sensor": g["sensor"].iloc[0],
            "pos_patches": int(len(g)),
            "sum_burned_px_in_patches": sum_px,
            "unique_burned_px": uniq_px,
            "duplication_factor": round(dup_factor, 2),
        }
        print(f"  [TRAIN OVERLAP] {ev:16s} pos_patches={len(g):2d} sum_px={sum_px:6,d} unique_px={uniq_px:6,d} dup={dup_factor:.2f}x")

    # Compare S1, A1, A2, A3
    runs = {
        "S1_strat_pos1": RUNS_DIR / "S1_strat_pos1",
        "A1_d4_seed42": STAGE3_DIR / "A1_d4_seed42",
        "A2_d4_seed123": STAGE3_DIR / "A2_d4_seed123",
        "A3_d4_seed2024": STAGE3_DIR / "A3_d4_seed2024",
    }
    comp = {}
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.7), dpi=140)
    for name, rdir in runs.items():
        df = pd.read_csv(rdir / "training_history.csv")
        vm = json.loads((rdir / "validation_metrics.json").read_text())
        cfg = json.loads((rdir / "training_config.json").read_text())
        dgap = df["val_dice_loss_pos_batches"] - df["train_dice_loss_pos_batches"]
        # Overfitting onset heuristic: first epoch where DiceL gap > 0.05 for 2 consecutive epochs
        onset = None
        for i in range(1, len(dgap)):
            if dgap.iloc[i - 1] > 0.05 and dgap.iloc[i] > 0.05:
                onset = int(df.loc[i - 1, "epoch"])
                break
        comp[name] = {
            "epochs": int(len(df)),
            "stop_reason": cfg["stop_reason"],
            "best_pr_ep": int(vm["best_pr_auc_checkpoint"]["epoch"]),
            "best_macro_ep": int(vm["best_macro_pr_auc_checkpoint"]["epoch"]),
            "train_pr_best_ep": round(float(df.loc[df["epoch"] == vm["best_pr_auc_checkpoint"]["epoch"], "train_pr_auc"].iloc[0]), 6),
            "train_pr_final": round(float(df["train_pr_auc"].iloc[-1]), 6),
            "val_pr_best": float(vm["best_pr_auc_checkpoint"]["at_best_thr"]["pooled"]["pr_auc"]),
            "val_macro_best_pr_ckpt": float(vm["best_pr_auc_checkpoint"]["at_best_thr"]["macro_4event_pr_auc"]),
            "val_macro_best_macro_ckpt": float(vm["best_macro_pr_auc_checkpoint"]["at_best_thr"]["macro_4event_pr_auc"]),
            "val_20m_best": float(vm["best_pr_auc_checkpoint"]["at_best_thr"]["res_20m"]["pr_auc"]),
            "val_786775_best_pr_ckpt": float(vm["best_pr_auc_checkpoint"]["at_best_thr"]["per_event"]["2020/786775_345"]["pr_auc"]),
            "val_786775_best_macro_ckpt": float(vm["best_macro_pr_auc_checkpoint"]["at_best_thr"]["per_event"]["2020/786775_345"]["pr_auc"]),
            "pr_gap_best_ep": round(float(df.loc[df["epoch"] == vm["best_pr_auc_checkpoint"]["epoch"], "train_pr_auc"].iloc[0] - vm["best_pr_auc_checkpoint"]["at_best_thr"]["pooled"]["pr_auc"]), 6),
            "dice_gap_best_ep": round(float(dgap.loc[df["epoch"] == vm["best_pr_auc_checkpoint"]["epoch"]].iloc[0]), 6),
            "dice_gap_final": round(float(dgap.iloc[-1]), 6),
            "dice_gap_max": round(float(dgap.max()), 6),
            "dice_gap_onset_gt005_ep": onset,
            "bce_gap_final": round(float((df["val_bce_weighted"] - df["train_bce_weighted"]).iloc[-1]), 6),
            "val_pr_post5_std": round(float(df["val_pooled_pr_auc"].iloc[4:].std()), 6),
            "val_macro_post5_std": round(float(df["val_macro_4event_pr_auc"].iloc[4:].std()), 6),
            "total_pos_patch_exposures": int(len(df) * 52),
            "exposures_per_unique_pos_patch": int(len(df)),
        }
        axes[0].plot(df["epoch"], df["train_pr_auc"] - df["val_pooled_pr_auc"], lw=1.7, label=f"{name} (best={comp[name]['pr_gap_best_ep']:.3f})")
        axes[1].plot(df["epoch"], dgap, lw=1.7, label=f"{name} (onset={onset})")

    axes[0].set_title("PR-AUC Gap (Train Online - Val Pooled)")
    axes[0].set_xlabel("Epoch"); axes[0].set_ylabel("PR-AUC Gap"); axes[0].grid(True, alpha=0.3); axes[0].legend(fontsize=8)
    axes[1].axhline(0.05, color="red", ls=":", lw=1.0, label="0.05 onset guide")
    axes[1].set_title("Positive-Batch Soft Dice Loss Gap (Val - Train)")
    axes[1].set_xlabel("Epoch"); axes[1].set_ylabel("Dice Loss Gap"); axes[1].grid(True, alpha=0.3); axes[1].legend(fontsize=8)
    fig.suptitle("Phase 6B.4 Investigation B — Overfitting Gaps (S1 vs. D4 Seeds 42/123/2024)", fontsize=11.5)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "inv_b_overfitting_gaps.png", dpi=140)
    plt.close(fig)

    print(f"  TOTAL TRAIN POSITIVE PX: sum_in_patches={tot_raw_pos_px:,} vs UNIQUE={tot_unique_pos_px:,} -> OVERALL DUP={tot_raw_pos_px/max(1,tot_unique_pos_px):.2f}x!")
    return {
        "train_pos_patch_overlap": ev_overlap,
        "overall_pos_px_sum_in_patches": tot_raw_pos_px,
        "overall_pos_px_unique": tot_unique_pos_px,
        "overall_duplication_factor": round(tot_raw_pos_px / max(1, tot_unique_pos_px), 2),
        "runs_comparison": comp,
    }


def investigation_c(ev_map: Dict, mf: pd.DataFrame) -> Dict:
    print("\n=== INVESTIGATION C: CLOUD-ONLY EVENT 2020/743489_37 FALSE-POSITIVE FORENSICS ===")
    e = ev_map[CLOUD_EV]
    d = Path(e["dir"])
    p_bef = sorted(d.glob("*SEN2_2a_60_before.tiff"))[0]
    p_aft = sorted(d.glob("*SEN2_2a_60_after.tiff"))[0]
    p_lbl = sorted(d.glob("*SEN2_2a_60_label.tiff"))[0]
    p_cb = sorted(d.glob("*SEN2_2a_cloud_mask_60_before.tiff"))[0]
    p_ca = sorted(d.glob("*SEN2_2a_cloud_mask_60_after.tiff"))[0]
    p_sb = sorted(d.glob("*SEN2_2a_60_sea_mask_before.tiff"))[0]
    p_sa = sorted(d.glob("*SEN2_2a_60_sea_mask_after.tiff"))[0]

    with rasterio.open(p_bef) as sb, rasterio.open(p_aft) as sa, \
         rasterio.open(p_lbl) as sl, rasterio.open(p_cb) as scb, \
         rasterio.open(p_ca) as sca, rasterio.open(p_sb) as ssb, rasterio.open(p_sa) as ssa:
        H, W = sl.height, sl.width
        lbl = sl.read(1); cb = scb.read(1); ca = sca.read(1)
        sea = (ssb.read(1) != 0) | (ssa.read(1) != 0)
        raw_b = sb.read([list(sb.descriptions).index(n) + 1 for n in S2_9])
        raw_a = sa.read([list(sa.descriptions).index(n) + 1 for n in S2_9])

    nd = np.any(raw_b == 65535, axis=0) | np.any(raw_a == 65535, axis=0) | np.all(raw_b == 0, axis=0) | np.all(raw_a == 0, axis=0)
    cld_shd_any = np.isin(cb, SCL_CLOUD_SHADOW) | np.isin(ca, SCL_CLOUD_SHADOW)
    bad_scl = np.isin(cb, SCL_BAD) | np.isin(ca, SCL_BAD)
    vf = (~nd) & (~bad_scl) & (~sea) & (lbl != 2)

    img_b = raw_b.astype(np.float32) * 0.0001
    img_a = raw_a.astype(np.float32) * 0.0001
    dnbr = safe_nd(img_b[6], img_b[8]) - safe_nd(img_a[6], img_a[8])
    dndvi = safe_nd(img_b[6], img_b[2]) - safe_nd(img_a[6], img_a[2])

    # Run read-only inference on ALL 59 valid-pixel patches of 2020/743489_37 using S1 & A1 checkpoints!
    cfg = json.loads(CFG_PATH.read_text())
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    val_ds = FlogaS2Dataset(DATA_ROOT, "val", NORM_PATH, drop_empty_valid=True)
    c_mf = mf[(mf["dataset"] == "floga_s2") & (mf["split"] == "val") & (mf["event_id"] == CLOUD_EV) & (mf["valid_px"] > 0)]
    c_pids = set(c_mf["patch_id"].tolist())
    c_idxs = [i for i, f in enumerate(val_ds.files) if f.stem in c_pids]
    assert len(c_idxs) == 59

    # Check leakage: zero cloud/shadow/sea/nodata/label==2 inside valid_mask of all 59 patches
    leak_counts = {"cloud_shadow": 0, "sea": 0, "nodata": 0, "label2": 0}
    for idx in c_idxs:
        f = val_ds.files[idx]
        with np.load(f, allow_pickle=False) as z:
            y0, x0 = int(z["y0"]), int(z["x0"])
            pvm = z["valid_mask"]
        y1, x1 = min(y0 + 256, H), min(x0 + 256, W)
        sub = pvm[:y1 - y0, :x1 - x0]
        leak_counts["cloud_shadow"] += int((sub & cld_shd_any[y0:y1, x0:x1]).sum())
        leak_counts["sea"] += int((sub & sea[y0:y1, x0:x1]).sum())
        leak_counts["nodata"] += int((sub & nd[y0:y1, x0:x1]).sum())
        leak_counts["label2"] += int((sub & (lbl[y0:y1, x0:x1] == 2)).sum())

    # Full-scene probability maps for S1 (thr*=0.75) and A1 (thr*=0.94)
    fp_results = {}
    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.8), dpi=140)
    # Panel 0: raw dNBR with masked cloud & label==1/2 overlays
    dn_disp = np.where(vf, dnbr, np.nan)
    im = axes[0].imshow(dn_disp, cmap="RdYlGn_r", vmin=-0.25, vmax=0.45)
    axes[0].contour((lbl == 1).astype(float), levels=[0.5], colors="cyan", linewidths=1.2)
    axes[0].set_title(f"2020/743489_37 Valid dNBR\n(cyan=raw label==1, 100% cloud)")
    fig.colorbar(im, ax=axes[0], fraction=0.04)

    for panel_i, (name, ck_path, thr) in enumerate([
        ("S1_strat_pos1", RUNS_DIR / "S1_strat_pos1" / "best_pr_auc.pth", 0.75),
        ("A1_d4_seed42", STAGE3_DIR / "A1_d4_seed42" / "best_pr_auc.pth", 0.94),
    ], start=1):
        model = build_from_config(cfg, mode="floga").to(device)
        ck = torch.load(ck_path, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model_state_dict"])
        model.eval()

        full_prob = np.full((H, W), np.nan, dtype=np.float32)
        with torch.no_grad():
            for idx in c_idxs:
                s = val_ds[idx]
                f = val_ds.files[idx]
                with np.load(f, allow_pickle=False) as z:
                    y0, x0 = int(z["y0"]), int(z["x0"])
                y1, x1 = min(y0 + 256, H), min(x0 + 256, W)
                p = model(s["image"].unsqueeze(0).to(device))["burn_prob"][0, 0].cpu().numpy()
                sub_p = p[:y1 - y0, :x1 - x0]
                sub_vm = s["valid_mask"].numpy()[:y1 - y0, :x1 - x0]
                full_prob[y0:y1, x0:x1][sub_vm] = sub_p[sub_vm]

        fp_mask = vf & np.isfinite(full_prob) & (full_prob >= thr)
        tn_mask = vf & np.isfinite(full_prob) & (full_prob < thr)
        n_fp = int(fp_mask.sum())
        n_tn = int(tn_mask.sum())

        # Spatial & spectral forensics of FP pixels!
        d_cld = dist_to_mask_fast(cld_shd_any, fp_mask, max_r=20)
        d_sea = dist_to_mask_fast(sea, fp_mask, max_r=20)
        d_l2 = dist_to_mask_fast(lbl == 2, fp_mask, max_r=20)
        d_l1 = dist_to_mask_fast(lbl == 1, fp_mask, max_r=20)
        # Random TN sample for distance comparison
        rng = np.random.default_rng(42)
        tn_ys, tn_xs = np.where(tn_mask)
        sel = rng.choice(tn_ys.size, size=min(2000, tn_ys.size), replace=False)
        tn_sample_mask = np.zeros_like(tn_mask)
        tn_sample_mask[tn_ys[sel], tn_xs[sel]] = True
        d_cld_tn = dist_to_mask_fast(cld_shd_any, tn_sample_mask, max_r=20)
        d_l2_tn = dist_to_mask_fast(lbl == 2, tn_sample_mask, max_r=20)
        d_sea_tn = dist_to_mask_fast(sea, tn_sample_mask, max_r=20)

        u_scl_fp, c_scl_fp = np.unique(ca[fp_mask], return_counts=True)
        u_scl_tn, c_scl_tn = np.unique(ca[tn_mask], return_counts=True)

        fp_results[name] = {
            "threshold": thr,
            "fp_px": n_fp,
            "tn_px": n_tn,
            "fp_rate": round(n_fp / float(n_fp + n_tn), 6),
            "fp_scl_after": {int(k): int(v) for k, v in zip(u_scl_fp, c_scl_fp)},
            "tn_scl_after_pct": {int(k): round(100.0 * int(v) / n_tn, 2) for k, v in zip(u_scl_tn, c_scl_tn)},
            "fp_within_3px_cloud_shadow_pct": round(100.0 * float((d_cld <= 3.0).mean()), 2) if n_fp else 0.0,
            "tn_within_3px_cloud_shadow_pct": round(100.0 * float((d_cld_tn <= 3.0).mean()), 2),
            "fp_within_3px_label2_pct": round(100.0 * float((d_l2 <= 3.0).mean()), 2) if n_fp else 0.0,
            "tn_within_3px_label2_pct": round(100.0 * float((d_l2_tn <= 3.0).mean()), 2),
            "fp_within_3px_sea_pct": round(100.0 * float((d_sea <= 3.0).mean()), 2) if n_fp else 0.0,
            "tn_within_3px_sea_pct": round(100.0 * float((d_sea_tn <= 3.0).mean()), 2),
            "fp_median_dist_cloud_px": round(float(np.median(d_cld)), 2) if n_fp else None,
            "tn_median_dist_cloud_px": round(float(np.median(d_cld_tn)), 2),
            "fp_median_dist_label2_px": round(float(np.median(d_l2)), 2) if n_fp else None,
            "tn_median_dist_label2_px": round(float(np.median(d_l2_tn)), 2),
            "fp_dnbr_mean": round(float(np.nanmean(dnbr[fp_mask])), 4) if n_fp else None,
            "tn_dnbr_mean": round(float(np.nanmean(dnbr[tn_mask])), 4),
            "fp_dndvi_mean": round(float(np.nanmean(dndvi[fp_mask])), 4) if n_fp else None,
            "tn_dndvi_mean": round(float(np.nanmean(dndvi[tn_mask])), 4),
            "fp_nir_post_mean": round(float(img_a[6, fp_mask].mean()), 4) if n_fp else None,
            "tn_nir_post_mean": round(float(img_a[6, tn_mask].mean()), 4),
            "fp_swir2_post_mean": round(float(img_a[8, fp_mask].mean()), 4) if n_fp else None,
            "tn_swir2_post_mean": round(float(img_a[8, tn_mask].mean()), 4),
            "fp_b02_post_mean": round(float(img_a[0, fp_mask].mean()), 4) if n_fp else None,
            "tn_b02_post_mean": round(float(img_a[0, tn_mask].mean()), 4),
            "fp_num_components": len(connected_components_4(fp_mask)),
            "fp_top5_comp_sizes": connected_components_4(fp_mask)[:5],
            "fp_dist_to_raw_label1_min_px": round(float(d_l1.min()), 1) if n_fp else None,
            "fp_within_10px_raw_label1_pct": round(100.0 * float((d_l1 <= 10.0).mean()), 2) if n_fp else 0.0,
        }
        print(
            f"  [{name} @ thr={thr}] FP={n_fp} | SCL_after={fp_results[name]['fp_scl_after']} | "
            f"<=3px cld={fp_results[name]['fp_within_3px_cloud_shadow_pct']}% (TN {fp_results[name]['tn_within_3px_cloud_shadow_pct']}%) | "
            f"<=3px lbl2={fp_results[name]['fp_within_3px_label2_pct']}% (TN {fp_results[name]['tn_within_3px_label2_pct']}%) | "
            f"dNBR FP={fp_results[name]['fp_dnbr_mean']:+.3f} vs TN={fp_results[name]['tn_dnbr_mean']:+.3f}"
        )

        # Plot FP overlay on grayscale NIR
        axes[panel_i].imshow(np.where(vf, img_a[6], np.nan), cmap="gray", vmin=0.05, vmax=0.6)
        fpy, fpx = np.where(fp_mask)
        axes[panel_i].scatter(fpx, fpy, s=6, c="red", alpha=0.85, label=f"FP (n={n_fp})")
        axes[panel_i].contour((lbl == 2).astype(float), levels=[0.5], colors="yellow", linewidths=0.7, alpha=0.7)
        axes[panel_i].contour((lbl == 1).astype(float), levels=[0.5], colors="cyan", linewidths=1.0)
        axes[panel_i].set_title(f"{name} @ thr={thr}\nred=FP ({n_fp}), yellow=label==2, cyan=label==1")
        axes[panel_i].legend(fontsize=8, loc="lower right")

    fig.tight_layout()
    fig.savefig(OUT_DIR / "inv_c_cloud_fp_map.png", dpi=140)
    plt.close(fig)

    print("  Mask leakage check on 59 patches:", leak_counts)
    return {
        "event_id": CLOUD_EV,
        "valid_patches": len(c_idxs),
        "raw_raster_hw": [H, W],
        "valid_px_total": int(vf.sum()),
        "raw_label1_px": int((lbl == 1).sum()),
        "valid_label1_px": int((vf & (lbl == 1)).sum()),
        "mask_leakage_on_59_patches": leak_counts,
        "fp_forensics": fp_results,
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fq = json.loads(FQ_JSON.read_text())
    ev_map = {e["event_id"]: e for e in fq["events"]}
    mf = pd.read_csv(MANIFEST_CSV)
    # Hard safety check: drop any test rows immediately!
    mf = mf[(mf["dataset"] == "floga_s2") & (mf["split"].isin(["train", "val"]))].copy()
    assert "test" not in set(mf["split"])

    res_a = investigation_a(ev_map, mf)
    res_b = investigation_b(mf)
    res_c = investigation_c(ev_map, mf)

    # Save event-level CSV comparison table
    ev_rows = []
    for ev, info in res_a["val_events"].items():
        rc = info["raw_pixel_counts"]
        sp = info["spectral_separability"]
        ev_rows.append({
            "event_id": ev, "collection": info["collection"],
            "raster_h": info["raster_hw"][0], "raster_w": info["raster_hw"][1],
            "approx_res_m": info["approx_res_m"],
            "patches_total": info["patches"]["total_grid"],
            "patches_valid_gt0": info["patches"]["valid_gt0"],
            "patches_pos": info["patches"]["pos_patches"],
            "valid_px": rc["valid_px"], "valid_pct": rc["valid_pct"],
            "raw_pos_px": rc["label_1"], "valid_pos_px": rc["valid_pos_px"],
            "valid_neg_px": rc["valid_neg_px"], "label2_px": rc["label_2_other_fire"],
            "cloud_after_pct": rc["cloud_after_pct"], "shadow_after_pct": rc["shadow_after_pct"],
            "nodata_pct": rc["nodata_pct"], "sea_pct": rc["sea_pct"],
            "dnbr_pos_mean": sp.get("dnbr_pos_mean"), "dnbr_neg_mean": sp.get("dnbr_neg_mean"),
            "cohen_d_dnbr": sp.get("cohen_d_dnbr"), "cohen_d_dndvi": sp.get("cohen_d_dndvi"),
            "raw_dnbr_pr_auc": sp.get("raw_dnbr_pr_auc"),
        })
    with open(OUT_DIR / "val_event_diagnostic_table.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(ev_rows[0].keys()))
        w.writeheader()
        w.writerows(ev_rows)

    payload = {
        "phase": "6B.4_root_cause_diagnostic_audit",
        "read_only": True,
        "test_split_accessed": False,
        "training_performed": False,
        "investigation_a": res_a,
        "investigation_b": res_b,
        "investigation_c": res_c,
    }
    (OUT_DIR / "diagnostic_metrics.json").write_text(json.dumps(payload, indent=2))
    print(f"\nALL PHASE 6B.4 DIAGNOSTICS COMPLETE -> {OUT_DIR}")


if __name__ == "__main__":
    main()
