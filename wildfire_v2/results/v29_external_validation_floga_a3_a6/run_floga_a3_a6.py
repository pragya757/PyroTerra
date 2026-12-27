"""Resumable zero-shot external validation runner for A3 and A6 on FLOGA V2 (matching NB29 identically).

Evaluates frozen CaBuAr-trained checkpoints:
  - A3: SiameseTerrainFiLMUNet (`14,316,001` params, seeds 42/123/2024, tau*=0.10/0.20/0.40)
  - A6: SiameseCapacityMatchedUNet (`14,518,513` params, seeds 42/123/2024, tau*=0.70/0.75/0.75)

Reuses exact verified NB29 protocol (`run_floga_external.py`):
  - Exact 44 non-test FLOGA V2 events (6 x 20 m + 38 x 60 m; 43 non-zero burned).
  - ZERO CaBuAr locked-test access, ZERO FLOGA locked-test access.
  - ZERO retraining, ZERO external normalization, ZERO threshold tuning.
  - Saves SHA-256 checkpoint manifest, incremental per-event CSV (including TP/FP/TN/FN),
    and visual overlay NPZ matching NB29's exact 4 events.
"""

from __future__ import annotations

import hashlib
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
from rasterio.windows import Window
import torch

V2_ROOT = Path(__file__).resolve().parents[2]
PROJECT_ROOT = V2_ROOT.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from wildfire_v2.evaluation.validation_reporting import (
    compute_average_precision,
    compute_binary_confusion_metrics,
)
from wildfire_v2.preprocessing.floga_io import (
    CANONICAL_S2_9,
    DEFAULT_SCL_EXCLUDE,
    build_valid_mask,
    read_s2_named_window,
)
from wildfire_v2.training.v29_ablation_a3_runner import reload_a3_from_checkpoint
from wildfire_v2.training.v29_ablation_a6_runner import reload_a6_from_checkpoint
from wildfire_v2.training.v29_mtu_net_runner import SEEDS, select_device

ABL_ROOT = V2_ROOT / "results" / "v29_model_training" / "ablations"
OUT_DIR = Path(__file__).resolve().parent
CSV_PATH = OUT_DIR / "a3_a6_external_per_event_metrics.csv"
CKPT_MANIFEST_PATH = OUT_DIR / "checkpoint_hash_manifest.json"
VIS_PATH = OUT_DIR / "vis_cache_a3_a6.npz"

SPEC_NORM = V2_ROOT / "configs" / "cabuar_harmonized_v1_norm_stats.json"
TER_NORM  = V2_ROOT / "configs" / "cabuar_terrain_norm_stats.json"

TARGET_VIS_IDS = {
    "2019/662850_102",
    "2020/786861_351",
    "2017/519057_417",
    "2021/871351_293",
}


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def pad_to_512(arr, fill=0):
    if arr.ndim == 2:
        h, w = arr.shape
        out = np.full((512, 512), fill, dtype=arr.dtype)
        out[:h, :w] = arr
        return out
    c, h, w = arr.shape
    out = np.full((c, 512, 512), fill, dtype=arr.dtype)
    out[:, :h, :w] = arr
    return out


def main() -> None:
    device, dev_note = select_device()
    print(f"[A3/A6 EXT] Device: {device} ({dev_note})", flush=True)

    cab_spec = json.loads(SPEC_NORM.read_text())["cabuar_s2_l2a_9band"]
    cab_ter  = json.loads(TER_NORM.read_text())["cabuar_terrain_5band_land_only"]
    assert cab_spec["computed_from_split"] == "train_only" and cab_ter["computed_from_split"] == "train_only"
    spec_mean = np.asarray(cab_spec["mean"], dtype=np.float32)
    spec_std  = np.asarray(cab_spec["std"], dtype=np.float32)
    ter_mean  = np.asarray(cab_ter["mean"], dtype=np.float32)
    ter_std   = np.asarray(cab_ter["std"], dtype=np.float32)

    def norm_terrain_cabuar(ter_raw):
        valid = np.all(np.isfinite(ter_raw), axis=0) & np.all(ter_raw > -9000.0, axis=0)
        out = np.zeros_like(ter_raw, dtype=np.float32)
        for ch in (0, 1, 4):
            out[ch] = np.where(valid, (ter_raw[ch] - ter_mean[ch]) / ter_std[ch], 0.0)
        for ch in (2, 3):
            out[ch] = np.where(valid, np.clip(ter_raw[ch], -1.0, 1.0), 0.0)
        return out

    # Verify checkpoint hashes against immutable A3 and A6 reference manifests BEFORE inference!
    specs = [
        ("A3: Terrain FiLM", "A3_siamese_terrain_film", "a3", "reference_manifest_A3.json", reload_a3_from_checkpoint, "a3"),
        ("A6: Cap-Matched", "A6_siamese_capacity_matched", "a6", "reference_manifest_A6.json", reload_a6_from_checkpoint, "a6"),
    ]
    loaded_models = []
    manifest_entries = []
    for mname, folder, pfx, mf_name, loader_fn, kind in specs:
        mf = json.loads((ABL_ROOT / mf_name).read_text())
        vm = json.loads((ABL_ROOT / folder / "validation" / "validation_metrics.json").read_text())
        for s in SEEDS:
            rel = f"wildfire_v2/results/v29_model_training/ablations/{folder}/checkpoints/{pfx}_seed_{s}_best_inference.pt"
            ckp = PROJECT_ROOT / rel
            sha = sha256_file(ckp)
            assert sha == mf["files"][rel]["sha256"], f"SHA mismatch for {rel}!"
            ck = torch.load(ckp, map_location="cpu", weights_only=False)
            tau = float(ck["selected_threshold"])
            assert abs(tau - float(vm["per_seed"][str(s)]["selected_threshold"])) < 1e-6
            mod = loader_fn(ck, device); mod.eval()
            loaded_models.append((mname, s, kind, tau, mod))
            manifest_entries.append({
                "model": mname, "seed": s, "path": rel, "bytes": ckp.stat().st_size,
                "sha256": sha, "reference_manifest": mf_name, "sha_verified_match": True,
                "selected_threshold_locked": tau, "best_epoch": int(ck["best_epoch"]),
            })
            print(f"[HASH OK] {mname} S{s} | tau*={tau:.2f} | sha256={sha[:16]}...", flush=True)

    CKPT_MANIFEST_PATH.write_text(json.dumps({
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "spectral_norm_path": str(SPEC_NORM.relative_to(PROJECT_ROOT)),
        "spectral_norm_sha256": sha256_file(SPEC_NORM),
        "terrain_norm_path": str(TER_NORM.relative_to(PROJECT_ROOT)),
        "terrain_norm_sha256": sha256_file(TER_NORM),
        "cabuar_locked_test_accessed": False,
        "floga_locked_test_accessed": False,
        "checkpoints": manifest_entries,
    }, indent=2))

    # Exact same 44 non-test FLOGA events as NB29
    floga_df = pd.read_csv(V2_ROOT / "results" / "v22_data_expansion" / "expanded_event_manifest.csv")
    ext_df = floga_df[floga_df["split"] != "test"].copy().sort_values(["resolution_label", "event_id"], ascending=[False, True]).reset_index(drop=True)
    assert len(ext_df) == 44 and set(ext_df["split"].unique()) == {"train", "val"}

    done_events = set()
    rows = []
    if CSV_PATH.exists():
        prev = pd.read_csv(CSV_PATH)
        done_events = set(prev["event_id"].astype(str))
        rows = prev.to_dict("records")
        print(f"[A3/A6 EXT] Resuming with {len(done_events)} completed events.", flush=True)

    vis_dict = {}
    t0 = time.time()
    batch_size = 4

    for idx_e, row in ext_df.iterrows():
        eid = str(row["event_id"])
        res = str(row["resolution_label"])
        if eid in done_events:
            continue
        t_ev = time.time()
        h_full, w_full = int(row["shape_h"]), int(row["shape_w"])
        lf = row["local_folder"]
        folder = (PROJECT_ROOT.parent / lf).resolve() if lf.startswith("wildfire_project/") else (PROJECT_ROOT / lf).resolve()
        year, fid = eid.split("/")
        gsd = "20" if res == "20m" else "60"
        coll = "sen2_20_mod_500" if gsd == "20" else "sen2_60_mod_500"
        ter_dir = V2_ROOT / "data" / "terrain" / "events" / coll / f"event_{year}_{fid}"

        paths = {
            "before": folder / f"{fid}_SEN2_2a_{gsd}_before.tiff",
            "after": folder / f"{fid}_SEN2_2a_{gsd}_after.tiff",
            "label": folder / f"{fid}_SEN2_2a_{gsd}_label.tiff",
            "cld_b": folder / f"{fid}_SEN2_2a_cloud_mask_{gsd}_before.tiff",
            "cld_a": folder / f"{fid}_SEN2_2a_cloud_mask_{gsd}_after.tiff",
            "sea_b": folder / f"{fid}_SEN2_2a_{gsd}_sea_mask_before.tiff",
            "sea_a": folder / f"{fid}_SEN2_2a_{gsd}_sea_mask_after.tiff",
            "terrain": ter_dir / "terrain_features.tif",
        }

        with rasterio.open(paths["label"]) as s: lbl_full = s.read(1)
        with rasterio.open(paths["cld_b"]) as s: cb_full = s.read(1)
        with rasterio.open(paths["cld_a"]) as s: ca_full = s.read(1)
        with rasterio.open(paths["sea_b"]) as s: sb_full = s.read(1)
        with rasterio.open(paths["sea_a"]) as s: sa_full = s.read(1)

        tiles_meta = []
        for y0 in range(0, h_full, 512):
            for x0 in range(0, w_full, 512):
                th, tw = min(512, h_full - y0), min(512, w_full - x0)
                sl = (slice(y0, y0 + th), slice(x0, x0 + tw))
                vm_c = (lbl_full[sl] != 2) & (sb_full[sl] == 0) & (sa_full[sl] == 0) & (~np.isin(cb_full[sl], DEFAULT_SCL_EXCLUDE)) & (~np.isin(ca_full[sl], DEFAULT_SCL_EXCLUDE))
                if vm_c.any():
                    tiles_meta.append((y0, x0, th, tw, int((lbl_full[sl][vm_c] == 1).sum())))

        tile_xp, tile_xq, tile_xt, tile_vm, tile_y = [], [], [], [], []
        best_vis_idx, best_pos = None, -1

        with rasterio.open(paths["terrain"]) as src_t:
            for (y0, x0, th, tw, pos_c) in tiles_meta:
                win = Window(x0, y0, tw, th)
                pre_r, pre_nd = read_s2_named_window(paths["before"], CANONICAL_S2_9, window=win)
                post_r, post_nd = read_s2_named_window(paths["after"], CANONICAL_S2_9, window=win)
                sl = (slice(y0, y0 + th), slice(x0, x0 + tw))
                vm = build_valid_mask(pre_r, post_r, lbl_full[sl], cb_full[sl], ca_full[sl], sb_full[sl], sa_full[sl], pre_nd, post_nd)
                if not vm.any():
                    continue
                pre_z = (pre_r - spec_mean[:, None, None]) / spec_std[:, None, None]
                post_z = (post_r - spec_mean[:, None, None]) / spec_std[:, None, None]
                pre_z[:, ~vm] = 0.0
                post_z[:, ~vm] = 0.0
                ter_z = norm_terrain_cabuar(src_t.read(window=win).astype(np.float32))

                tile_xp.append(pad_to_512(pre_z, 0.0))
                tile_xq.append(pad_to_512(post_z, 0.0))
                tile_xt.append(pad_to_512(ter_z, 0.0))
                tile_vm.append(pad_to_512(vm.astype(bool), False))
                tile_y.append(pad_to_512((lbl_full[sl] == 1).astype(np.uint8), 0))
                if pos_c > best_pos:
                    best_pos = pos_c
                    best_vis_idx = len(tile_xp) - 1

        n_t = len(tile_xp)
        if n_t == 0:
            continue

        xp_all = np.stack(tile_xp); xq_all = np.stack(tile_xq); xt_all = np.stack(tile_xt)
        vm_all = np.stack(tile_vm); y_all = np.stack(tile_y)
        y_flat = y_all[vm_all].ravel()
        ev_pos = int((y_flat == 1).sum())
        ev_valid = int(y_flat.size)

        with torch.no_grad():
            for mname, s, kind, tau, mod in loaded_models:
                plist = []
                for b0 in range(0, n_t, batch_size):
                    b1 = min(n_t, b0 + batch_size)
                    txp = torch.from_numpy(xp_all[b0:b1]).to(device)
                    txq = torch.from_numpy(xq_all[b0:b1]).to(device)
                    if kind == "a3":
                        out = mod(txp, txq, torch.from_numpy(xt_all[b0:b1]).to(device))
                    else:
                        out = mod(txp, txq)
                    plist.append(out["burn_probs"].detach().cpu().numpy()[:, 0])
                p_all = np.concatenate(plist, axis=0)
                p_flat = p_all[vm_all].ravel()

                if s == 42 and eid in TARGET_VIS_IDS and best_vis_idx is not None:
                    safe = eid.replace("/", "_")
                    vis_dict[f"{safe}_p_{kind}"] = p_all[best_vis_idx].astype(np.float16)

                cm_s = compute_binary_confusion_metrics(y_flat, p_flat, threshold=tau)
                cm_5 = compute_binary_confusion_metrics(y_flat, p_flat, threshold=0.50)
                ap = compute_average_precision(y_flat, p_flat) if ev_pos > 0 else None
                rows.append({
                    "event_id": eid, "floga_split": str(row["split"]), "resolution": res, "year": int(row["year"]),
                    "n_valid_tiles": n_t, "valid_px": ev_valid, "valid_pos_px": ev_pos,
                    "model": mname, "seed": s, "tau_star": tau,
                    "pr_auc": ap,
                    "tp_star": int(cm_s["tp"]), "fp_star": int(cm_s["fp"]), "tn_star": int(cm_s["tn"]), "fn_star": int(cm_s["fn"]),
                    "precision_star": cm_s["precision"], "recall_star": cm_s["recall"],
                    "dice_star": cm_s["dice"], "iou_star": cm_s["iou"], "fp_rate_star": cm_s["fp_rate"],
                    "tp_050": int(cm_5["tp"]), "fp_050": int(cm_5["fp"]), "tn_050": int(cm_5["tn"]), "fn_050": int(cm_5["fn"]),
                    "precision_050": cm_5["precision"], "recall_050": cm_5["recall"],
                    "dice_050": cm_5["dice"], "iou_050": cm_5["iou"],
                })

        tmp = CSV_PATH.with_suffix(".csv.tmp")
        pd.DataFrame(rows).to_csv(tmp, index=False)
        tmp.replace(CSV_PATH)
        print(f"  [{idx_e+1:02d}/44] {eid} ({res}) | tiles={n_t:3d} | valid={ev_valid:9,d} | pos={ev_pos:7,d} | ev_s={time.time()-t_ev:5.1f}s | tot={time.time()-t0:6.1f}s", flush=True)

    np.savez_compressed(VIS_PATH, **vis_dict)
    print(f"\n[DONE] A3/A6 external eval saved to {OUT_DIR} in {(time.time()-t0)/60:.2f} min.", flush=True)


if __name__ == "__main__":
    main()
