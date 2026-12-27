"""Standalone resumable zero-shot external validation runner: CaBuAr -> FLOGA V2 (44 non-test events).

Saves:
  - external_per_event_metrics.csv (flushed incrementally after EVERY event!)
  - vis_cache.npz (top 2 fire-rich 512x512 tiles per resolution, Seed 42 preds for visual overlays)

Strict safeguards:
  - ZERO CaBuAr locked-test access.
  - ZERO FLOGA locked-test access (`2019/637342_48`, `2021/887929_754` strictly excluded!).
  - ZERO retraining, ZERO fine-tuning, ZERO external normalization, ZERO threshold tuning.
"""

from __future__ import annotations

import json
import sys
import time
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
from wildfire_v2.models.mtu_net import MTUNet
from wildfire_v2.preprocessing.floga_io import (
    CANONICAL_S2_9,
    DEFAULT_SCL_EXCLUDE,
    build_valid_mask,
    read_s2_named_window,
)
from wildfire_v2.training.v29_ablation_a5_lite_runner import reload_a5_lite_from_checkpoint
from wildfire_v2.training.v29_mtu_net_runner import SEEDS, select_device
from wildfire_v2.training.v29_siamese_unet_harmonized_runner import reload_siamese_from_checkpoint
from wildfire_v2.training.v29_wst_mtunet_harmonized_runner import reload_wst_from_checkpoint

BASE = V2_ROOT / "results" / "v29_model_training"
OUT_DIR = Path(__file__).resolve().parent
CSV_PATH = OUT_DIR / "external_per_event_metrics.csv"
VIS_PATH = OUT_DIR / "vis_cache.npz"

SPEC_NORM = V2_ROOT / "configs" / "cabuar_harmonized_v1_norm_stats.json"
TER_NORM  = V2_ROOT / "configs" / "cabuar_terrain_norm_stats.json"


def reload_mtu_from_ckpt(ck, dev):
    cfg = ck["model_config"]
    m = MTUNet(
        dataset_mode=str(cfg["dataset_mode"]),
        base_filters=int(cfg["base_filters"]),
        norm=str(cfg["norm"]),
        bottleneck_dropout=float(cfg["bottleneck_dropout"]),
        enable_scar_age=bool(cfg["enable_scar_age"]),
        decoder_mode=str(cfg["decoder_mode"]),
    ).to(dev)
    m.load_state_dict(ck["model_state_dict"])
    return m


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


def main():
    device, dev_note = select_device()
    print(f"[EXT] Device: {device} ({dev_note})", flush=True)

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

    model_specs = [
        ("MTU-Net", BASE / "mtu_net_harmonized_v1" / "checkpoints" / "mtu_net_seed_{s}_best_inference.pt", reload_mtu_from_ckpt, "mtu"),
        ("A1: Siamese", BASE / "siamese_unet_harmonized_v1" / "checkpoints" / "siamese_unet_seed_{s}_best_inference.pt", reload_siamese_from_checkpoint, "siam"),
        ("A5: WST-MTUNet", BASE / "wst_mtunet_harmonized_v1" / "checkpoints" / "wst_mtunet_seed_{s}_best_inference.pt", reload_wst_from_checkpoint, "wst"),
        ("A7: A5-Lite", BASE / "ablations" / "A5_lite_wst_mtunet_v2" / "checkpoints" / "a5_lite_seed_{s}_best_inference.pt", reload_a5_lite_from_checkpoint, "wst"),
    ]
    loaded_models = []
    for mname, pat, loader_fn, kind in model_specs:
        for s in SEEDS:
            ck = torch.load(Path(str(pat).format(s=s)), map_location="cpu", weights_only=False)
            mod = loader_fn(ck, device); mod.eval()
            loaded_models.append((mname, s, kind, float(ck["selected_threshold"]), mod))
    print(f"[EXT] Loaded {len(loaded_models)} frozen checkpoints.", flush=True)

    floga_df = pd.read_csv(V2_ROOT / "results" / "v22_data_expansion" / "expanded_event_manifest.csv")
    # Put 60m first (faster!) so progress appears immediately, then 20m
    ext_df = floga_df[floga_df["split"] != "test"].copy().sort_values(["resolution_label", "event_id"], ascending=[False, True]).reset_index(drop=True)
    assert len(ext_df) == 44 and set(ext_df["split"].unique()) == {"train", "val"}

    done_events = set()
    rows = []
    if CSV_PATH.exists():
        prev = pd.read_csv(CSV_PATH)
        done_events = set(prev["event_id"].astype(str))
        rows = prev.to_dict("records")
        print(f"[EXT] Resuming with {len(done_events)} completed events.", flush=True)

    vis_snaps = {"20m": [], "60m": []}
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
            "hybas": ter_dir / "watershed_hybas_l12.tif",
            "ws_vm": ter_dir / "watershed_valid_mask.tif",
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

        tile_xp, tile_xq, tile_xt, tile_wi, tile_wv, tile_vm, tile_y = [], [], [], [], [], [], []
        best_vis = None; best_pos = -1

        with rasterio.open(paths["terrain"]) as src_t, rasterio.open(paths["hybas"]) as src_h, rasterio.open(paths["ws_vm"]) as src_w:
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
                hyb = src_h.read(1, window=win).astype(np.int64)
                wvm = (src_w.read(1, window=win) > 0).astype(np.uint8)

                tile_xp.append(pad_to_512(pre_z, 0.0))
                tile_xq.append(pad_to_512(post_z, 0.0))
                tile_xt.append(pad_to_512(ter_z, 0.0))
                tile_wi.append(pad_to_512(hyb, 0))
                tile_wv.append(pad_to_512(wvm, 0))
                tile_vm.append(pad_to_512(vm.astype(bool), False))
                tile_y.append(pad_to_512((lbl_full[sl] == 1).astype(np.uint8), 0))
                if pos_c > best_pos:
                    best_pos = pos_c
                    best_vis = (len(tile_xp) - 1, pad_to_512(pre_r, 0.0), pad_to_512(post_r, 0.0), pad_to_512(vm.astype(bool), False), pad_to_512((lbl_full[sl] == 1).astype(np.uint8), 0))

        n_t = len(tile_xp)
        if n_t == 0:
            print(f"  [{idx_e+1:02d}/44] {eid} ({res}) SKIPPED (0 valid tiles)", flush=True)
            continue

        xp_all = np.stack(tile_xp); xq_all = np.stack(tile_xq); xt_all = np.stack(tile_xt)
        wi_all = np.stack(tile_wi); wv_all = np.stack(tile_wv)
        vm_all = np.stack(tile_vm); y_all = np.stack(tile_y)
        y_flat = y_all[vm_all].ravel()
        ev_pos = int((y_flat == 1).sum())
        ev_valid = int(y_flat.size)

        vis_p = {}
        with torch.no_grad():
            for mname, s, kind, tau, mod in loaded_models:
                plist = []
                for b0 in range(0, n_t, batch_size):
                    b1 = min(n_t, b0 + batch_size)
                    txp = torch.from_numpy(xp_all[b0:b1]).to(device)
                    txq = torch.from_numpy(xq_all[b0:b1]).to(device)
                    if kind == "mtu":
                        out = mod(torch.cat([txp, txq], dim=1))
                    elif kind == "siam":
                        out = mod(txp, txq)
                    else:
                        out = mod(txp, txq, torch.from_numpy(xt_all[b0:b1]).to(device),
                                  torch.from_numpy(wi_all[b0:b1]).to(device),
                                  torch.from_numpy(wv_all[b0:b1]).to(device))
                    plist.append(out["burn_probs"].detach().cpu().numpy()[:, 0])
                p_all = np.concatenate(plist, axis=0)
                p_flat = p_all[vm_all].ravel()
                if s == 42 and best_vis is not None:
                    vis_p[mname] = p_all[best_vis[0]].astype(np.float16)

                cm_s = compute_binary_confusion_metrics(y_flat, p_flat, threshold=tau)
                cm_5 = compute_binary_confusion_metrics(y_flat, p_flat, threshold=0.50)
                ap = compute_average_precision(y_flat, p_flat) if ev_pos > 0 else None
                rows.append({
                    "event_id": eid, "floga_split": str(row["split"]), "resolution": res, "year": int(row["year"]),
                    "n_valid_tiles": n_t, "valid_px": ev_valid, "valid_pos_px": ev_pos,
                    "model": mname, "seed": s, "tau_star": tau,
                    "pr_auc": ap,
                    "precision_star": cm_s["precision"], "recall_star": cm_s["recall"],
                    "dice_star": cm_s["dice"], "iou_star": cm_s["iou"], "fp_rate_star": cm_s["fp_rate"],
                    "precision_050": cm_5["precision"], "recall_050": cm_5["recall"],
                    "dice_050": cm_5["dice"], "iou_050": cm_5["iou"],
                })

        # Atomic incremental save after every single event!
        tmp = CSV_PATH.with_suffix(".csv.tmp")
        pd.DataFrame(rows).to_csv(tmp, index=False)
        tmp.replace(CSV_PATH)

        if best_vis is not None and best_pos >= 500:
            vis_snaps[res].append((best_pos, eid, best_vis[1].astype(np.float16), best_vis[2].astype(np.float16), best_vis[3], best_vis[4], vis_p))
            vis_snaps[res].sort(key=lambda t: -t[0])
            vis_snaps[res] = vis_snaps[res][:2]

        print(f"  [{idx_e+1:02d}/44] {eid} ({res}) | tiles={n_t:3d} | valid={ev_valid:9,d} | pos={ev_pos:7,d} | ev_s={time.time()-t_ev:5.1f}s | tot={time.time()-t0:6.1f}s", flush=True)

    # Save visual cache NPZ
    vis_dict = {}
    for res in ("20m", "60m"):
        vis_dict[f"{res}_count"] = np.array([len(vis_snaps[res])], dtype=np.int32)
        for k, (pos_c, eid, pre_r, post_r, vm, gt, vp) in enumerate(vis_snaps[res]):
            pfx = f"{res}_{k}"
            vis_dict[f"{pfx}_meta"] = np.array([eid, str(pos_c)])
            vis_dict[f"{pfx}_pre"] = pre_r
            vis_dict[f"{pfx}_post"] = post_r
            vis_dict[f"{pfx}_vm"] = vm
            vis_dict[f"{pfx}_gt"] = gt
            for mn in ("A1: Siamese", "A5: WST-MTUNet", "A7: A5-Lite"):
                key = mn.split(":")[0]
                vis_dict[f"{pfx}_p_{key}"] = vp[mn]
    np.savez_compressed(VIS_PATH, **vis_dict)
    print(f"\n[DONE] Saved {CSV_PATH} & {VIS_PATH} in {(time.time()-t0)/60:.2f} min.", flush=True)


if __name__ == "__main__":
    main()
