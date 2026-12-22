"""Phase 5B: Named-band preprocessing & patch generation pipeline.

Authoritative spec:
  - results/phase5a_preprocessing_audit.md
  - results/phase5a_dataset_plan.md
  - results/phase5a_band_mapping.csv
  - results/phase5a_risk_register.md

Strict guarantees:
  - Loads ALL spectral bands strictly by verified header name (never hardcoded index).
  - Never modifies Phase 1-4 raw datasets or reports.
  - Preserves burn2scar official 0.5-deg block split (dropping 3 flagged empty tiles).
  - Enforces FLOGA strictly zero-overlap footprint-grouped split (max IoU = 0.000000).
  - Positive-patch-aware sampling ONLY on FLOGA train split; val/test are deterministic ceil grids.
  - Keeps Similipal strictly separate (inference-only, NO labels).
  - Computes normalization stats strictly from each dataset's TRAIN split only.
  - Records every accepted and rejected patch in results/phase5b_patch_manifest.csv.
  - Trains NO models.
"""

from pathlib import Path
import csv
import json
import math
import shutil
import numpy as np
import pandas as pd
import rasterio

PROJ = Path("/Users/pragya/Downloads/Papers major/wildfire_project")
OUT_ROOT = PROJ / "datasets" / "phase5_patches"
RESULTS = PROJ / "results"
MANIFEST_CSV = RESULTS / "phase5b_patch_manifest.csv"
NORM_JSON = OUT_ROOT / "norm_stats.json"
REJECTED_CSV = RESULTS / "phase5b_rejected_patches.csv"
SEED = 42
PATCH_SIZE = 256
SCL_BAD = np.array([0, 1, 3, 8, 9, 10], dtype=np.uint8)

# Canonical 9-band S2 intersection (verified from headers in Phase 5A)
CANON_S2_9 = ["Blue", "Green", "Red", "RE1", "RE2", "RE3", "NIR_Narrow", "SWIR1", "SWIR2"]
B2S_NAMES = ["B02", "B03", "B04", "B05", "B06", "B07", "B8A", "B11", "B12"]
FLOGA_NAMES = ["B02", "B03", "B04", "B05", "B06", "B07", "B8A", "B11", "B12"]
SIM_S2_NAMES = ["B2", "B3", "B4", "B5", "B6", "B7", "B8A", "B11", "B12"]
SIM_L89_NAMES = ["SR_B2", "SR_B3", "SR_B4", "SR_B5", "SR_B6", "SR_B7"]
SIM_MOD_NAMES = ["sur_refl_b03", "sur_refl_b04", "sur_refl_b01", "sur_refl_b02", "sur_refl_b06", "sur_refl_b07", "sur_refl_b05"]

B2S_EMPTY_IDS = {
    "effis_19794/2020-11-21T11-53-40",
    "effis_207480/2023-02-08T10-38-38",
    "effis_289770/2026-07-06T11-09-10",
}

# Approved zero-overlap FLOGA split (Phase 5A final corrected)
FLOGA_SPLITS = {
    "train": [
        "2019/662850_102", "2021/869475_233", "2021/882005_641",
        "2017/519057_417", "2017/501230_16", "2020/786481_337",
        "2020/742837_34", "2020/744130_40", "2021/881961_635",
    ],
    "val": [
        "2017/499999_8", "2020/743489_37", "2021/869091_219",
        "2020/786775_345", "2020/794018_404",
    ],
    "test": [
        "2021/887929_754", "2019/637342_48",
    ],
}


def read_named_bands(src: rasterio.DatasetReader, names: list[str]) -> np.ndarray:
    descs = list(src.descriptions)
    indices = []
    for n in names:
        if n not in descs:
            raise KeyError(f"Band '{n}' not found in {src.name} descriptions={descs}")
        indices.append(descs.index(n) + 1)  # rasterio 1-based band index
    return src.read(indices)


def safe_nd(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    denom = a + b
    out = np.full(a.shape, np.nan, dtype=np.float32)
    ok = np.isfinite(denom) & (np.abs(denom) > 1e-6)
    out[ok] = (a[ok] - b[ok]) / denom[ok]
    return np.clip(out, -1.0, 1.0)


def pad_to_patch(arr: np.ndarray, ps: int, pad_val):
    if arr.ndim == 2:
        h, w = arr.shape
        ph, pw = ps - h, ps - w
        if ph == 0 and pw == 0:
            return arr
        return np.pad(arr, ((0, ph), (0, pw)), mode="constant", constant_values=pad_val)
    c, h, w = arr.shape
    ph, pw = ps - h, ps - w
    if ph == 0 and pw == 0:
        return arr
    return np.pad(arr, ((0, 0), (0, ph), (0, pw)), mode="constant", constant_values=pad_val)


def update_running_stats(acc: dict, key: str, tensor: np.ndarray, valid: np.ndarray):
    # tensor: (C, H, W) float32; valid: (H, W) bool
    if not np.any(valid):
        return
    vals = tensor[:, valid].astype(np.float64)
    finite = np.all(np.isfinite(vals), axis=0)
    vals = vals[:, finite]
    if vals.shape[1] == 0:
        return
    if key not in acc:
        c = tensor.shape[0]
        acc[key] = {"n": 0, "sum": np.zeros(c, dtype=np.float64), "sumsq": np.zeros(c, dtype=np.float64)}
    acc[key]["n"] += int(vals.shape[1])
    acc[key]["sum"] += vals.sum(axis=1)
    acc[key]["sumsq"] += (vals ** 2).sum(axis=1)


def finalize_stats(acc: dict, band_names_map: dict):
    out = {}
    for k, st in acc.items():
        n = st["n"]
        if n == 0:
            continue
        mean = st["sum"] / n
        var = np.maximum(st["sumsq"] / n - mean ** 2, 0.0)
        std = np.sqrt(var)
        out[k] = {
            "computed_from_split": "train_only",
            "valid_pixels": n,
            "bands": band_names_map[k],
            "mean": [round(float(x), 6) for x in mean],
            "std": [round(float(x), 6) for x in std],
        }
    return out


def build_burn2scar(manifest_rows: list, rejected_rows: list, norm_acc: dict):
    print("\n=== [1/3] Building burn2scar patches (9-band named S2 L1C TOA) ===")
    bdir = PROJ / "datasets" / "burn2scar"
    idx = pd.read_csv(bdir / "index.csv")
    orig = pd.DataFrame(json.loads((bdir / "subset_manifest.json").read_text()))
    p1 = pd.read_csv(bdir / "phase1_selected_tiles.csv")
    sel_fids = set(orig["fire_id"]).union(set(p1["fire_id"]))
    sub = idx[idx["fire_id"].isin(sel_fids)].copy().sort_values(["split", "fire_id", "ts"])

    accepted = 0
    for _, r in sub.iterrows():
        tid = r["tile_id"]
        sp = r["split"]
        if tid in B2S_EMPTY_IDS:
            rejected_rows.append({"dataset": "burn2scar", "event_id": r["fire_id"], "split": sp, "patch_id": tid, "reason": "flagged_empty_all_nodata_tile"})
            continue
        ip = bdir / r["image_path"]
        mp = bdir / r["mask_path"]
        ap = bdir / r["age_path"]
        with rasterio.open(ip) as si, rasterio.open(mp) as sm, rasterio.open(ap) as sa:
            if (si.height, si.width) != (256, 256) or (sm.height, sm.width) != (256, 256) or si.crs != sm.crs:
                raise RuntimeError(f"Alignment error in burn2scar {tid}")
            raw = read_named_bands(si, B2S_NAMES)  # (9, 256, 256) uint16
            msk = sm.read(1)                        # (256, 256) uint8
            age = sa.read(1)                        # (256, 256) uint16
            epsg = int(si.crs.to_epsg()) if si.crs else -1

        img = raw.astype(np.float32) * 0.0001
        img_valid = np.all(raw != 0, axis=0)
        # Mask out nodata (255), cloud (4), cloud shadow (5)
        valid_mask = img_valid & (msk != 255) & (msk != 4) & (msk != 5)
        if not np.any(valid_mask):
            rejected_rows.append({"dataset": "burn2scar", "event_id": r["fire_id"], "split": sp, "patch_id": tid, "reason": "zero_valid_pixels_after_cloud_nodata_mask"})
            continue

        # Indices from named bands: Red=2, NIR_Narrow(B8A)=6, SWIR2(B12)=8
        ndvi = safe_nd(img[6], img[2])
        nbr = safe_nd(img[6], img[8])
        indices = np.stack([ndvi, nbr], axis=0).astype(np.float32)
        # Zero/NaN-safe clean storage: keep physical float32, set invalid indices to nan
        indices[:, ~valid_mask] = np.nan

        if sp == "train":
            update_running_stats(norm_acc, "burn2scar_s2_l1c_9band", img, valid_mask)

        safe_name = tid.replace("/", "__") + ".npz"
        out_p = OUT_ROOT / "burn2scar" / sp / safe_name
        out_p.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            out_p,
            image=img,
            indices=indices,
            mask=msk,
            age=age,
            valid_mask=valid_mask,
            band_names=np.array(B2S_NAMES),
            canonical_names=np.array(CANON_S2_9),
            epsg=np.int32(epsg),
        )
        n_valid = int(valid_mask.sum())
        n_fresh = int(((msk == 2) & valid_mask).sum())
        n_old = int(((msk == 3) & valid_mask).sum())
        n_older = int(((msk == 7) & valid_mask).sum())
        n_clear = int(((msk == 0) & valid_mask).sum())
        n_cloud = int(((msk == 4) | (msk == 5)).sum())
        n_nodata = int(((msk == 255) | ~img_valid).sum())
        is_pos = (n_fresh + n_old + n_older) > 0
        manifest_rows.append({
            "dataset": "burn2scar", "processing_level": "L1C_TOA", "sensor": "Sentinel-2",
            "event_id": r["fire_id"], "split": sp, "sampling_mode": "native_tile",
            "patch_id": tid, "path": str(out_p), "shape_hw": "256x256",
            "res_m": 10.0, "crs": f"EPSG:{epsg}", "valid_px": n_valid,
            "burned_px": n_fresh + n_old + n_older, "fresh_burn_px": n_fresh,
            "old_burn_px": n_old, "older_burn_px": n_older, "other_fire_px": 0,
            "unburned_px": n_clear, "cloud_shadow_px": n_cloud, "nodata_px": n_nodata,
            "is_positive": int(is_pos), "size_bytes": out_p.stat().st_size,
        })
        accepted += 1
    print(f"  OK burn2scar accepted={accepted}, rejected={len([x for x in rejected_rows if x['dataset']=='burn2scar'])}")


def build_floga(manifest_rows: list, rejected_rows: list, norm_acc: dict):
    print("\n=== [2/3] Building FLOGA S2 patches (9-band named L2A BOA, zero-overlap split) ===")
    rng = np.random.default_rng(SEED)
    fq = json.loads((RESULTS / "floga_phase1_quality.json").read_text())
    ev_map = {e["event_id"]: e for e in fq["events"]}

    for sp in ("train", "val", "test"):
        print(f"  Split: {sp} ({len(FLOGA_SPLITS[sp])} events)")
        for ev_id in FLOGA_SPLITS[sp]:
            e = ev_map[ev_id]
            d = Path(e["dir"])
            sen_tag = "20" if "sen2_20" in e["collection"] else "60"
            p_bef = sorted(d.glob(f"*SEN2_2a_{sen_tag}_before.tiff"))[0]
            p_aft = sorted(d.glob(f"*SEN2_2a_{sen_tag}_after.tiff"))[0]
            p_lbl = sorted(d.glob(f"*SEN2_2a_{sen_tag}_label.tiff"))[0]
            p_sea_b = sorted(d.glob(f"*SEN2_2a_{sen_tag}_sea_mask_before.tiff"))[0]
            p_sea_a = sorted(d.glob(f"*SEN2_2a_{sen_tag}_sea_mask_after.tiff"))[0]
            p_cld_b = sorted(d.glob(f"*SEN2_2a_cloud_mask_{sen_tag}_before.tiff"))[0]
            p_cld_a = sorted(d.glob(f"*SEN2_2a_cloud_mask_{sen_tag}_after.tiff"))[0]

            with rasterio.open(p_bef) as sb, rasterio.open(p_aft) as sa, \
                 rasterio.open(p_lbl) as sl, rasterio.open(p_sea_b) as ssb, \
                 rasterio.open(p_sea_a) as ssa, rasterio.open(p_cld_b) as scb, \
                 rasterio.open(p_cld_a) as sca:
                H, W = sl.height, sl.width
                if not all(ds.height == H and ds.width == W for ds in (sb, sa, ssb, ssa, scb, sca)):
                    raise RuntimeError(f"FLOGA S2 internal shape mismatch for {ev_id}")
                raw_b = read_named_bands(sb, FLOGA_NAMES)
                raw_a = read_named_bands(sa, FLOGA_NAMES)
                lbl = sl.read(1)
                sea = (ssb.read(1) == 0) & (ssa.read(1) == 0)  # True = land in BOTH dates
                cld_b = scb.read(1)
                cld_a = sca.read(1)
                res_deg = float(sl.res[0])
                crs_str = str(sl.crs)

            img_b = raw_b.astype(np.float32) * 0.0001
            img_a = raw_a.astype(np.float32) * 0.0001
            nd_b = np.any(raw_b == 65535, axis=0) | np.all(raw_b == 0, axis=0)
            nd_a = np.any(raw_a == 65535, axis=0) | np.all(raw_a == 0, axis=0)
            bad_scl_b = np.isin(cld_b, SCL_BAD)
            bad_scl_a = np.isin(cld_a, SCL_BAD)
            is_cloud = np.isin(cld_b, [3, 8, 9, 10]) | np.isin(cld_a, [3, 8, 9, 10])
            # Valid training/eval pixel: both images valid, clear SCL, land, NOT ambiguous label==2
            valid_full = (~nd_b) & (~nd_a) & (~bad_scl_b) & (~bad_scl_a) & sea & (lbl != 2)

            if sp == "train":
                update_running_stats(norm_acc, "floga_s2_l2a_9band", img_b, valid_full)
                update_running_stats(norm_acc, "floga_s2_l2a_9band", img_a, valid_full)

            # Determine patch windows
            coords = []  # (y0, x0, sampling_mode)
            if sp == "train":
                # Positive-patch-aware sampling: stride=128 scan for positives + fire-centered crops
                pos_windows = []
                neg_candidates = []
                ny_s = max(1, (H - PATCH_SIZE) // 128 + 1)
                nx_s = max(1, (W - PATCH_SIZE) // 128 + 1)
                y_starts = sorted({min(iy * 128, max(0, H - PATCH_SIZE)) for iy in range(ny_s + 1)})
                x_starts = sorted({min(ix * 128, max(0, W - PATCH_SIZE)) for ix in range(nx_s + 1)})
                for y0 in y_starts:
                    for x0 in x_starts:
                        y1, x1 = min(y0 + PATCH_SIZE, H), min(x0 + PATCH_SIZE, W)
                        vm = valid_full[y0:y1, x0:x1]
                        lv = lbl[y0:y1, x0:x1]
                        ls = sea[y0:y1, x0:x1]
                        lc = is_cloud[y0:y1, x0:x1]
                        land_px = int(ls.sum())
                        if land_px == 0:
                            continue
                        if int((lc & ls).sum()) / land_px > 0.5:
                            rejected_rows.append({"dataset": "floga_s2", "event_id": ev_id, "split": sp, "patch_id": f"{ev_id}_y{y0}_x{x0}", "reason": "gt_50pct_cloud_over_land"})
                            continue
                        n_burn = int(((lv == 1) & vm).sum())
                        if n_burn > 0:
                            pos_windows.append((y0, x0, "train_pos_stride128"))
                        elif int(((lv == 2) & ls).sum()) > 0 and int(vm.sum()) < 256:
                            rejected_rows.append({"dataset": "floga_s2", "event_id": ev_id, "split": sp, "patch_id": f"{ev_id}_y{y0}_x{x0}", "reason": "other_fire_label2_only"})
                            continue
                        elif int(((lv == 0) & vm).sum()) >= 2000:
                            neg_candidates.append((y0, x0, "train_neg_land"))

                # Ensure at least 1 fire-centered crop around median burnt coordinate (catches border scars!)
                ys_b, xs_b = np.where((lbl == 1) & valid_full)
                if len(ys_b) > 0:
                    cy, cx = int(np.median(ys_b)), int(np.median(xs_b))
                    fy0 = max(0, min(H - PATCH_SIZE, cy - PATCH_SIZE // 2))
                    fx0 = max(0, min(W - PATCH_SIZE, cx - PATCH_SIZE // 2))
                    if (fy0, fx0) not in {(w[0], w[1]) for w in pos_windows}:
                        pos_windows.append((fy0, fx0, "train_pos_fire_centered"))

                # Sample up to 3:1 land negatives (minimum 3 negatives per event for hard-FP control)
                n_neg_target = max(3, min(len(neg_candidates), max(1, len(pos_windows)) * 3))
                chosen_neg = []
                if neg_candidates and n_neg_target > 0:
                    idxs = rng.choice(len(neg_candidates), size=n_neg_target, replace=False)
                    chosen_neg = [neg_candidates[i] for i in sorted(idxs)]
                coords = pos_windows + chosen_neg
            else:
                # Val & Test: STRICT deterministic non-overlapping ceil-padded 256x256 grid (NO rebalancing!)
                ny = math.ceil(H / PATCH_SIZE)
                nx = math.ceil(W / PATCH_SIZE)
                for iy in range(ny):
                    for ix in range(nx):
                        y0, x0 = iy * PATCH_SIZE, ix * PATCH_SIZE
                        y1, x1 = min(y0 + PATCH_SIZE, H), min(x0 + PATCH_SIZE, W)
                        ls = sea[y0:y1, x0:x1]
                        if not np.any(ls):
                            rejected_rows.append({"dataset": "floga_s2", "event_id": ev_id, "split": sp, "patch_id": f"{ev_id}_y{y0}_x{x0}", "reason": "all_sea_no_land"})
                            continue
                        coords.append((y0, x0, f"{sp}_det_ceil_grid"))

            ev_pos = ev_neg = 0
            out_dir = OUT_ROOT / "floga_s2" / sp
            out_dir.mkdir(parents=True, exist_ok=True)
            for y0, x0, mode in coords:
                y1, x1 = min(y0 + PATCH_SIZE, H), min(x0 + PATCH_SIZE, W)
                pb = pad_to_patch(img_b[:, y0:y1, x0:x1], PATCH_SIZE, 0.0).astype(np.float32)
                pa = pad_to_patch(img_a[:, y0:y1, x0:x1], PATCH_SIZE, 0.0).astype(np.float32)
                pl = pad_to_patch(lbl[y0:y1, x0:x1], PATCH_SIZE, 2).astype(np.uint8)  # pad label with 2 (ignore)
                pvm = pad_to_patch(valid_full[y0:y1, x0:x1], PATCH_SIZE, False).astype(bool)
                pcld = pad_to_patch(is_cloud[y0:y1, x0:x1], PATCH_SIZE, False).astype(bool)
                pnd = pad_to_patch((nd_b | nd_a)[y0:y1, x0:x1], PATCH_SIZE, True).astype(bool)

                # Indices from canonical 9-band order: Red=2, NIR_Narrow(B8A)=6, SWIR2(B12)=8
                ndvi_b, nbr_b = safe_nd(pb[6], pb[2]), safe_nd(pb[6], pb[8])
                ndvi_a, nbr_a = safe_nd(pa[6], pa[2]), safe_nd(pa[6], pa[8])
                idx_b = np.stack([ndvi_b, nbr_b], axis=0).astype(np.float32)
                idx_a = np.stack([ndvi_a, nbr_a], axis=0).astype(np.float32)
                dnbr = (nbr_b - nbr_a).astype(np.float32)
                idx_b[:, ~pvm] = np.nan
                idx_a[:, ~pvm] = np.nan
                dnbr[~pvm] = np.nan

                n_valid = int(pvm.sum())
                n_burn = int(((pl == 1) & pvm).sum())
                n_other2 = int((pl == 2).sum())
                n_unb = int(((pl == 0) & pvm).sum())
                n_cld = int(pcld.sum())
                n_nd = int(pnd.sum())
                is_pos = n_burn > 0
                if is_pos:
                    ev_pos += 1
                else:
                    ev_neg += 1

                pid = f"{ev_id.replace('/', '_')}_{sen_tag}m_y{y0}_x{x0}"
                out_p = out_dir / f"{pid}.npz"
                np.savez_compressed(
                    out_p,
                    pre=pb, post=pa,
                    indices_pre=idx_b, indices_post=idx_a, dnbr=dnbr,
                    label=pl, valid_mask=pvm,
                    band_names=np.array(FLOGA_NAMES),
                    canonical_names=np.array(CANON_S2_9),
                    y0=np.int32(y0), x0=np.int32(x0),
                )
                manifest_rows.append({
                    "dataset": "floga_s2", "processing_level": "L2A_BOA", "sensor": f"Sentinel-2_{sen_tag}m",
                    "event_id": ev_id, "split": sp, "sampling_mode": mode,
                    "patch_id": pid, "path": str(out_p), "shape_hw": "256x256",
                    "res_m": round(res_deg * 111320.0, 1), "crs": crs_str, "valid_px": n_valid,
                    "burned_px": n_burn, "fresh_burn_px": 0, "old_burn_px": 0, "older_burn_px": 0,
                    "other_fire_px": n_other2, "unburned_px": n_unb, "cloud_shadow_px": n_cld,
                    "nodata_px": n_nd, "is_positive": int(is_pos), "size_bytes": out_p.stat().st_size,
                })
            print(f"    {ev_id:16s} ({sen_tag}m) -> pos={ev_pos:3d}, neg={ev_neg:3d}")


def build_similipal_inference(manifest_rows: list, rejected_rows: list):
    print("\n=== [3/3] Building Similipal inference-only patches (NO labels, strictly separate!) ===")
    sroot = PROJ / "datasets" / "similipal_gee"
    out_base = OUT_ROOT / "similipal_inference"
    stride = 192  # 25% overlap for seamless Hann-window reconstruction

    for ev in ("similipal_2021", "similipal_2023"):
        # --- Sentinel-2 L2A (20 m) ---
        sd = sroot / ev / "sentinel2"
        with rasterio.open(sd / "s2_pre_sr_20m.tif") as sp, rasterio.open(sd / "s2_post_sr_20m.tif") as sq, \
             rasterio.open(sd / "s2_pre_scl_20m.tif") as cp, rasterio.open(sd / "s2_post_scl_20m.tif") as cq, \
             rasterio.open(sd / "s2_pre_indices_20m.tif") as ip, rasterio.open(sd / "s2_post_indices_20m.tif") as iq, \
             rasterio.open(sd / "s2_dnbr_20m.tif") as dp:
            pre_r = read_named_bands(sp, SIM_S2_NAMES)
            post_r = read_named_bands(sq, SIM_S2_NAMES)
            scl_p, scl_q = cp.read(1), cq.read(1)
            idx_p, idx_q = ip.read(), iq.read()
            dnbr = dp.read(1)
            H, W = sp.height, sp.width
            crs_str = str(sp.crs)

        pre = pre_r.astype(np.float32) * 0.0001
        post = post_r.astype(np.float32) * 0.0001
        nd = np.any(pre_r == 65535, axis=0) | np.any(post_r == 65535, axis=0)
        cld = np.isin(scl_p, SCL_BAD) | np.isin(scl_q, SCL_BAD)
        vm_full = (~nd) & (~cld) & (dnbr > -9000)

        odir = out_base / ev / "s2_20m"
        odir.mkdir(parents=True, exist_ok=True)
        ys = sorted({min(y, max(0, H - PATCH_SIZE)) for y in range(0, H, stride)})
        xs = sorted({min(x, max(0, W - PATCH_SIZE)) for x in range(0, W, stride)})
        cnt = 0
        for y0 in ys:
            for x0 in xs:
                y1, x1 = y0 + PATCH_SIZE, x0 + PATCH_SIZE
                pvm = vm_full[y0:y1, x0:x1]
                if not np.any(pvm):
                    rejected_rows.append({"dataset": "similipal_s2", "event_id": ev, "split": "inference_only", "patch_id": f"{ev}_s2_y{y0}_x{x0}", "reason": "zero_valid_pixels"})
                    continue
                ip_p = idx_p[:, y0:y1, x0:x1].copy(); ip_p[ip_p < -9000] = np.nan
                iq_p = idx_q[:, y0:y1, x0:x1].copy(); iq_p[iq_p < -9000] = np.nan
                dn_p = dnbr[y0:y1, x0:x1].copy(); dn_p[dn_p < -9000] = np.nan
                pid = f"{ev}_s2_y{y0}_x{x0}"
                op = odir / f"{pid}.npz"
                np.savez_compressed(
                    op,
                    pre=pre[:, y0:y1, x0:x1], post=post[:, y0:y1, x0:x1],
                    indices_pre=ip_p, indices_post=iq_p, dnbr=dn_p,
                    valid_mask=pvm, band_names=np.array(SIM_S2_NAMES),
                    canonical_names=np.array(CANON_S2_9),
                    y0=np.int32(y0), x0=np.int32(x0),
                )
                manifest_rows.append({
                    "dataset": "similipal_s2", "processing_level": "L2A_BOA", "sensor": "Sentinel-2_20m",
                    "event_id": ev, "split": "inference_only", "sampling_mode": "sliding_stride192",
                    "patch_id": pid, "path": str(op), "shape_hw": "256x256",
                    "res_m": 20.0, "crs": crs_str, "valid_px": int(pvm.sum()),
                    "burned_px": -1, "fresh_burn_px": -1, "old_burn_px": -1, "older_burn_px": -1,
                    "other_fire_px": 0, "unburned_px": -1, "cloud_shadow_px": int(cld[y0:y1, x0:x1].sum()),
                    "nodata_px": int(nd[y0:y1, x0:x1].sum()), "is_positive": -1, "size_bytes": op.stat().st_size,
                })
                cnt += 1
        print(f"  {ev} S2 20m: {cnt} inference patches")

        # --- Landsat 8/9 C2 L2 (30 m) ---
        l_sub = "landsat8" if ev == "similipal_2021" else "landsat89"
        l_pfx = "l8" if ev == "similipal_2021" else "l89"
        ld = sroot / ev / l_sub
        with rasterio.open(ld / f"{l_pfx}_pre_sr_30m.tif") as sp, rasterio.open(ld / f"{l_pfx}_post_sr_30m.tif") as sq, \
             rasterio.open(ld / f"{l_pfx}_pre_qa_30m.tif") as cp, rasterio.open(ld / f"{l_pfx}_post_qa_30m.tif") as cq, \
             rasterio.open(ld / f"{l_pfx}_pre_indices_30m.tif") as ip, rasterio.open(ld / f"{l_pfx}_post_indices_30m.tif") as iq, \
             rasterio.open(ld / f"{l_pfx}_dnbr_30m.tif") as dp:
            pre_r = read_named_bands(sp, SIM_L89_NAMES)
            post_r = read_named_bands(sq, SIM_L89_NAMES)
            qa_p, qa_q = cp.read(1), cq.read(1)
            idx_p, idx_q = ip.read(), iq.read()
            dnbr = dp.read(1)
            H, W = sp.height, sp.width
            crs_str = str(sp.crs)

        pre = pre_r.astype(np.float32) * 0.0001
        post = post_r.astype(np.float32) * 0.0001
        nd = np.any(pre_r == 65535, axis=0) | np.any(post_r == 65535, axis=0)
        cld_p = ((qa_p & 0b11111) != 0)
        cld_q = ((qa_q & 0b11111) != 0)
        cld = cld_p | cld_q
        vm_full = (~nd) & (~cld) & (dnbr > -9000)

        odir = out_base / ev / f"{l_pfx}_30m"
        odir.mkdir(parents=True, exist_ok=True)
        ys = sorted({min(y, max(0, H - PATCH_SIZE)) for y in range(0, H, stride)})
        xs = sorted({min(x, max(0, W - PATCH_SIZE)) for x in range(0, W, stride)})
        cnt = 0
        for y0 in ys:
            for x0 in xs:
                y1, x1 = y0 + PATCH_SIZE, x0 + PATCH_SIZE
                pvm = vm_full[y0:y1, x0:x1]
                if not np.any(pvm):
                    rejected_rows.append({"dataset": "similipal_landsat", "event_id": ev, "split": "inference_only", "patch_id": f"{ev}_{l_pfx}_y{y0}_x{x0}", "reason": "zero_valid_pixels_or_excluded_east_fringe"})
                    continue
                ip_p = idx_p[:, y0:y1, x0:x1].copy(); ip_p[ip_p < -9000] = np.nan
                iq_p = idx_q[:, y0:y1, x0:x1].copy(); iq_p[iq_p < -9000] = np.nan
                dn_p = dnbr[y0:y1, x0:x1].copy(); dn_p[dn_p < -9000] = np.nan
                pid = f"{ev}_{l_pfx}_y{y0}_x{x0}"
                op = odir / f"{pid}.npz"
                np.savez_compressed(
                    op,
                    pre=pre[:, y0:y1, x0:x1], post=post[:, y0:y1, x0:x1],
                    indices_pre=ip_p, indices_post=iq_p, dnbr=dn_p,
                    valid_mask=pvm, band_names=np.array(SIM_L89_NAMES),
                    y0=np.int32(y0), x0=np.int32(x0),
                )
                manifest_rows.append({
                    "dataset": "similipal_landsat", "processing_level": "C2_L2_SR", "sensor": f"Landsat_{l_pfx}_30m",
                    "event_id": ev, "split": "inference_only", "sampling_mode": "sliding_stride192",
                    "patch_id": pid, "path": str(op), "shape_hw": "256x256",
                    "res_m": 30.0, "crs": crs_str, "valid_px": int(pvm.sum()),
                    "burned_px": -1, "fresh_burn_px": -1, "old_burn_px": -1, "older_burn_px": -1,
                    "other_fire_px": 0, "unburned_px": -1, "cloud_shadow_px": int(cld[y0:y1, x0:x1].sum()),
                    "nodata_px": int(nd[y0:y1, x0:x1].sum()), "is_positive": -1, "size_bytes": op.stat().st_size,
                })
                cnt += 1
        print(f"  {ev} Landsat 30m: {cnt} inference patches")

        # --- MODIS MOD09GA (500 m, full native 180x171 scene!) ---
        md = sroot / ev / "modis"
        with rasterio.open(md / "modis_pre_sr_500m.tif") as sp, rasterio.open(md / "modis_post_sr_500m.tif") as sq, \
             rasterio.open(md / "modis_pre_indices_500m.tif") as ip, rasterio.open(md / "modis_post_indices_500m.tif") as iq, \
             rasterio.open(md / "modis_dnbr_500m.tif") as dp:
            pre_r = read_named_bands(sp, SIM_MOD_NAMES)
            post_r = read_named_bands(sq, SIM_MOD_NAMES)
            idx_p, idx_q = ip.read(), iq.read()
            dnbr = dp.read(1)
            crs_str = str(sp.crs)
        pre = pre_r.astype(np.float32) * 0.0001
        post = post_r.astype(np.float32) * 0.0001
        nd = np.any(pre_r == 65535, axis=0) | np.any(post_r == 65535, axis=0)
        vm = (~nd) & (dnbr > -9000)
        odir = out_base / ev / "modis_500m"
        odir.mkdir(parents=True, exist_ok=True)
        op = odir / f"{ev}_modis_full_180x171.npz"
        np.savez_compressed(
            op, pre=pre, post=post, indices_pre=idx_p, indices_post=idx_q, dnbr=dnbr,
            valid_mask=vm, band_names=np.array(SIM_MOD_NAMES),
        )
        manifest_rows.append({
            "dataset": "similipal_modis", "processing_level": "C6.1_SR_median", "sensor": "MODIS_500m",
            "event_id": ev, "split": "inference_only", "sampling_mode": "full_native_scene",
            "patch_id": f"{ev}_modis_full", "path": str(op), "shape_hw": "180x171",
            "res_m": 500.0, "crs": crs_str, "valid_px": int(vm.sum()),
            "burned_px": -1, "fresh_burn_px": -1, "old_burn_px": -1, "older_burn_px": -1,
            "other_fire_px": 0, "unburned_px": -1, "cloud_shadow_px": 0,
            "nodata_px": int(nd.sum()), "is_positive": -1, "size_bytes": op.stat().st_size,
        })
        print(f"  {ev} MODIS 500m: 1 full scene (180x171)")

    # --- Normalized Terrain Conditioning Reference Array (30 m, auxiliary ONLY) ---
    dem_p = sroot / "ancillary" / "copernicus_dem_glo30_2024_similipal_30m.tif"
    with rasterio.open(dem_p) as ds:
        elev = read_named_bands(ds, ["elevation"])[0].astype(np.float32)
        slope = read_named_bands(ds, ["slope"])[0].astype(np.float32)
        asin = read_named_bands(ds, ["aspect_sin"])[0].astype(np.float32)
        acos = read_named_bands(ds, ["aspect_cos"])[0].astype(np.float32)
        crs_str = str(ds.crs)
    dem_dir = out_base / "ancillary"
    dem_dir.mkdir(parents=True, exist_ok=True)
    dem_out = dem_dir / "terrain_conditioning_30m.npz"
    np.savez_compressed(
        dem_out,
        elevation_m=elev,
        slope_deg=slope,
        elevation_norm=np.clip(elev / 1200.0, 0.0, 2.0),
        slope_norm=np.clip(slope / 90.0, 0.0, 1.0),
        aspect_sin=asin,
        aspect_cos=acos,
        role=np.array("auxiliary_terrain_conditioning_NOT_fire_label"),
    )
    print(f"  Saved auxiliary terrain array: {dem_out.name} ({dem_out.stat().st_size/1e6:.1f} MB)")


def main():
    free = shutil.disk_usage(PROJ).free
    print(f"Free disk before Phase 5B: {free/1e9:.2f} GB")
    if free < 15 * 1024**3:
        raise RuntimeError(f"Insufficient free space: {free/1e9:.2f} GB")
    OUT_ROOT.mkdir(parents=True, exist_ok=True)

    manifest_rows = []
    rejected_rows = []
    norm_acc = {}

    build_burn2scar(manifest_rows, rejected_rows, norm_acc)
    build_floga(manifest_rows, rejected_rows, norm_acc)
    build_similipal_inference(manifest_rows, rejected_rows)

    # Save train-only normalization stats
    band_map = {
        "burn2scar_s2_l1c_9band": B2S_NAMES,
        "floga_s2_l2a_9band": FLOGA_NAMES,
    }
    NORM_JSON.write_text(json.dumps(finalize_stats(norm_acc, band_map), indent=2))

    # Save patch manifest & rejected manifest
    mfields = [
        "dataset", "processing_level", "sensor", "event_id", "split", "sampling_mode",
        "patch_id", "path", "shape_hw", "res_m", "crs", "valid_px",
        "burned_px", "fresh_burn_px", "old_burn_px", "older_burn_px",
        "other_fire_px", "unburned_px", "cloud_shadow_px", "nodata_px",
        "is_positive", "size_bytes",
    ]
    with open(MANIFEST_CSV, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=mfields)
        w.writeheader()
        w.writerows(manifest_rows)

    rfields = ["dataset", "event_id", "split", "patch_id", "reason"]
    with open(REJECTED_CSV, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rfields)
        w.writeheader()
        w.writerows(rejected_rows)

    tot_bytes = sum(r["size_bytes"] for r in manifest_rows)
    print(f"\nDONE Phase 5B! Accepted={len(manifest_rows)} patches | Rejected={len(rejected_rows)} | Total={tot_bytes/1e9:.3f} GB")
    print(f"Manifest: {MANIFEST_CSV}")
    print(f"Norm stats (train-only): {NORM_JSON}")


if __name__ == "__main__":
    main()
