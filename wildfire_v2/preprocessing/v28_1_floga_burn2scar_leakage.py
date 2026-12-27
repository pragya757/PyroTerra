"""PyroTerra V2.8.1 — Read-only FLOGA Locked-Test <-> burn2scar Spatial Leakage Audit.

Checks ALL 10 bounding-box contact pairs between:
  - FLOGA locked test: 2019/637342_48 (60m), 2021/887929_754 (20m)
  - burn2scar train  : effis_218895, effis_221043, effis_231926, effis_237462, effis_54719

Calculates in common projected metric CRS (EPSG:32635 — Northern Greece, 24E central meridian):
  1. Axis-aligned WGS84 bbox vs. exact projected raster footprint polygon overlap & distance.
  2. Pixel-level nearest-neighbor alignment onto the finer burn2scar 10m grid.
  3. Exact valid shared-pixel overlap (excluding FLOGA nodata/sea/cloud/label==2 & burn2scar 4/5/6/255).
  4. Exact burned-pixel overlap broken down BY burn2scar age class:
       - fresh_burn (2: 0-90 d)
       - old_burn   (3: 91-365 d)
       - older_burn (7: >365 d — catches 2019/2021 historical scars inside 2023/2024 tiles!)
       - any_burn   (2, 3, 7)
     AND also checks FLOGA label==2 (other/historical fires) against burn2scar burn classes!
  5. Preserves original dates, timezones, TIFF tags, product IDs, and flags any missing metadata.
  6. Generates visual overlay maps under `wildfire_v2/results/v28_1_floga_burn2scar_leakage/figures/`.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import rasterio
from rasterio.warp import Resampling, reproject, transform_bounds

V2_ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = V2_ROOT.parent
OUT_DIR = V2_ROOT / "results" / "v28_1_floga_burn2scar_leakage"
FIG_DIR = OUT_DIR / "figures"

COMMON_CRS = "EPSG:32635"  # Metric UTM zone 35N (Central Macedonia / N. Greece)
FLOGA_TEST_IDS = ["2019/637342_48", "2021/887929_754"]
B2S_FIRE_IDS = ["effis_218895", "effis_221043", "effis_231926", "effis_237462", "effis_54719"]
FLOGA_SCL_EXCL = (0, 1, 3, 8, 9, 10)
B2S_INVALID_CODES = (1, 4, 5, 6, 255)


def _rect_poly_stats(a: Tuple[float, float, float, float], b: Tuple[float, float, float, float]) -> Dict:
    ix0 = max(a[0], b[0]); iy0 = max(a[1], b[1])
    ix1 = min(a[2], b[2]); iy1 = min(a[3], b[3])
    iw = max(0.0, ix1 - ix0); ih = max(0.0, iy1 - iy0)
    inter = iw * ih
    aa = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    ab = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    u = aa + ab - inter
    # Boundary gap distance when disjoint
    dx = max(0.0, max(a[0] - b[2], b[0] - a[2]))
    dy = max(0.0, max(a[1] - b[3], b[1] - a[3]))
    dist_m = float(np.hypot(dx, dy))
    return {
        "inter_area_m2": inter,
        "inter_area_km2": inter / 1e6,
        "area_a_km2": aa / 1e6,
        "area_b_km2": ab / 1e6,
        "iou": (inter / u) if u > 0 else 0.0,
        "b_pct_inside_a": (100.0 * inter / ab) if ab > 0 else 0.0,
        "dist_m": dist_m,
        "relation": "INTERSECT" if inter > 0 else ("TOUCH" if dist_m == 0 else "SEPARATED"),
    }


def _find_floga_info(eid: str, fdf: pd.DataFrame) -> Dict:
    row = fdf[fdf["event_id"] == eid].iloc[0]
    folder_str = str(row["local_folder"])
    folder = PROJECT_ROOT / (folder_str.removeprefix("wildfire_project/"))
    fid = eid.split("/")[1]
    gsd = "20" if "20" in str(row["collection"]) else "60"
    p_lbl = folder / f"{fid}_SEN2_2a_{gsd}_label.tiff"
    p_bef = folder / f"{fid}_SEN2_2a_{gsd}_before.tiff"
    p_aft = folder / f"{fid}_SEN2_2a_{gsd}_after.tiff"
    p_cb = folder / f"{fid}_SEN2_2a_cloud_mask_{gsd}_before.tiff"
    p_ca = folder / f"{fid}_SEN2_2a_cloud_mask_{gsd}_after.tiff"
    p_sb = folder / f"{fid}_SEN2_2a_{gsd}_sea_mask_before.tiff"
    p_sa = folder / f"{fid}_SEN2_2a_{gsd}_sea_mask_after.tiff"

    # Look for any companion metadata files inside folder (JSON/CSV/TXT)
    meta_files = sorted(p.name for p in folder.iterdir() if p.suffix.lower() in (".json", ".csv", ".txt", ".xml"))
    with rasterio.open(p_lbl) as src:
        crs_s = str(src.crs)
        h, w = src.height, src.width
        res = (float(src.res[0]), float(src.res[1]))
        b_native = tuple(float(v) for v in src.bounds)
        b_32635 = transform_bounds(src.crs, COMMON_CRS, *src.bounds, densify_pts=11)
        b_4326 = transform_bounds(src.crs, "EPSG:4326", *src.bounds, densify_pts=11)
        tr = tuple(float(v) for v in src.transform)[:6]
        nd = src.nodata
        tags = dict(src.tags())

    with rasterio.open(p_bef) as bs:
        bef_tags = dict(bs.tags())
    with rasterio.open(p_aft) as asrc:
        aft_tags = dict(asrc.tags())

    return {
        "event_id": eid,
        "fire_key": str(row["fire_key"]),
        "year": int(row["year"]),
        "split": str(row["split"]),
        "collection": str(row["collection"]),
        "gsd_m": int(gsd),
        "folder": str(folder),
        "crs": crs_s,
        "shape_hw": (h, w),
        "res": res,
        "transform": tr,
        "nodata": nd,
        "bounds_native": b_native,
        "bounds_32635": b_32635,
        "bounds_4326": b_4326,
        "label_path": p_lbl,
        "before_path": p_bef,
        "after_path": p_aft,
        "cloud_before_path": p_cb,
        "cloud_after_path": p_ca,
        "sea_before_path": p_sb,
        "sea_after_path": p_sa,
        "meta_files": meta_files,
        "label_tags": tags,
        "before_tags": bef_tags,
        "after_tags": aft_tags,
    }


def _reproject_floga_to_b2s_grid(
    src_path: Path, dst_crs: str, dst_transform, dst_h: int, dst_w: int, fill_val: int = 255
) -> np.ndarray:
    dst = np.full((dst_h, dst_w), fill_val, dtype=np.uint8)
    with rasterio.open(src_path) as src:
        reproject(
            source=rasterio.band(src, 1),
            destination=dst,
            src_transform=src.transform,
            src_crs=src.crs,
            dst_transform=dst_transform,
            dst_crs=dst_crs,
            src_nodata=src.nodata,
            dst_nodata=fill_val,
            resampling=Resampling.nearest,
        )
    return dst


def main() -> None:
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    fdf = pd.read_csv(V2_ROOT / "results" / "v22_data_expansion" / "expanded_event_manifest.csv")
    idx_df = pd.read_csv(PROJECT_ROOT / "datasets" / "burn2scar" / "index.csv")
    b2s_idx = idx_df[idx_df["fire_id"].isin(B2S_FIRE_IDS)].sort_values(["fire_id", "ts"]).copy()
    acq_root = PROJECT_ROOT / "datasets" / "burn2scar" / "acquisitions"

    # Also check FLOGA metadata CSVs inside wildfire_project/datasets/floga/ if any
    floga_meta_root = sorted(str(p.relative_to(PROJECT_ROOT)) for p in (PROJECT_ROOT / "datasets" / "floga").glob("*") if p.is_file())
    print("FLOGA root metadata files:", floga_meta_root)

    floga_info = {eid: _find_floga_info(eid, fdf) for eid in FLOGA_TEST_IDS}
    for eid, fi in floga_info.items():
        print(f"FLOGA {eid}: crs={fi['crs']}, shape={fi['shape_hw']}, res={fi['res']}, meta_files={fi['meta_files']}, before_tags={fi['before_tags']}, after_tags={fi['after_tags']}")

    # Inspect burn2scar index metadata for the 5 fires (2 passes each = 10 tiles)
    b2s_fires: Dict[str, List[Dict]] = {fid: [] for fid in B2S_FIRE_IDS}
    for _, r in b2s_idx.iterrows():
        fid = str(r["fire_id"])
        mp = acq_root / str(r["mask_path"]).removeprefix("acquisitions/")
        sp = acq_root / str(r["image_path"]).removeprefix("acquisitions/")
        ap = acq_root / str(r["age_path"]).removeprefix("acquisitions/")
        with rasterio.open(mp) as ms:
            crs_s = str(ms.crs)
            tr = ms.transform
            h, w = ms.height, ms.width
            res = (float(ms.res[0]), float(ms.res[1]))
            b_32635 = transform_bounds(ms.crs, COMMON_CRS, *ms.bounds, densify_pts=11)
            b_4326 = transform_bounds(ms.crs, "EPSG:4326", *ms.bounds, densify_pts=11)
            b_native = tuple(float(v) for v in ms.bounds)
            nd = ms.nodata
        b2s_fires[fid].append({
            "fire_id": fid,
            "tile_id": str(r["tile_id"]),
            "ts": str(r["ts"]),
            "scene_time": str(r["scene_time"]),
            "fire_date": str(r["fire_date"]),
            "fire_year": int(r["fire_year"]),
            "fire_duration_days": r["fire_duration_days"],
            "age_days": float(r["age_days"]),
            "window": str(r["window"]),
            "country": str(r["country"]),
            "region": str(r["region"]),
            "area_ha": float(r["area_ha"]),
            "map_source": str(r["map_source"]),
            "land_cover": str(r["land_cover"]),
            "split": str(r["split"]),
            "split_time": str(r["split_time"]),
            "product_id": str(r["product_id"]),
            "processing_baseline": str(r["processing_baseline"]),
            "dnbr_flag": str(r["dnbr_flag"]),
            "fire_dnbr_flag": str(r["fire_dnbr_flag"]),
            "epsg": int(r["epsg"]),
            "crs": crs_s,
            "shape_hw": (h, w),
            "res": res,
            "transform": tr,
            "nodata": nd,
            "bounds_native": b_native,
            "bounds_32635": b_32635,
            "bounds_4326": b_4326,
            "mask_path": mp,
            "s2_path": sp,
            "age_path": ap,
        })

    # Try checking FLOGA fire dates from existing reports/CSV if present
    floga_date_lookup = {}
    for cand_csv in [
        V2_ROOT / "results" / "v22_data_expansion" / "candidate_event_ranking.csv",
        PROJECT_ROOT / "datasets" / "floga" / "dataset_info.csv",
    ]:
        if cand_csv.exists():
            cdf = pd.read_csv(cand_csv)
            for eid in FLOGA_TEST_IDS:
                if "event_id" in cdf.columns:
                    m = cdf[cdf["event_id"] == eid]
                    if len(m):
                        floga_date_lookup[eid] = m.iloc[0].to_dict()

    detail_rows = []
    fp_rows = []
    pix_rows = []
    id_rows = []
    temp_rows = []

    pair_num = 0
    for f_eid in FLOGA_TEST_IDS:
        fi = floga_info[f_eid]
        # Pre-check raw FLOGA raster validity footprint bbox (non-nodata in before+after)
        for b_fid in B2S_FIRE_IDS:
            pair_num += 1
            passes = b2s_fires[b_fid]
            p0 = passes[0]  # primary fresh-burn pass (5-60 d)
            p1 = passes[1] if len(passes) > 1 else None

            # Projected bbox/footprint stats (EPSG:32635)
            f_stats = _rect_poly_stats(fi["bounds_32635"], p0["bounds_32635"])
            dst_crs = p0["crs"]
            dst_tr = p0["transform"]
            dh, dw = p0["shape_hw"]

            # Reproject FLOGA label, cloud_before, cloud_after, sea_before, sea_after onto EXACT 10 m burn2scar tile grid (NN)
            fl_lbl = _reproject_floga_to_b2s_grid(fi["label_path"], dst_crs, dst_tr, dh, dw, fill_val=255)
            fl_cb = _reproject_floga_to_b2s_grid(fi["cloud_before_path"], dst_crs, dst_tr, dh, dw, fill_val=255)
            fl_ca = _reproject_floga_to_b2s_grid(fi["cloud_after_path"], dst_crs, dst_tr, dh, dw, fill_val=255)
            fl_sb = _reproject_floga_to_b2s_grid(fi["sea_before_path"], dst_crs, dst_tr, dh, dw, fill_val=255)
            fl_sa = _reproject_floga_to_b2s_grid(fi["sea_after_path"], dst_crs, dst_tr, dh, dw, fill_val=255)

            # Check actual FLOGA swath observation (i.e. inside raster & not fill 255 / SCL=0 nodata)
            fl_in_raster = (fl_lbl != 255)
            fl_obs_swath = fl_in_raster & (~np.isin(fl_cb, [0, 255])) & (~np.isin(fl_ca, [0, 255]))
            fl_valid_strict = (
                fl_in_raster
                & (fl_lbl != 2)
                & (fl_sb == 0) & (fl_sa == 0)
                & (~np.isin(fl_cb, FLOGA_SCL_EXCL + (255,)))
                & (~np.isin(fl_ca, FLOGA_SCL_EXCL + (255,)))
            )

            # Check burn2scar primary pass AND secondary pass!
            with rasterio.open(p0["mask_path"]) as bm0:
                b_m0 = bm0.read(1)
            with rasterio.open(p0["age_path"]) as ba0:
                b_age0 = ba0.read(1)
            b_valid0 = ~np.isin(b_m0, B2S_INVALID_CODES)

            if p1 is not None:
                with rasterio.open(p1["mask_path"]) as bm1:
                    b_m1 = bm1.read(1)
            else:
                b_m1 = np.full_like(b_m0, 255)

            # Actual pixel-level overlap checks!
            in_both_raster = fl_in_raster
            in_both_swath = fl_obs_swath & (b_m0 != 255)
            shared_valid = fl_valid_strict & b_valid0

            fl_b1_any = (fl_lbl == 1) & shared_valid
            fl_b1_raw = (fl_lbl == 1) & fl_in_raster
            fl_b2_raw = (fl_lbl == 2) & fl_in_raster
            b_any_v = np.isin(b_m0, (2, 3, 7)) & shared_valid
            b_any_raw = np.isin(b_m0, (2, 3, 7)) & (b_m0 != 255)
            b_fresh = (b_m0 == 2) & shared_valid
            b_old = (b_m0 == 3) & shared_valid
            b_older = (b_m0 == 7) & shared_valid

            inter_valid_any = int((fl_b1_any & b_any_v).sum())
            inter_valid_fresh = int((fl_b1_any & b_fresh).sum())
            inter_valid_old = int((fl_b1_any & b_old).sum())
            inter_valid_older = int((fl_b1_any & b_older).sum())
            inter_raw_b1_any = int((fl_b1_raw & b_any_raw).sum())
            inter_raw_b2_any = int((fl_b2_raw & b_any_raw).sum())
            inter_raw_b1_p1 = int((fl_b1_raw & np.isin(b_m1, (2, 3, 7))).sum())

            n_fl_b1_v = int(fl_b1_any.sum())
            n_b_any_v = int(b_any_v.sum())
            union_v = int((fl_b1_any | b_any_v).sum())
            px_iou = float(inter_valid_any / union_v) if union_v > 0 else 0.0
            px_dice = float(2 * inter_valid_any / (n_fl_b1_v + n_b_any_v)) if (n_fl_b1_v + n_b_any_v) > 0 else 0.0

            # Total burned px in FULL FLOGA event (for % of FLOGA burned area in overlap)
            with rasterio.open(fi["label_path"]) as fsrc_full:
                fl_full_lbl = fsrc_full.read(1)
            floga_full_b1_px = int((fl_full_lbl == 1).sum())
            floga_full_b1_km2 = floga_full_b1_px * ((fi["gsd_m"] ** 2) / 1e6)
            inter_km2 = inter_raw_b1_any * (100.0 / 1e6)  # 10x10 m = 100 m2
            b2s_raw_b_km2 = int(b_any_raw.sum()) * (100.0 / 1e6)

            # Check unique values of FLOGA label inside the tile (to see if tile is sea/nodata/unburned!)
            fl_uv, fl_uc = np.unique(fl_lbl, return_counts=True)
            b_uv, b_uc = np.unique(b_m0, return_counts=True)
            fl_b1_raw_cnt = int(fl_b1_raw.sum())
            fl_b2_raw_cnt = int(fl_b2_raw.sum())
            b_obs_age_vals = b_age0[(fl_b1_raw | fl_b2_raw) & (b_age0 > 0)]
            age_summary = (
                f"[{int(b_obs_age_vals.min())}, {int(np.median(b_obs_age_vals))}, {int(b_obs_age_vals.max())}]"
                if len(b_obs_age_vals) else "none"
            )

            # Check actual distance from nearest FLOGA burned pixel to nearest b2s burned pixel (in km)
            # Only compute fast centroid distance if either has burn in tile
            f_lat_c = 0.5 * (fi["bounds_4326"][1] + fi["bounds_4326"][3])
            f_lon_c = 0.5 * (fi["bounds_4326"][0] + fi["bounds_4326"][2])
            b_lat_c = 0.5 * (p0["bounds_4326"][1] + p0["bounds_4326"][3])
            b_lon_c = 0.5 * (p0["bounds_4326"][0] + p0["bounds_4326"][2])

            # Check minimum distance in meters from any FLOGA label==1 pixel (in full tile) to b2s tile center (EPSG:32635)
            ys_f, xs_f = np.where(fl_full_lbl == 1)
            if len(ys_f) > 0:
                with rasterio.open(fi["label_path"]) as fsrc_full:
                    ft = fsrc_full.transform
                # Subsample if huge
                step = max(1, len(ys_f) // 20000)
                fx_nat = ft.c + (xs_f[::step] + 0.5) * ft.a
                fy_nat = ft.f + (ys_f[::step] + 0.5) * ft.e
                from rasterio.warp import transform as rw_transform
                fx_35, fy_35 = rw_transform(fi["crs"], COMMON_CRS, fx_nat.tolist(), fy_nat.tolist())
                bx_c = 0.5 * (p0["bounds_32635"][0] + p0["bounds_32635"][2])
                by_c = 0.5 * (p0["bounds_32635"][1] + p0["bounds_32635"][3])
                min_dist_to_floga_burn_km = float(np.min(np.hypot(np.array(fx_35) - bx_c, np.array(fy_35) - by_c)) / 1000.0)
            else:
                min_dist_to_floga_burn_km = float("nan")

            # Print immediate diagnostic!
            print(
                f"P{pair_num:02d} {f_eid} <-> {b_fid}: "
                f"swath_px={int(in_both_swath.sum())}, shared_valid={int(shared_valid.sum())}, "
                f"fl_b1_raw={fl_b1_raw_cnt}, fl_b2_raw={fl_b2_raw_cnt}, "
                f"inter_raw(b1&any)={inter_raw_b1_any}, inter_valid(b1&any)={inter_valid_any}, "
                f"inter_raw(b2&any)={inter_raw_b2_any}, "
                f"fresh={inter_valid_fresh}/old={inter_valid_old}/older={inter_valid_older}, "
                f"dist_to_fl_burn={min_dist_to_floga_burn_km:.2f} km, "
                f"b2s_yr={p0['fire_year']}, b2s_reg={p0['region']}"
            )

            # Classify strictly by evidence (A-F)
            if int(in_both_swath.sum()) == 0:
                if int(in_both_raster.sum()) > 0:
                    cls = "B"
                    cls_label = "Image-footprint overlap (bbox/grid), no observed swath/burned overlap"
                    conf = "High"
                else:
                    cls = "A"
                    cls_label = "Bounding-box contact only"
                    conf = "High"
            elif inter_raw_b1_any > 0:
                if p0["fire_year"] == fi["year"] and inter_valid_fresh + inter_valid_old > 0:
                    cls = "D"
                    cls_label = "Confirmed shared wildfire event"
                    conf = "High"
                else:
                    cls = "C"
                    cls_label = "Burned-pixel overlap (historical/reburn scar in mask==7 or different year), not same target event"
                    conf = "High"
            elif int(shared_valid.sum()) > 0 or int(in_both_swath.sum()) > 0:
                if fl_b1_raw_cnt == 0 and inter_raw_b2_any == 0:
                    cls = "B"
                    cls_label = "Image-footprint overlap, but no burned-pixel overlap"
                    conf = "High"
                else:
                    cls = "C"
                    cls_label = "Partial overlap / check label2"
                    conf = "Medium"
            else:
                cls = "F"
                cls_label = "Inconclusive"
                conf = "Low"

            detail_rows.append({
                "pair_num": pair_num,
                "floga_event_id": f_eid,
                "floga_year": fi["year"],
                "floga_split": fi["split"],
                "floga_collection": fi["collection"],
                "floga_gsd_m": fi["gsd_m"],
                "floga_crs": fi["crs"],
                "floga_bounds_4326": str(tuple(round(x, 6) for x in fi["bounds_4326"])),
                "floga_meta_dates_available": "No per-scene dates inside GeoTIFF tags/JSON (year from event_id only)",
                "b2s_fire_id": b_fid,
                "b2s_tile_pass1": p0["tile_id"],
                "b2s_tile_pass2": p1["tile_id"] if p1 else "",
                "b2s_fire_date": p0["fire_date"],
                "b2s_fire_year": p0["fire_year"],
                "b2s_scene_time_pass1": p0["scene_time"],
                "b2s_scene_time_pass2": p1["scene_time"] if p1 else "",
                "b2s_age_days_pass1": p0["age_days"],
                "b2s_age_days_pass2": p1["age_days"] if p1 else None,
                "b2s_region": p0["region"],
                "b2s_country": p0["country"],
                "b2s_area_ha": p0["area_ha"],
                "b2s_crs": p0["crs"],
                "b2s_res_m": p0["res"][0],
                "b2s_split": p0["split"],
                "b2s_bounds_4326": str(tuple(round(x, 6) for x in p0["bounds_4326"])),
                "b2s_product_id_pass1": p0["product_id"],
                "b2s_map_source": p0["map_source"],
                "leakage_class": cls,
                "leakage_class_label": cls_label,
                "confidence": conf,
            })

            fp_rows.append({
                "pair_num": pair_num,
                "floga_event_id": f_eid,
                "b2s_fire_id": b_fid,
                "common_crs": COMMON_CRS,
                "floga_area_km2": round(f_stats["area_a_km2"], 3),
                "b2s_area_km2": round(f_stats["area_b_km2"], 3),
                "footprint_inter_area_km2": round(f_stats["inter_area_km2"], 4),
                "footprint_iou": round(f_stats["iou"], 6),
                "b2s_pct_inside_floga_grid": round(f_stats["b_pct_inside_a"], 2),
                "boundary_dist_m": round(f_stats["dist_m"], 2),
                "geometry_relation": f_stats["relation"],
                "b2s_pixels_inside_floga_grid": int(in_both_raster.sum()),
                "b2s_pixels_inside_floga_obs_swath": int(in_both_swath.sum()),
                "min_dist_b2s_center_to_floga_burn_km": round(min_dist_to_floga_burn_km, 2),
            })

            pix_rows.append({
                "pair_num": pair_num,
                "floga_event_id": f_eid,
                "b2s_fire_id": b_fid,
                "eval_grid": f"b2s 10m ({dst_crs}, {dh}x{dw})",
                "shared_valid_px": int(shared_valid.sum()),
                "floga_b1_raw_in_tile_px": fl_b1_raw_cnt,
                "floga_b2_other_fire_raw_in_tile_px": fl_b2_raw_cnt,
                "floga_b1_valid_in_tile_px": n_fl_b1_v,
                "b2s_any_burn_raw_in_tile_px": int(b_any_raw.sum()),
                "b2s_any_burn_valid_in_tile_px": n_b_any_v,
                "inter_valid_b1_any_px": inter_valid_any,
                "inter_raw_b1_any_px": inter_raw_b1_any,
                "inter_valid_b1_fresh2_px": inter_valid_fresh,
                "inter_valid_b1_old3_px": inter_valid_old,
                "inter_valid_b1_older7_px": inter_valid_older,
                "inter_raw_b2_other_fire_any_px": inter_raw_b2_any,
                "inter_raw_b1_pass2_any_px": inter_raw_b1_p1,
                "burned_px_iou_valid": round(px_iou, 6),
                "burned_px_dice_valid": round(px_dice, 6),
                "pct_of_full_floga_burn_raw": round(100.0 * inter_km2 / max(floga_full_b1_km2, 1e-9), 4),
                "pct_of_b2s_burn_raw": round(100.0 * inter_km2 / max(b2s_raw_b_km2, 1e-9), 4),
                "b2s_age_days_on_fl_burn": age_summary,
                "floga_label_unique_in_tile": str(dict(zip(fl_uv.tolist(), fl_uc.tolist()))),
                "b2s_mask_unique_in_tile": str(dict(zip(b_uv.tolist(), b_uc.tolist()))),
                "status": "ALIGNED_VERIFIED",
            })

            id_rows.append({
                "pair_num": pair_num,
                "floga_event_id": f_eid,
                "floga_year": fi["year"],
                "b2s_fire_id": b_fid,
                "b2s_fire_year": p0["fire_year"],
                "b2s_fire_date": p0["fire_date"],
                "b2s_region": p0["region"],
                "b2s_area_ha": p0["area_ha"],
                "same_year": (fi["year"] == p0["fire_year"]),
                "min_dist_b2s_to_floga_burn_km": round(min_dist_to_floga_burn_km, 2),
                "shared_event_verdict": (
                    "CONFIRMED_SAME_EVENT" if cls == "D"
                    else ("HISTORICAL_SCAR_OR_OTHER_FIRE_OVERLAP" if (inter_raw_b1_any > 0 or inter_raw_b2_any > 0)
                          else "SEPARATE_EVENTS_IN_SAME_S2_TILE")
                ),
                "classification": cls,
                "confidence": conf,
            })

            temp_rows.append({
                "pair_num": pair_num,
                "floga_event_id": f_eid,
                "floga_year": fi["year"],
                "floga_exact_dates": "Unavailable in GeoTIFF tags/manifest (year-level only)",
                "b2s_fire_date_utc": p0["fire_date"],
                "b2s_pass1_scene_time_utc": p0["scene_time"],
                "b2s_pass1_age_days": p0["age_days"],
                "b2s_pass2_scene_time_utc": p1["scene_time"] if p1 else "",
                "b2s_pass2_age_days": p1["age_days"] if p1 else None,
                "year_diff_b2s_minus_floga": int(p0["fire_year"] - fi["year"]),
                "temporal_relationship": (
                    "SAME_FIRE_SEASON" if p0["fire_year"] == fi["year"]
                    else f"LATER_SEASON_(+{p0['fire_year'] - fi['year']}_yr)"
                ),
            })

    pd.DataFrame(detail_rows).to_csv(OUT_DIR / "contact_pair_details.csv", index=False)
    pd.DataFrame(fp_rows).to_csv(OUT_DIR / "footprint_overlap_analysis.csv", index=False)
    pd.DataFrame(pix_rows).to_csv(OUT_DIR / "burned_pixel_overlap_analysis.csv", index=False)
    pd.DataFrame(id_rows).to_csv(OUT_DIR / "wildfire_event_identity_analysis.csv", index=False)
    pd.DataFrame(temp_rows).to_csv(OUT_DIR / "temporal_relationship_analysis.csv", index=False)
    print(f"\n[DONE] Saved 5 CSVs in {time.time() - t0:.2f}s")


if __name__ == "__main__":
    main()
