"""Task 4 data quality verifier for all locally downloaded burn2scar fires (original 8 + 292 Phase 1 = 300 fires / 600 tiles / 1,800 GeoTIFFs)."""

import json
from pathlib import Path
import numpy as np
import pandas as pd
import rasterio

PROJ = Path("/Users/pragya/Downloads/Papers major/wildfire_project")
BDIR = PROJ / "datasets" / "burn2scar"
OUT_JSON = PROJ / "results" / "burn2scar_phase1_quality.json"


def main():
    orig = pd.DataFrame(json.loads((BDIR / "subset_manifest.json").read_text()))
    idx_df = pd.read_csv(BDIR / "index.csv")
    # Merge original with index metadata to get fire_year, etc.
    orig_full = idx_df[idx_df["fire_id"].isin(set(orig["fire_id"]))].copy()
    p1 = pd.read_csv(BDIR / "phase1_selected_tiles.csv")
    p1_full = idx_df[idx_df["fire_id"].isin(set(p1["fire_id"]))].copy()

    combined = pd.concat([orig_full, p1_full], ignore_index=True).drop_duplicates(subset=["tile_id"])
    print(f"Checking {len(combined)} tiles across {combined['fire_id'].nunique()} distinct fires...")

    missing = []
    corrupted = []
    shape_mismatch = []
    crs_mismatch = []
    nan_inf_files = []

    image_shapes = set()
    image_dtypes = set()
    image_res = set()
    image_epsgs = set()
    image_nodatas = set()
    band_desc = set()
    mask_dtypes = set()
    mask_nodatas = set()
    age_min, age_max = None, None
    img_min, img_max = None, None

    mask_counts = {}
    has_fresh = 0
    has_fresh_or_old = 0
    has_any_burn = 0
    has_cloud_or_shadow = 0
    valid_pairs = 0

    for _, r in combined.iterrows():
        ip = BDIR / r["image_path"]
        mp = BDIR / r["mask_path"]
        ap = BDIR / r["age_path"]
        for p in (ip, mp, ap):
            if not p.exists():
                missing.append(str(p))
        if not (ip.exists() and mp.exists() and ap.exists()):
            continue
        try:
            with rasterio.open(ip) as si, rasterio.open(mp) as sm, rasterio.open(ap) as sa:
                img = si.read()
                msk = sm.read(1)
                age = sa.read(1)
                image_shapes.add(str(img.shape))
                image_dtypes.add(str(si.dtypes[0]))
                image_res.add(str((round(float(si.res[0]), 4), round(float(si.res[1]), 4))))
                if si.crs:
                    image_epsgs.add(int(si.crs.to_epsg()))
                image_nodatas.add(str(si.nodata))
                band_desc.add(str(si.descriptions))
                mask_dtypes.add(str(sm.dtypes[0]))
                mask_nodatas.add(str(sm.nodata))
                if img.shape[1:] != msk.shape or img.shape[1:] != age.shape:
                    shape_mismatch.append(r["tile_id"])
                if si.crs != sm.crs or si.crs != sa.crs:
                    crs_mismatch.append(r["tile_id"])
                if np.issubdtype(img.dtype, np.floating) and not np.all(np.isfinite(img)):
                    nan_inf_files.append(str(ip))
                im_mn, im_mx = int(img.min()), int(img.max())
                img_min = im_mn if img_min is None else min(img_min, im_mn)
                img_max = im_mx if img_max is None else max(img_max, im_mx)
                ag_mn, ag_mx = int(age.min()), int(age.max())
                age_min = ag_mn if age_min is None else min(age_min, ag_mn)
                age_max = ag_mx if age_max is None else max(age_max, ag_mx)
                vals, cnts = np.unique(msk, return_counts=True)
                d = {}
                for v, c in zip(vals, cnts):
                    iv = int(v)
                    ic = int(c)
                    d[iv] = ic
                    mask_counts[str(iv)] = mask_counts.get(str(iv), 0) + ic
                c2, c3, c4, c5, c7 = d.get(2, 0), d.get(3, 0), d.get(4, 0), d.get(5, 0), d.get(7, 0)
                if c2 > 0:
                    has_fresh += 1
                if c2 + c3 > 0:
                    has_fresh_or_old += 1
                if c2 + c3 + c7 > 0:
                    has_any_burn += 1
                if c4 + c5 > 0:
                    has_cloud_or_shadow += 1
                if img.shape == (13, 256, 256) and msk.shape == (256, 256) and si.crs == sm.crs and np.any(img != 0) and np.any(msk != 255):
                    valid_pairs += 1
        except Exception as exc:
            corrupted.append({"tile_id": r["tile_id"], "error": repr(exc)})

    total_px = sum(mask_counts.values())
    fire_meta = combined.groupby("fire_id").agg(
        country=("country", "first"),
        fire_year=("fire_year", "first"),
        split=("split", "first"),
        area_ha=("area_ha", "first"),
    )
    out = {
        "distinct_fires": int(combined["fire_id"].nunique()),
        "original_fires": int(orig_full["fire_id"].nunique()),
        "phase1_new_fires": int(p1_full["fire_id"].nunique()),
        "total_tiles": int(len(combined)),
        "total_geotiffs_expected": int(len(combined) * 3),
        "valid_image_mask_pairs": valid_pairs,
        "missing_files": missing,
        "corrupted_tiles": corrupted,
        "shape_mismatches": shape_mismatch,
        "crs_mismatches": crs_mismatch,
        "nan_inf_files": nan_inf_files,
        "image_shapes": sorted(image_shapes),
        "image_dtypes": sorted(image_dtypes),
        "image_res_m": sorted(image_res),
        "image_epsgs": sorted(image_epsgs),
        "image_nodatas": sorted(image_nodatas),
        "band_descriptions": sorted(band_desc),
        "image_value_range": [img_min, img_max],
        "mask_dtypes": sorted(mask_dtypes),
        "mask_nodatas": sorted(mask_nodatas),
        "age_range_days": [age_min, age_max],
        "fires_by_country": fire_meta["country"].value_counts().sort_index().to_dict(),
        "fires_by_year": {str(k): int(v) for k, v in fire_meta["fire_year"].value_counts().sort_index().items()},
        "fires_by_split": fire_meta["split"].value_counts().sort_index().to_dict(),
        "tiles_by_split": combined["split"].value_counts().sort_index().to_dict(),
        "area_ha_min_median_max": [float(fire_meta["area_ha"].min()), float(fire_meta["area_ha"].median()), float(fire_meta["area_ha"].max())],
        "mask_pixel_counts": {k: mask_counts[k] for k in sorted(mask_counts, key=int)},
        "mask_pixel_pct": {k: round(100.0 * mask_counts[k] / total_px, 3) for k in sorted(mask_counts, key=int)},
        "total_pixels": total_px,
        "tiles_with_fresh_burn_2": has_fresh,
        "tiles_with_fresh_or_old_2_3": has_fresh_or_old,
        "tiles_with_any_burn_2_3_7": has_any_burn,
        "tiles_with_cloud_or_shadow_4_5": has_cloud_or_shadow,
    }
    OUT_JSON.write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
