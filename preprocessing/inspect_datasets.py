"""Step 7 technical inspection script for burn2scar and FLOGA subsets.

Checks dimensions, band counts, spatial resolution (GSD), data types, nodata,
mask/label values, missing/corrupted files, NaN/Inf values, and CRS.
"""

from pathlib import Path
import json
import sys
import numpy as np
import rasterio
import shapefile

BASE = Path("/Users/pragya/Downloads/Papers major/wildfire_project/datasets")


def inspect_raster(path: Path):
    info = {"path": str(path), "size_bytes": path.stat().st_size, "ok": False}
    try:
        with rasterio.open(path) as src:
            data = src.read()
            info.update({
                "ok": True,
                "driver": src.driver,
                "shape": list(data.shape),  # (bands, height, width)
                "count": src.count,
                "height": src.height,
                "width": src.width,
                "dtypes": list(src.dtypes),
                "crs": str(src.crs),
                "epsg": src.crs.to_epsg() if src.crs else None,
                "res": [round(float(r), 6) for r in src.res],
                "nodata": src.nodata,
                "bounds": [round(float(b), 3) for b in src.bounds],
                "descriptions": list(src.descriptions),
                "has_colormap": bool(src.count == 1 and _safe_cmap(src)),
            })
            if np.issubdtype(data.dtype, np.floating):
                info["nan_count"] = int(np.isnan(data).sum())
                info["inf_count"] = int(np.isinf(data).sum())
                finite = data[np.isfinite(data)]
                info["min"] = float(finite.min()) if finite.size else None
                info["max"] = float(finite.max()) if finite.size else None
            else:
                info["nan_count"] = 0
                info["inf_count"] = 0
                info["min"] = int(data.min())
                info["max"] = int(data.max())
            if src.count == 1:
                vals, cnts = np.unique(data[0], return_counts=True)
                if len(vals) <= 32:
                    info["unique_values"] = {str(int(v) if np.issubdtype(data.dtype, np.integer) else float(v)): int(c) for v, c in zip(vals, cnts)}
                else:
                    info["unique_count"] = int(len(vals))
                    info["sample_values"] = [int(v) for v in vals[:10]] + [int(v) for v in vals[-5:]]
    except Exception as exc:
        info["error"] = repr(exc)
    return info


def _safe_cmap(src):
    try:
        return bool(src.colormap(1))
    except Exception:
        return False


def inspect_burn2scar():
    bdir = BASE / "burn2scar"
    manifest = json.loads((bdir / "subset_manifest.json").read_text())
    results = []
    missing = []
    corrupted = []
    mask_totals = {}
    age_min, age_max = None, None
    s2_epsgs = set()
    s2_res = set()
    s2_shapes = set()
    s2_dtypes = set()
    for row in manifest:
        for role, key in [("image", "image_path"), ("mask", "mask_path"), ("age", "age_path")]:
            p = bdir / row[key]
            if not p.exists():
                missing.append(str(p))
                continue
            r = inspect_raster(p)
            r["role"] = role
            r["fire_id"] = row["fire_id"]
            r["country"] = row["country"]
            r["split"] = row["split"]
            results.append(r)
            if not r["ok"]:
                corrupted.append(str(p))
                continue
            if role == "image":
                s2_epsgs.add(r["epsg"])
                s2_res.add(tuple(r["res"]))
                s2_shapes.add(tuple(r["shape"]))
                s2_dtypes.add(tuple(r["dtypes"]))
            elif role == "mask":
                for k, v in r.get("unique_values", {}).items():
                    mask_totals[k] = mask_totals.get(k, 0) + v
            elif role == "age":
                age_min = r["min"] if age_min is None else min(age_min, r["min"])
                age_max = r["max"] if age_max is None else max(age_max, r["max"])
    return {
        "files_checked": len(results),
        "missing": missing,
        "corrupted": corrupted,
        "image_shapes": sorted(str(x) for x in s2_shapes),
        "image_dtypes": sorted(str(x) for x in s2_dtypes),
        "image_res_m": sorted(str(x) for x in s2_res),
        "image_epsgs": sorted(e for e in s2_epsgs if e is not None),
        "mask_pixel_counts": {k: mask_totals[k] for k in sorted(mask_totals, key=lambda x: int(float(x)))},
        "age_range_days": [age_min, age_max],
        "details": results,
    }


def inspect_floga_annotations():
    v2dir = BASE / "floga" / "FLOGA-annotations" / "polygons" / "v2"
    summary = []
    for shp_path in sorted(v2dir.glob("*.shp")):
        sf = shapefile.Reader(str(shp_path))
        fields = [f[0] for f in sf.fields[1:]]
        prj = shp_path.with_suffix(".prj").read_text().strip() if shp_path.with_suffix(".prj").exists() else None
        summary.append({
            "file": shp_path.name,
            "num_records": len(sf),
            "shape_type": sf.shapeTypeName,
            "bbox": [round(float(x), 4) for x in sf.bbox],
            "fields": fields,
            "prj": prj,
            "sample_record": dict(zip(fields, [str(x) for x in sf.record(0)])) if len(sf) else None,
        })
    return summary


def inspect_floga_rasters():
    sdir = BASE / "floga" / "sample_2021_881961_635"
    if not sdir.exists():
        return {"present": False}
    files = sorted(sdir.glob("*.tiff"))
    results = []
    corrupted = []
    for p in files:
        r = inspect_raster(p)
        results.append(r)
        if not r["ok"]:
            corrupted.append(str(p))
    return {"present": True, "files_checked": len(results), "corrupted": corrupted, "details": results}


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "all"
    out = {}
    if mode in ("all", "burn2scar"):
        out["burn2scar"] = inspect_burn2scar()
    if mode in ("all", "floga_ann"):
        out["floga_annotations_v2"] = inspect_floga_annotations()
    if mode in ("all", "floga_ras"):
        out["floga_sample_rasters"] = inspect_floga_rasters()
    print(json.dumps(out, indent=2))
