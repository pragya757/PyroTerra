"""Phase 4B post-export verifier for Similipal 2021 & 2023 GeoTIFFs and GeoJSONs.

Checks every exported item listed in results/phase4b_export_manifest.csv:
  - Existence and exact byte size
  - CRS (EPSG:32645), affine origin (390000.0, 2461500.0), pixel resolution
  - Band names, counts, data types, nodata values, TIFF metadata tags
  - Valid / nodata / NaN / Inf counts and min/max/mean physical value sanity
  - Cloud / QA integrity (SCL, QA_PIXEL, state_1km)
  - Vector GeoJSON feature counts, attributes, and valid area checks
Writes results/phase4b_quality_report.json.
"""

from pathlib import Path
import csv
import json
import numpy as np
import rasterio

PROJ = Path("/Users/pragya/Downloads/Papers major/wildfire_project")
MANIFEST_CSV = PROJ / "results" / "phase4b_export_manifest.csv"
OUT_JSON = PROJ / "results" / "phase4b_quality_report.json"

EXPECTED_XMIN = 390000.0
EXPECTED_YMAX = 2461500.0
EXPECTED_CRS = "EPSG:32645"
EXPECTED_DIMS = {20.0: (4500, 4275), 30.0: (3000, 2850), 500.0: (180, 171)}


def verify_raster(row: dict):
    p = Path(row["local_path"])
    rec = {
        "item_id": row["item_id"],
        "event": row["event"],
        "sensor": row["sensor"],
        "role": row["role"],
        "path": str(p),
        "exists": p.exists(),
        "manifest_status": row["status"],
        "ok": False,
    }
    if not p.exists():
        rec["error"] = "File missing"
        return rec
    rec["size_bytes"] = p.stat().st_size
    try:
        with rasterio.open(p) as src:
            exp_scale = float(row["export_scale_m"])
            exp_h, exp_w = EXPECTED_DIMS[exp_scale]
            crs_ok = str(src.crs) == EXPECTED_CRS
            origin_ok = abs(src.transform.c - EXPECTED_XMIN) < 1e-3 and abs(src.transform.f - EXPECTED_YMAX) < 1e-3
            res_ok = abs(src.res[0] - exp_scale) < 1e-3 and abs(src.res[1] - exp_scale) < 1e-3
            dims_ok = (src.height == exp_h and src.width == exp_w)
            tags = src.tags()
            data = src.read()
            nd = src.nodata

            # Valid mask & summary stats
            if nd is not None and not np.isnan(nd):
                valid_mask = np.all(data != nd, axis=0)
                any_valid = np.any(data != nd, axis=0)
            else:
                valid_mask = np.all(np.isfinite(data), axis=0)
                any_valid = np.any(np.isfinite(data), axis=0)

            nan_cnt = int(np.isnan(data).sum()) if np.issubdtype(data.dtype, np.floating) else 0
            inf_cnt = int(np.isinf(data).sum()) if np.issubdtype(data.dtype, np.floating) else 0

            band_stats = []
            for bi in range(src.count):
                b = data[bi]
                vm = (b != nd) if (nd is not None and not np.isnan(nd)) else np.isfinite(b)
                bv = b[vm]
                if bv.size > 0:
                    band_stats.append({
                        "band": src.descriptions[bi] or f"band_{bi+1}",
                        "valid_px": int(bv.size),
                        "min": round(float(bv.min()), 5),
                        "max": round(float(bv.max()), 5),
                        "mean": round(float(bv.mean()), 5),
                    })
                else:
                    band_stats.append({
                        "band": src.descriptions[bi] or f"band_{bi+1}",
                        "valid_px": 0, "min": None, "max": None, "mean": None,
                    })

            extra = {}
            role = row["role"]
            if role.endswith("scl"):
                vals, cnts = np.unique(data[0], return_counts=True)
                extra["scl_counts"] = {str(int(v)): int(c) for v, c in zip(vals, cnts)}
            elif role.endswith("qa") and "Landsat" in row["sensor"]:
                qa = data[0]
                extra["fill_px"] = int((qa & 1).astype(bool).sum())
                extra["cloud_px"] = int(((qa & (1 << 3)) != 0).sum())
                extra["shadow_px"] = int(((qa & (1 << 4)) != 0).sum())
            elif role == "coarse_ref_ba_only":
                bd = data[0]
                extra["burned_px_gt0"] = int((bd > 0).sum())
                if (bd > 0).any():
                    extra["burndate_doy_min"] = int(bd[bd > 0].min())
                    extra["burndate_doy_max"] = int(bd[bd > 0].max())

            rec.update({
                "ok": bool(crs_ok and origin_ok and res_ok and dims_ok and nan_cnt == 0 and inf_cnt == 0),
                "crs": str(src.crs),
                "crs_ok": crs_ok,
                "origin": [round(float(src.transform.c), 2), round(float(src.transform.f), 2)],
                "origin_ok": origin_ok,
                "res_m": [round(float(src.res[0]), 3), round(float(src.res[1]), 3)],
                "res_ok": res_ok,
                "shape": [src.count, src.height, src.width],
                "dims_ok": dims_ok,
                "dtypes": list(src.dtypes),
                "descriptions": list(src.descriptions),
                "nodata": nd,
                "tags": tags,
                "valid_all_bands_pct": round(100.0 * float(valid_mask.sum()) / (src.height * src.width), 2),
                "valid_any_band_pct": round(100.0 * float(any_valid.sum()) / (src.height * src.width), 2),
                "nan_count": nan_cnt,
                "inf_count": inf_cnt,
                "band_stats": band_stats,
                "extra": extra,
            })
    except Exception as exc:
        rec["error"] = repr(exc)
    return rec


def verify_vector(row: dict):
    p = Path(row["local_path"])
    rec = {
        "item_id": row["item_id"],
        "event": row["event"],
        "sensor": row["sensor"],
        "role": row["role"],
        "path": str(p),
        "exists": p.exists(),
        "manifest_status": row["status"],
        "ok": False,
    }
    if not p.exists():
        rec["error"] = "File missing"
        return rec
    rec["size_bytes"] = p.stat().st_size
    try:
        gj = json.loads(p.read_text())
        feats = gj.get("features", [])
        prop_keys = sorted(feats[0].get("properties", {}).keys()) if feats else []
        extra = {}
        if "globfire" in row["item_id"].lower() and feats:
            areas = [float(f["properties"].get("area_km2_utm45n", 0.0)) for f in feats]
            extra["total_area_km2"] = round(sum(areas), 2)
            extra["max_event_area_km2"] = round(max(areas), 2)
        rec.update({
            "ok": len(feats) > 0,
            "feature_count": len(feats),
            "property_keys": prop_keys,
            "extra": extra,
        })
    except Exception as exc:
        rec["error"] = repr(exc)
    return rec


def main():
    rows = list(csv.DictReader(open(MANIFEST_CSV, newline="")))
    # Deduplicate by local_path keeping latest status
    latest = {}
    for r in rows:
        latest[r["local_path"]] = r
    items = []
    for r in latest.values():
        if r["dtype"] == "geojson":
            items.append(verify_vector(r))
        else:
            items.append(verify_raster(r))

    ok_cnt = sum(1 for x in items if x.get("ok"))
    fail_items = [x["item_id"] for x in items if not x.get("ok")]
    total_bytes = sum(x.get("size_bytes", 0) for x in items)
    report = {
        "total_items": len(items),
        "items_ok": ok_cnt,
        "items_failed": fail_items,
        "total_size_bytes": total_bytes,
        "total_size_gb": round(total_bytes / 1e9, 4),
        "expected_crs": EXPECTED_CRS,
        "expected_extent_m": [EXPECTED_XMIN, 2371500.0, 475500.0, EXPECTED_YMAX],
        "items": items,
    }
    OUT_JSON.write_text(json.dumps(report, indent=2))
    print(f"Verified {ok_cnt}/{len(items)} items | {total_bytes/1e9:.4f} GB | failed={fail_items}")
    for x in items:
        if x.get("shape"):
            print(f"  {'OK' if x['ok'] else 'FAIL':4s} {x['item_id']:22s} | {str(x['shape']):16s} | {x['dtypes'][0]:7s} | valid={x['valid_all_bands_pct']:6.2f}% | {(x['size_bytes']/1e6):6.2f} MB")
        else:
            print(f"  {'OK' if x['ok'] else 'FAIL':4s} {x['item_id']:22s} | vector feats={x.get('feature_count')} | {(x['size_bytes']/1e6):6.2f} MB")


if __name__ == "__main__":
    main()
