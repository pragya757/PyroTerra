"""Exact sub-patch coordinate recovery for CaBuAr HDF5 patches via GEE Sentinel-2 B12 matching.

Discovery documented in PyroTerra V2.5A:
  In `DarthReca/california_burned_areas`, `raw/patched/{512x512.hdf5,chabud_test.h5}` renumber
  burned-only patches sequentially (`<uuid>_0, <uuid>_1, ...`), whereas `metadata.parquet` indexes
  the full 11x11=121 grid (`patch = 0..120`). Naive join on suffix corrupts patch georeferencing.

This script recovers each patch's TRUE `metadata.parquet` grid index by matching its 16x
mean-pooled B12 (32x32) template against every candidate 512x512 sub-tile in the exact
Sentinel-2 post-fire scene (320 m thumbnail from `COPERNICUS/S2_SR_HARMONIZED`).

Strict acceptance gate:
  - `pearson_r_best >= 0.90`
  - `pearson_r_margin = r_best - r_second >= 0.05`
  - No duplicate `true_meta_patch_idx` within the same `uuid`
Any sample failing the gate is honestly flagged `coord_verified=False` (imagery-only).
"""

from __future__ import annotations

import concurrent.futures
import io
import time
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, List

import ee
import numpy as np
import pandas as pd
import rasterio
from rasterio.warp import transform_bounds

GEE_PROJECT_ID = "sonic-platform-458519-a6"
SCALE = 320.0  # 16x downsample of 20 m -> 32x32 template per 512x512 patch


def _match_one_uuid(
    uid: str,
    sids: List[str],
    all_p_df: pd.DataFrame,
    proc_root: Path,
) -> List[Dict]:
    p0 = all_p_df.iloc[0]
    parts = str(p0["name"]).split("_")
    mgrs = parts[5][1:]
    dt = datetime.strptime(parts[2][:8], "%Y%m%d")
    crs_str = f"EPSG:{int(p0['crs'])}"
    tx0 = min(float(a[0]) for a in all_p_df["x"]) - 10.0
    ty0 = max(float(a[0]) for a in all_p_df["y"]) + 10.0
    W = int(round(5490 * 20.0 / SCALE))

    # Build candidate patch thumbnails once for this scene
    raw_tile = None
    last_err = None
    for attempt in range(1, 5):
        try:
            col = (
                ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED")
                .filterDate(dt.strftime("%Y-%m-%d"), (dt + timedelta(days=1)).strftime("%Y-%m-%d"))
                .filter(ee.Filter.eq("MGRS_TILE", mgrs))
            )
            img = col.mosaic().select("B12").unmask(0).toUint16()
            req = {
                "expression": img,
                "fileFormat": "GEO_TIFF",
                "grid": {
                    "dimensions": {"width": W, "height": W},
                    "affineTransform": {
                        "scaleX": SCALE, "shearX": 0.0, "translateX": tx0,
                        "shearY": 0.0, "scaleY": -SCALE, "translateY": ty0,
                    },
                    "crsCode": crs_str,
                },
            }
            raw_bytes = ee.data.computePixels(req)
            with rasterio.open(io.BytesIO(raw_bytes)) as s:
                raw_tile = s.read(1).astype(np.float32)
            break
        except Exception as exc:
            last_err = exc
            time.sleep(2.0 * attempt)

    if raw_tile is None:
        return [
            {
                "sample_id": sid,
                "event_id": uid,
                "hdf5_patch_idx": int(sid.rsplit("_", 1)[1]),
                "true_meta_patch_idx": -1,
                "hdf5_eq_meta": False,
                "pearson_r_best": 0.0,
                "pearson_r_second": 0.0,
                "pearson_r_margin": 0.0,
                "meta_p_orig_corr": None,
                "coord_verified": False,
                "fail_reason": f"gee_error: {last_err}",
            }
            for sid in sids
        ]

    # Pre-extract 32x32 vectors for all candidate metadata patches
    cands = []
    for row in all_p_df.itertuples(index=False):
        px = int(round((float(row.x[0]) - 10.0 - tx0) / SCALE))
        py = int(round((ty0 - (float(row.y[0]) + 10.0)) / SCALE))
        if px < 0 or py < 0 or px + 32 > W or py + 32 > W:
            continue
        c_arr = raw_tile[py:py + 32, px:px + 32].ravel()
        sd = float(c_arr.std())
        if sd < 1e-3:
            continue
        c_norm = (c_arr - c_arr.mean()) / sd
        cands.append((int(row.patch), c_norm, row))

    out_rows = []
    for sid in sids:
        h_idx = int(sid.rsplit("_", 1)[1])
        pz = np.load(proc_root / "post_fire" / f"{sid}.npz")["image"][8].astype(np.float32)
        tmpl = pz.reshape(32, 16, 32, 16).mean(axis=(1, 3)).ravel()
        tsd = float(tmpl.std())
        if tsd < 1e-3 or not cands:
            out_rows.append({
                "sample_id": sid, "event_id": uid, "hdf5_patch_idx": h_idx,
                "true_meta_patch_idx": -1, "hdf5_eq_meta": False,
                "pearson_r_best": 0.0, "pearson_r_second": 0.0, "pearson_r_margin": 0.0,
                "meta_p_orig_corr": None, "coord_verified": False,
                "fail_reason": "flat_template_or_no_candidates",
            })
            continue
        t_norm = (tmpl - tmpl.mean()) / tsd

        scores = []
        orig_corr = None
        for p_id, c_norm, row_obj in cands:
            r_val = float(np.dot(t_norm, c_norm) / len(t_norm))
            scores.append((r_val, p_id, row_obj))
            if p_id == h_idx:
                orig_corr = r_val
        scores.sort(key=lambda t: t[0], reverse=True)
        r_best, p_best, row_best = scores[0]
        r_second = scores[1][0] if len(scores) > 1 else -1.0
        margin = r_best - r_second
        ok = (r_best >= 0.90) and (margin >= 0.05)

        rec = {
            "sample_id": sid,
            "event_id": uid,
            "hdf5_patch_idx": h_idx,
            "true_meta_patch_idx": int(p_best),
            "hdf5_eq_meta": bool(h_idx == p_best),
            "pearson_r_best": round(r_best, 5),
            "pearson_r_second": round(r_second, 5),
            "pearson_r_margin": round(margin, 5),
            "meta_p_orig_corr": round(orig_corr, 5) if orig_corr is not None else None,
            "coord_verified": bool(ok),
            "fail_reason": "" if ok else f"low_conf(r={r_best:.3f},margin={margin:.3f})",
        }
        if ok:
            xs = np.asarray(row_best.x, dtype=np.float64)
            ys = np.asarray(row_best.y, dtype=np.float64)
            dx = float(xs[1] - xs[0])
            dy = float(ys[1] - ys[0])
            xmin = float(xs.min()) - 0.5 * abs(dx)
            xmax = float(xs.max()) + 0.5 * abs(dx)
            ymin = float(ys.min()) - 0.5 * abs(dy)
            ymax = float(ys.max()) + 0.5 * abs(dy)
            lon_min, lat_min, lon_max, lat_max = transform_bounds(
                crs_str, "EPSG:4326", xmin, ymin, xmax, ymax, densify_pts=5
            )
            rec.update({
                "crs": crs_str,
                "utm_xmin": xmin, "utm_ymin": ymin, "utm_xmax": xmax, "utm_ymax": ymax,
                "ulx": float(xs[0]) - 0.5 * dx, "uly": float(ys[0]) - 0.5 * dy,
                "dx": dx, "dy": dy,
                "lon_min": round(lon_min, 6), "lat_min": round(lat_min, 6),
                "lon_max": round(lon_max, 6), "lat_max": round(lat_max, 6),
            })
        out_rows.append(rec)
    return out_rows


def main():
    v2 = Path("/Users/pragya/Downloads/Papers major/wildfire_project/wildfire_v2")
    raw_pq = v2 / "data" / "raw" / "cabuar" / "metadata.parquet"
    proc_root = v2 / "data" / "processed" / "cabuar"
    qual_csv = v2 / "results" / "v25_cabuar" / "cabuar_sample_quality.csv"
    out_csv1 = proc_root / "metadata" / "cabuar_recovered_patch_coords.csv"
    out_csv2 = v2 / "results" / "v25_cabuar" / "cabuar_recovered_patch_coords.csv"

    ee.Initialize(project=GEE_PROJECT_ID)
    pq = pd.read_parquet(raw_pq)
    pq_post = pq[pq["post"]].copy()
    qdf = pd.read_csv(qual_csv)

    by_uuid = qdf.groupby("event_id")["sample_id"].apply(list).to_dict()
    pq_groups = {uid: g for uid, g in pq_post.groupby("uuid")}
    print(f"Matching {len(qdf)} patches across {len(by_uuid)} unique Sentinel-2 post-fire scenes...", flush=True)

    t0 = time.time()
    results: List[Dict] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
        futs = {
            pool.submit(_match_one_uuid, uid, sids, pq_groups[uid], proc_root): uid
            for uid, sids in sorted(by_uuid.items())
        }
        for i, fut in enumerate(concurrent.futures.as_completed(futs), 1):
            results.extend(fut.result())
            if i % 50 == 0 or i == len(by_uuid):
                print(f"  [{i:3d}/{len(by_uuid)}] scenes matched ({len(results)} patches, {time.time()-t0:.1f}s)", flush=True)

    rdf = pd.DataFrame(results).sort_values("sample_id").reset_index(drop=True)
    # Check uniqueness of recovered true_meta_patch_idx within each uuid
    dup_mask = rdf["coord_verified"] & rdf.duplicated(subset=["event_id", "true_meta_patch_idx"], keep=False)
    if dup_mask.any():
        print(f"WARNING: {int(dup_mask.sum())} duplicate (event_id, true_meta_patch_idx) hits flagged unverified!")
        rdf.loc[dup_mask, "coord_verified"] = False
        rdf.loc[dup_mask, "fail_reason"] = "duplicate_meta_patch_within_uuid"

    rdf.to_csv(out_csv1, index=False)
    rdf.to_csv(out_csv2, index=False)

    n_ok = int(rdf["coord_verified"].sum())
    n_eq = int((rdf["coord_verified"] & rdf["hdf5_eq_meta"]).sum())
    n_shift = int((rdf["coord_verified"] & ~rdf["hdf5_eq_meta"]).sum())
    print(f"\n=== EXACT SUB-PATCH RECOVERY SUMMARY ({time.time()-t0:.1f}s) ===")
    print(f"  Total patches             : {len(rdf)}")
    print(f"  VERIFIED exact match      : {n_ok} / {len(rdf)} ({100*n_ok/len(rdf):.1f}%)")
    print(f"    Matched original suffix : {n_eq}")
    print(f"    RESCUED from wrong id!  : {n_shift} ({100*n_shift/max(1,n_ok):.1f}% were silently misaligned!!)")
    print(f"  Unverified (imagery-only) : {len(rdf) - n_ok}")
    if n_ok > 0:
        ok_r = rdf.loc[rdf["coord_verified"], "pearson_r_best"]
        print(f"  Verified Pearson r        : min={ok_r.min():.4f}, median={ok_r.median():.4f}, max={ok_r.max():.4f}")
    if len(rdf) - n_ok > 0:
        print("  Unverified samples:")
        print(rdf[~rdf["coord_verified"]][["sample_id", "pearson_r_best", "pearson_r_second", "fail_reason"]].head(15).to_string(index=False))


if __name__ == "__main__":
    main()
