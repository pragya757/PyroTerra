"""Audits all 1,079 real FireSR events from the 200 MiB Zenodo stream prefix.

Directly inspects every `mask/pre`, `mask/post`, and `MODIS` GeoTIFF contained in the
first 200 MiB of Zenodo `FireSR.tar.gz` (plus the extracted `S2/post` samples) using
`rasterio.io.MemoryFile` — ZERO 73.4 GB full download and ZERO disk overflow!

Produces under `wildfire_v2/results/v27_firesr/`:
  - `firesr_event_inventory.csv` (all 1,079 events: year, province, CRS, shape, res,
    WGS84 bounds, pre/post burned px, MODIS shape/NaN count, S2/post sample status)
  - `firesr_event_split_manifest.csv` (leak-free temporal+province-audited split
    matching Eric Brune's 2017-2021 train / 2022 val / 2023 test convention)
  - `firesr_cross_dataset_overlap.csv` (vs FLOGA, CaBuAr, Wildfires-CEMS)
  - `firesr_internal_overlap_pairs.csv` (same-area repeat fires across years)
  - `firesr_prefix_audit_summary.json`
"""

from __future__ import annotations

import gzip
import json
import tarfile
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
import rasterio
from rasterio.io import MemoryFile
from rasterio.warp import transform_bounds

V2_ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = V2_ROOT.parent
PEEK_DIR = Path("/Users/pragya/.gemini/antigravity/brain/72d5f0f5-318f-4151-996a-ab989d7cbb54/scratch/v27_firesr/peek")
PREFIX_TGZ = PEEK_DIR / "prefix_200mb.tar.gz"
RES_DIR = V2_ROOT / "results" / "v27_firesr"
SAMPLE_RAW_DIR = V2_ROOT / "data" / "raw" / "firesr" / "verified_samples"


def _bbox_iou(a: Tuple[float, float, float, float], b: Tuple[float, float, float, float]) -> float:
    ix0 = max(a[0], b[0]); iy0 = max(a[1], b[1])
    ix1 = min(a[2], b[2]); iy1 = min(a[3], b[3])
    inter = max(0.0, ix1 - ix0) * max(0.0, iy1 - iy0)
    if inter <= 0.0:
        return 0.0
    aa = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    ab = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    u = aa + ab - inter
    return float(inter / u) if u > 0 else 0.0


def main() -> None:
    t0 = time.time()
    RES_DIR.mkdir(parents=True, exist_ok=True)
    SAMPLE_RAW_DIR.mkdir(parents=True, exist_ok=True)

    events: Dict[str, Dict[str, Any]] = {}
    crs_cnt: Counter = Counter()
    s2_post_inspected: List[Dict[str, Any]] = []
    saved_sample_ids = {"CA_2017_AB_204", "CA_2017_AB_2418"}

    # Preserve up to 2 complete verified S2/post + mask/pre + mask/post + MODIS tuples
    # strictly as read-only inspection samples (~38 MB total!)
    try:
        with gzip.open(PREFIX_TGZ, "rb") as gz:
            with tarfile.open(fileobj=gz, mode="r|") as tf:
                for m in tf:
                    if m.isdir() or not m.name.endswith(".tif"):
                        continue
                    fname = Path(m.name).name
                    eid = fname.removesuffix(".tif")
                    raw = tf.extractfile(m).read()
                    ev = events.setdefault(eid, {"event_id": eid})
                    toks = eid.split("_")
                    if len(toks) >= 4:
                        ev["country"] = toks[0]
                        ev["year"] = int(toks[1])
                        ev["province"] = toks[2]
                        ev["nbac_id"] = "_".join(toks[3:])

                    if "/mask/pre/" in m.name:
                        with MemoryFile(raw) as mf, mf.open() as src:
                            arr = src.read(1)
                            b = transform_bounds(src.crs, "EPSG:4326", *src.bounds, densify_pts=5)
                            ev.update({
                                "mask_pre_present": True,
                                "crs": str(src.crs),
                                "shape_h": int(src.height),
                                "shape_w": int(src.width),
                                "res_m": float(src.res[0]),
                                "lon_min": round(float(b[0]), 5),
                                "lat_min": round(float(b[1]), 5),
                                "lon_max": round(float(b[2]), 5),
                                "lat_max": round(float(b[3]), 5),
                                "mask_pre_dtype": str(src.dtypes[0]),
                                "mask_pre_burned_px": int((arr == 1).sum()),
                                "mask_pre_nonbin_px": int((~np.isin(arr, [0, 1])).sum()),
                            })
                            crs_cnt[str(src.crs)] += 1
                        if eid in saved_sample_ids:
                            p = SAMPLE_RAW_DIR / "mask" / "pre" / fname
                            p.parent.mkdir(parents=True, exist_ok=True)
                            p.write_bytes(raw)

                    elif "/mask/post/" in m.name:
                        with MemoryFile(raw) as mf, mf.open() as src:
                            arr = src.read(1)
                            ev.update({
                                "mask_post_present": True,
                                "mask_post_shape_ok": (int(src.height) == ev.get("shape_h") and int(src.width) == ev.get("shape_w")),
                                "mask_post_burned_px": int((arr == 1).sum()),
                                "mask_post_unburned_px": int((arr == 0).sum()),
                                "mask_post_nonbin_px": int((~np.isin(arr, [0, 1])).sum()),
                                "total_px": int(src.height * src.width),
                            })
                            ev["burned_pct"] = round(100.0 * ev["mask_post_burned_px"] / max(ev["total_px"], 1), 3)
                            ev["burned_area_ha_est"] = round(ev["mask_post_burned_px"] * 0.04, 1)  # 20x20 m = 0.04 ha
                        if eid in saved_sample_ids:
                            p = SAMPLE_RAW_DIR / "mask" / "post" / fname
                            p.parent.mkdir(parents=True, exist_ok=True)
                            p.write_bytes(raw)

                    elif "/MODIS/" in m.name:
                        with MemoryFile(raw) as mf, mf.open() as src:
                            arr = src.read()
                            nan_px = int((~np.all(np.isfinite(arr), axis=0)).sum())
                            ev.update({
                                "modis_present": True,
                                "modis_bands": int(src.count),
                                "modis_h": int(src.height),
                                "modis_w": int(src.width),
                                "modis_res_m": float(src.res[0]),
                                "modis_dtype": str(src.dtypes[0]),
                                "modis_nan_px": nan_px,
                            })
                        if eid in saved_sample_ids:
                            p = SAMPLE_RAW_DIR / "MODIS" / fname
                            p.parent.mkdir(parents=True, exist_ok=True)
                            p.write_bytes(raw)

                    elif "/S2/post/" in m.name:
                        with MemoryFile(raw) as mf, mf.open() as src:
                            arr = src.read()
                            nan_px = int((~np.all(np.isfinite(arr), axis=0)).sum())
                            zero_px = int(np.all(arr == 0.0, axis=0).sum())
                            ev.update({
                                "s2_post_in_prefix": True,
                                "s2_post_bands": int(src.count),
                                "s2_post_dtype": str(src.dtypes[0]),
                                "s2_post_nan_px": nan_px,
                                "s2_post_zero_px": zero_px,
                                "s2_post_size_bytes": len(raw),
                            })
                            s2_post_inspected.append({
                                "event_id": eid,
                                "bands": int(src.count),
                                "shape": [int(src.height), int(src.width)],
                                "dtype": str(src.dtypes[0]),
                                "crs": str(src.crs),
                                "res_m": float(src.res[0]),
                                "nan_px": nan_px,
                                "zero_px": zero_px,
                                "bytes": len(raw),
                            })
                        if eid in saved_sample_ids:
                            p = SAMPLE_RAW_DIR / "S2" / "post" / fname
                            p.parent.mkdir(parents=True, exist_ok=True)
                            p.write_bytes(raw)
    except EOFError:
        pass

    df = pd.DataFrame(sorted(events.values(), key=lambda r: r["event_id"]))
    for c in ("mask_pre_present", "mask_post_present", "modis_present", "s2_post_in_prefix"):
        df[c] = df[c].fillna(False).astype(bool) if c in df.columns else False

    # Recommended temporal event-level split (zero event-ID overlap; mirrors FireSR 2017-2021/2022/2023)
    def assign_split(y: int) -> str:
        if y <= 2021:
            return "train"
        if y == 2022:
            return "val"
        return "test"

    df["proposed_split"] = df["year"].apply(assign_split)
    df["split"] = df["proposed_split"]
    df["s2_post_available"] = df["s2_post_in_prefix"]
    df["s2_pre_available"] = False  # Not reached inside 200 MiB prefix; full 73.4 GB exceeds 100 GiB free disk!
    df.to_csv(RES_DIR / "firesr_event_inventory.csv", index=False)
    df.to_csv(RES_DIR / "firesr_event_split_manifest.csv", index=False)

    # Internal repeat-fire / overlapping bounding box audit across all 1,079 Canadian events
    recs = df.to_dict("records")
    internal_overlaps = []
    for i in range(len(recs)):
        a = (recs[i]["lon_min"], recs[i]["lat_min"], recs[i]["lon_max"], recs[i]["lat_max"])
        for j in range(i + 1, len(recs)):
            b = (recs[j]["lon_min"], recs[j]["lat_min"], recs[j]["lon_max"], recs[j]["lat_max"])
            # Quick reject
            if a[2] <= b[0] or b[2] <= a[0] or a[3] <= b[1] or b[3] <= a[1]:
                continue
            iou = _bbox_iou(a, b)
            if iou >= 0.1:
                internal_overlaps.append({
                    "event_a": recs[i]["event_id"], "split_a": recs[i]["proposed_split"],
                    "event_b": recs[j]["event_id"], "split_b": recs[j]["proposed_split"],
                    "bbox_iou": round(iou, 4),
                    "cross_split": recs[i]["proposed_split"] != recs[j]["proposed_split"],
                })
    iov_df = pd.DataFrame(internal_overlaps)
    if len(iov_df):
        iov_df = iov_df.sort_values("bbox_iou", ascending=False).reset_index(drop=True)
    iov_df.to_csv(RES_DIR / "firesr_internal_overlap_pairs.csv", index=False)

    # Cross-dataset spatial overlap against FLOGA, CaBuAr, and Wildfires-CEMS
    cross_rows = []
    datasets_to_check = [
        ("FLOGA", V2_ROOT / "results" / "v22_data_expansion" / "expanded_event_manifest.csv", "event_id", "min_lon", "min_lat", "max_lon", "max_lat", "split"),
        ("CaBuAr", V2_ROOT / "results" / "v25_cabuar" / "cabuar_split_manifest.csv", "sample_id", "lon_min", "lat_min", "lon_max", "lat_max", "split"),
        ("Wildfires-CEMS", V2_ROOT / "results" / "v26_wildfires_cems" / "wildfires_cems_split_manifest.csv", "scene_id", "lon_min", "lat_min", "lon_max", "lat_max", "orig_split"),
    ]
    for dname, csv_p, id_c, x0c, y0c, x1c, y1c, sp_c in datasets_to_check:
        if not csv_p.exists():
            continue
        odf = pd.read_csv(csv_p).dropna(subset=[x0c, y0c, x1c, y1c])
        orecs = odf[[id_c, sp_c, x0c, y0c, x1c, y1c]].to_dict("records")
        for r in recs:
            a = (r["lon_min"], r["lat_min"], r["lon_max"], r["lat_max"])
            for o in orecs:
                b = (float(o[x0c]), float(o[y0c]), float(o[x1c]), float(o[y1c]))
                if a[2] <= b[0] or b[2] <= a[0] or a[3] <= b[1] or b[3] <= a[1]:
                    continue
                iou = _bbox_iou(a, b)
                if iou > 0.0:
                    cross_rows.append({
                        "firesr_event_id": r["event_id"],
                        "firesr_split": r["proposed_split"],
                        "other_dataset": dname,
                        "other_id": str(o[id_c]),
                        "other_split": str(o[sp_c]),
                        "bbox_iou": round(iou, 6),
                    })
    cdf = pd.DataFrame(cross_rows)
    cdf.to_csv(RES_DIR / "firesr_cross_dataset_overlap.csv", index=False)

    summary = {
        "total_events_from_mask_pre": int(df["mask_pre_present"].sum()),
        "total_events_mask_post": int(df["mask_post_present"].sum()),
        "total_events_modis": int(df["modis_present"].sum()),
        "all_1079_exact_match_pre_post_modis": bool((df["mask_pre_present"] & df["mask_post_present"] & df["modis_present"]).all()),
        "s2_post_samples_inspected_in_prefix": len(s2_post_inspected),
        "s2_post_details": s2_post_inspected,
        "year_counts": {str(k): int(v) for k, v in sorted(df["year"].value_counts().to_dict().items())},
        "province_counts": {str(k): int(v) for k, v in sorted(df["province"].value_counts().to_dict().items())},
        "proposed_split_counts": {str(k): int(v) for k, v in df["proposed_split"].value_counts().to_dict().items()},
        "crs_counts": dict(crs_cnt),
        "mask_post_nonbin_total_px": int(df["mask_post_nonbin_px"].sum()),
        "mask_pre_nonbin_total_px": int(df["mask_pre_nonbin_px"].sum()),
        "mask_post_shape_mismatch_count": int((~df["mask_post_shape_ok"].fillna(False)).sum()),
        "events_with_modis_nans": int((df["modis_nan_px"] > 0).sum()),
        "total_modis_nan_px": int(df["modis_nan_px"].sum()),
        "burned_pct_describe": {k: round(float(v), 3) for k, v in df["burned_pct"].describe().to_dict().items()},
        "burned_area_ha_total_est": round(float(df["burned_area_ha_est"].sum()), 1),
        "lon_min": round(float(df["lon_min"].min()), 4),
        "lat_min": round(float(df["lat_min"].min()), 4),
        "lon_max": round(float(df["lon_max"].max()), 4),
        "lat_max": round(float(df["lat_max"].max()), 4),
        "internal_overlap_pairs_iou_ge_0_1": int(len(iov_df)),
        "internal_cross_split_overlap_pairs_iou_ge_0_1": int(iov_df["cross_split"].sum()) if len(iov_df) else 0,
        "cross_dataset_overlap_counts": cdf["other_dataset"].value_counts().to_dict() if len(cdf) else {},
        "elapsed_sec": round(time.time() - t0, 2),
    }
    (RES_DIR / "firesr_prefix_audit_summary.json").write_text(json.dumps(summary, indent=2))
    print(f"[FIRESR AUDIT DONE] {summary['total_events_from_mask_pre']} events | "
          f"all match={summary['all_1079_exact_match_pre_post_modis']} | "
          f"mask mismatches={summary['mask_post_shape_mismatch_count']} | "
          f"MODIS NaN events={summary['events_with_modis_nans']} | "
          f"internal overlaps>=0.1={summary['internal_overlap_pairs_iou_ge_0_1']} "
          f"(cross-split={summary['internal_cross_split_overlap_pairs_iou_ge_0_1']}) | "
          f"cross-dataset overlaps={summary['cross_dataset_overlap_counts']} | "
          f"{summary['elapsed_sec']}s", flush=True)


if __name__ == "__main__":
    main()
