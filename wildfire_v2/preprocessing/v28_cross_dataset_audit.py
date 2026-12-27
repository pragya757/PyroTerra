"""PyroTerra V2.8 — Read-only 5x5 cross-dataset overlap, leakage & provenance audit.

Directly checks WGS84 bounding boxes across ALL 5 datasets:
  1. FLOGA V2 (46 events, Greece/Aegean)
  2. CaBuAr V2.5A (600 georeferenced patches, California)
  3. Wildfires-CEMS V2.6A (433 scenes / 246 AOIs, global CEMS)
  4. FireSR V2.7A (1,079 events, Canada)
  5. burn2scar Phase 5B (300 fires / 597 tiles, IT/ES/FR/EL)

Outputs under `wildfire_v2/results/v28_cross_dataset_audit/`:
  - `pairwise_overlap_summary.json`
  - `pairwise_overlap_detail.csv`
  - `burn2scar_internal_audit.json`
  - `dataset_capability_matrix.csv`
  - `model_dataset_compatibility_matrix.csv`
"""

from __future__ import annotations

import json
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import rasterio
from rasterio.warp import transform_bounds

V2_ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = V2_ROOT.parent
OUT_DIR = V2_ROOT / "results" / "v28_cross_dataset_audit"


def _iou(a: Tuple[float, float, float, float], b: Tuple[float, float, float, float]) -> float:
    ix0 = max(a[0], b[0]); iy0 = max(a[1], b[1])
    ix1 = min(a[2], b[2]); iy1 = min(a[3], b[3])
    inter = max(0.0, ix1 - ix0) * max(0.0, iy1 - iy0)
    if inter <= 0.0:
        return 0.0
    aa = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    ab = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    u = aa + ab - inter
    return float(inter / u) if u > 0 else 0.0


def load_burn2scar_events() -> Tuple[List[Dict], Dict]:
    pm = pd.read_csv(PROJECT_ROOT / "results" / "phase5b_patch_manifest.csv")
    b2s = pm[pm["dataset"] == "burn2scar"].copy()
    sel_p = PROJECT_ROOT / "datasets" / "burn2scar" / "phase1_selected_tiles.csv"
    sel_df = pd.read_csv(sel_p) if sel_p.exists() else pd.DataFrame()
    country_map = {}
    year_map = {}
    if len(sel_df):
        for _, r in sel_df.iterrows():
            country_map[str(r["fire_id"])] = str(r["country"])
            year_map[str(r["fire_id"])] = int(r["fire_year"])

    acq_root = PROJECT_ROOT / "datasets" / "burn2scar" / "acquisitions"
    events: Dict[str, Dict] = {}
    n_tifs = 0
    for _, r in b2s.iterrows():
        fid = str(r["event_id"])
        if fid in events:
            continue
        fdir = acq_root / fid
        if not fdir.is_dir():
            continue
        s2s = sorted(fdir.rglob("*_s2.tif"))
        if not s2s:
            continue
        with rasterio.open(s2s[0]) as src:
            b = transform_bounds(src.crs, "EPSG:4326", *src.bounds, densify_pts=5)
            n_tifs += len(s2s)
            events[fid] = {
                "dataset": "burn2scar",
                "id": fid,
                "split": str(r["split"]),
                "country": country_map.get(fid, "UNK"),
                "year": year_map.get(fid, None),
                "bbox": (float(b[0]), float(b[1]), float(b[2]), float(b[3])),
                "n_passes": len(s2s),
            }

    ev_list = list(events.values())
    # Internal overlap check across the 300 burn2scar fires
    int_pairs = 0
    int_cross = 0
    max_int_iou = 0.0
    for i in range(len(ev_list)):
        for j in range(i + 1, len(ev_list)):
            iou = _iou(ev_list[i]["bbox"], ev_list[j]["bbox"])
            if iou > 0.0:
                int_pairs += 1
                max_int_iou = max(max_int_iou, iou)
                if ev_list[i]["split"] != ev_list[j]["split"]:
                    int_cross += 1

    # Check if two-pass acquisitions have same bbox and age days
    b2s_sel_stats = {}
    if len(sel_df):
        b2s_sel_stats = {
            "selected_csv_rows": int(len(sel_df)),
            "selected_csv_fires": int(sel_df["fire_id"].nunique()),
            "countries": {str(k): int(v) for k, v in sel_df.groupby("country")["fire_id"].nunique().to_dict().items()},
            "years": {str(k): int(v) for k, v in sorted(sel_df.groupby("fire_year")["fire_id"].nunique().to_dict().items())},
            "age_days_min_med_max": [float(sel_df["age_days"].min()), float(sel_df["age_days"].median()), float(sel_df["age_days"].max())],
            "fire_dnbr_flag_counts": {str(k): int(v) for k, v in sel_df["fire_dnbr_flag"].value_counts(dropna=False).to_dict().items()} if "fire_dnbr_flag" in sel_df.columns else {},
        }

    # Note: phase5b manifest has 300 fires vs phase1_selected_tiles.csv 292 fires
    audit = {
        "phase5b_patches": int(len(b2s)),
        "phase5b_events": int(len(ev_list)),
        "phase5b_splits_events": {str(k): int(v) for k, v in b2s.groupby("split")["event_id"].nunique().to_dict().items()},
        "raw_s2_tifs_scanned": int(n_tifs),
        "crs_count_unique": int(b2s["crs"].nunique()),
        "passes_per_fire": {str(k): int(v) for k, v in Counter(e["n_passes"] for e in ev_list).items()},
        "internal_overlap_pairs_gt0": int(int_pairs),
        "internal_cross_split_overlap_pairs_gt0": int(int_cross),
        "internal_max_iou": round(float(max_int_iou), 5),
        "bbox_lonlat": [
            round(min(e["bbox"][0] for e in ev_list), 4),
            round(min(e["bbox"][1] for e in ev_list), 4),
            round(max(e["bbox"][2] for e in ev_list), 4),
            round(max(e["bbox"][3] for e in ev_list), 4),
        ],
        **b2s_sel_stats,
    }
    return ev_list, audit


def load_other_datasets() -> Dict[str, List[Dict]]:
    out: Dict[str, List[Dict]] = {}
    # 1. FLOGA V2 (46 events)
    fdf = pd.read_csv(V2_ROOT / "results" / "v22_data_expansion" / "expanded_event_manifest.csv")
    out["FLOGA"] = [
        {
            "dataset": "FLOGA", "id": str(r["event_id"]), "split": str(r["split"]),
            "year": int(r["year"]),
            "bbox": (float(r["min_lon"]), float(r["min_lat"]), float(r["max_lon"]), float(r["max_lat"])),
        }
        for _, r in fdf.iterrows()
    ]
    # 2. CaBuAr (600 georeferenced patches grouped by event bbox)
    cdf = pd.read_csv(V2_ROOT / "results" / "v25_cabuar" / "cabuar_split_manifest.csv")
    cdf = cdf.dropna(subset=["lon_min", "lat_min", "lon_max", "lat_max"])
    out["CaBuAr"] = [
        {
            "dataset": "CaBuAr", "id": str(r["sample_id"]), "split": str(r["split"]),
            "year": None,
            "bbox": (float(r["lon_min"]), float(r["lat_min"]), float(r["lon_max"]), float(r["lat_max"])),
        }
        for _, r in cdf.iterrows()
    ]
    # 3. Wildfires-CEMS (246 AOIs)
    wdf = pd.read_csv(V2_ROOT / "results" / "v26_wildfires_cems" / "wildfires_cems_split_manifest.csv")
    wdf = wdf.dropna(subset=["lon_min", "lat_min", "lon_max", "lat_max"])
    aois = wdf.groupby(["orig_split", "emsr_id", "aoi_id"], as_index=False).agg(
        lon_min=("lon_min", "min"), lat_min=("lat_min", "min"),
        lon_max=("lon_max", "max"), lat_max=("lat_max", "max"),
    )
    out["Wildfires-CEMS"] = [
        {
            "dataset": "Wildfires-CEMS", "id": str(r["aoi_id"]), "split": str(r["orig_split"]),
            "year": None,
            "bbox": (float(r["lon_min"]), float(r["lat_min"]), float(r["lon_max"]), float(r["lat_max"])),
        }
        for _, r in aois.iterrows()
    ]
    # 4. FireSR (1,079 events)
    sdf = pd.read_csv(V2_ROOT / "results" / "v27_firesr" / "firesr_event_split_manifest.csv")
    out["FireSR"] = [
        {
            "dataset": "FireSR", "id": str(r["event_id"]), "split": str(r["proposed_split"]),
            "year": int(r["year"]),
            "bbox": (float(r["lon_min"]), float(r["lat_min"]), float(r["lon_max"]), float(r["lat_max"])),
        }
        for _, r in sdf.iterrows()
    ]
    return out


def write_matrices() -> None:
    cap_rows = [
        {
            "dataset": "FLOGA",
            "burned_area_detection": "Available and verified",
            "burn_severity_assessment": "Not available",
            "vegetation_recovery_monitoring": "Not available",
            "terrain_aware_analysis": "Available and verified",
            "watershed_aware_analysis": "Available and verified",
            "temporal_change_detection": "Available and verified",
            "notes": "46 events (34 train/10 val/2 locked test); S2 L2A 9-band pre+post @ 20m/60m; COPERNICUS GLO-30 + uint32 HYBAS L12; zero severity/recovery labels.",
        },
        {
            "dataset": "CaBuAr",
            "burned_area_detection": "Available and verified",
            "burn_severity_assessment": "Not available",
            "vegetation_recovery_monitoring": "Not available",
            "terrain_aware_analysis": "Available and verified",
            "watershed_aware_analysis": "Available and verified",
            "temporal_change_detection": "Partially available",
            "notes": "602 patches / 318 events (424 paired pre+post / 220 events; 178 post-only / 98 events); S2 L2A 9-band @ 20m; 600/602 DEM + int64 HYBAS L12; 2 unverified patches lack terrain.",
        },
        {
            "dataset": "Wildfires-CEMS",
            "burned_area_detection": "Available and verified",
            "burn_severity_assessment": "Available and verified",
            "vegetation_recovery_monitoring": "Not available",
            "terrain_aware_analysis": "Available and verified",
            "watershed_aware_analysis": "Available and verified",
            "temporal_change_detection": "Not available",
            "notes": "431 usable scenes / 171 EMSR events; POST-FIRE ONLY S2 L2A 9-band @ ~10m; direct Copernicus EMS GRA (0-4) damage grading on 312/433 scenes (99/99 test); NOT field CBI; 431/431 DEM + int64 HYBAS L12.",
        },
        {
            "dataset": "FireSR",
            "burned_area_detection": "Partially available",
            "burn_severity_assessment": "Not available",
            "vegetation_recovery_monitoring": "Not available",
            "terrain_aware_analysis": "Partially available",
            "watershed_aware_analysis": "Partially available",
            "temporal_change_detection": "Partially available",
            "notes": "1,079 Canadian NBAC events verified via masks+MODIS; full 73.417 GB archive NOT downloaded (100 GiB free disk); S2 has 3 bands (B12,B08,B04) only; 2/2 samples have DEM + int64 HYBAS L12; S2/pre unverified.",
        },
        {
            "dataset": "burn2scar",
            "burned_area_detection": "Available and verified",
            "burn_severity_assessment": "Not available",
            "vegetation_recovery_monitoring": "Not independently validated",
            "terrain_aware_analysis": "Not available",
            "watershed_aware_analysis": "Not available",
            "temporal_change_detection": "Not available",
            "notes": "597 patches / 300 fires (Phase 5B subset of 13,895); S2 L1C TOA 9-band @ 10m (upsampled 20/60m); post-fire ONLY with 2-pass (5-60d & 120-300d) EFFIS scar-age masks (age != severity, age != recovery GT!).",
        },
    ]
    pd.DataFrame(cap_rows).to_csv(OUT_DIR / "dataset_capability_matrix.csv", index=False)

    comp_rows = [
        {"dataset": "FLOGA", "model": "MTU-Net (floga 18-ch)", "status": "Directly compatible", "input_shape": "(B,18,H,W)", "target_heads": "1-ch burn", "exclusion_or_caveat": "Primary Track A dataset; scar-age strictly disabled."},
        {"dataset": "FLOGA", "model": "Siamese U-Net (9+9-ch)", "status": "Directly compatible", "input_shape": "pre/post (B,9,H,W)", "target_heads": "1-ch burn", "exclusion_or_caveat": "Primary Track A dataset; shared-weight Siamese encoder."},
        {"dataset": "FLOGA", "model": "WST-MTUNet (9+9+5+HYBAS)", "status": "Directly compatible", "input_shape": "pre/post+5 ter+int64 WS", "target_heads": "1-ch burn", "exclusion_or_caveat": "Primary Track A dataset; 46/46 aligned DEM+uint32 HYBAS L12."},
        {"dataset": "CaBuAr", "model": "MTU-Net (floga 18-ch)", "status": "Compatible after preprocessing", "input_shape": "(B,18,512,512)", "target_heads": "1-ch burn", "exclusion_or_caveat": "424 paired samples ONLY (178 post-only excluded); separate CaBuAr train-only norm stats."},
        {"dataset": "CaBuAr", "model": "Siamese U-Net (9+9-ch)", "status": "Compatible after preprocessing", "input_shape": "pre/post (B,9,512,512)", "target_heads": "1-ch burn", "exclusion_or_caveat": "424 paired samples ONLY (178 post-only excluded)."},
        {"dataset": "CaBuAr", "model": "WST-MTUNet (9+9+5+HYBAS)", "status": "Compatible after preprocessing", "input_shape": "pre/post+5 ter+int64 WS", "target_heads": "1-ch burn", "exclusion_or_caveat": "422 paired+terrain samples (2 unverified coastal patches excluded); lossless int64 HYBAS_ID."},
        {"dataset": "Wildfires-CEMS", "model": "MTU-Net (burn2scar 9-ch, burn-only)", "status": "Compatible after preprocessing", "input_shape": "(B,9,H,W)", "target_heads": "1-ch DEL burn", "exclusion_or_caveat": "Track B post-only ONLY; float32 unit reflectance (scale=1.0); 431 usable scenes (2 del_nonbinary excl.). GRA needs new 5-class head."},
        {"dataset": "Wildfires-CEMS", "model": "MTU-Net (floga 18-ch)", "status": "Not compatible", "input_shape": "(B,18,H,W)", "target_heads": "1-ch burn", "exclusion_or_caveat": "No pre-fire imagery exists; adapter raises ValueError."},
        {"dataset": "Wildfires-CEMS", "model": "Siamese U-Net (9+9-ch)", "status": "Not compatible", "input_shape": "pre/post (B,9,H,W)", "target_heads": "1-ch burn", "exclusion_or_caveat": "No pre-fire imagery exists; adapter raises ValueError."},
        {"dataset": "Wildfires-CEMS", "model": "WST-MTUNet (9+9+5+HYBAS)", "status": "Not compatible", "input_shape": "pre/post+5 ter+int64 WS", "target_heads": "1-ch burn", "exclusion_or_caveat": "No pre-fire imagery exists (terrain IS ready for future post-only terrain model)."},
        {"dataset": "FireSR", "model": "MTU-Net (18-ch or 9-ch)", "status": "Not compatible", "input_shape": "3-ch (B12,B08,B04)", "target_heads": "1-ch NBAC burn", "exclusion_or_caveat": "Missing 7/9 canonical bands (incl. B8A, B11); full 73.4 GB archive not downloaded; Track C requires new 3-ch model."},
        {"dataset": "FireSR", "model": "Siamese U-Net (9+9-ch)", "status": "Not compatible", "input_shape": "3-ch per branch", "target_heads": "1-ch NBAC burn", "exclusion_or_caveat": "Missing 7/9 canonical bands; S2/pre not downloaded."},
        {"dataset": "FireSR", "model": "WST-MTUNet (9+9+5+HYBAS)", "status": "Not compatible", "input_shape": "3-ch+5 ter+int64 WS", "target_heads": "1-ch NBAC burn", "exclusion_or_caveat": "Missing 7/9 canonical bands; terrain alignment verified on 2/2 samples."},
        {"dataset": "burn2scar", "model": "MTU-Net (burn2scar 9-ch)", "status": "Directly compatible", "input_shape": "(B,9,256,256)", "target_heads": "1-ch burn + 4-ch scar-age", "exclusion_or_caveat": "Separate Track B/post-only L1C TOA track; scar-age != burn severity; NOT L2A BOA."},
        {"dataset": "burn2scar", "model": "Siamese U-Net (9+9-ch)", "status": "Not compatible", "input_shape": "pre/post (B,9,H,W)", "target_heads": "1-ch burn", "exclusion_or_caveat": "Two passes are BOTH post-fire (5-60d & 120-300d), NOT pre+post!"},
        {"dataset": "burn2scar", "model": "WST-MTUNet (9+9+5+HYBAS)", "status": "Not compatible", "input_shape": "pre/post+5 ter+int64 WS", "target_heads": "1-ch burn", "exclusion_or_caveat": "No pre-fire imagery AND no DEM/HydroBASINS terrain layers prepared."},
    ]
    pd.DataFrame(comp_rows).to_csv(OUT_DIR / "model_dataset_compatibility_matrix.csv", index=False)


def main() -> None:
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    b2s_list, b2s_audit = load_burn2scar_events()
    datasets = load_other_datasets()
    datasets["burn2scar"] = b2s_list

    names = ["FLOGA", "CaBuAr", "Wildfires-CEMS", "FireSR", "burn2scar"]
    pair_summary = {}
    detail_rows = []
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            na, nb = names[i], names[j]
            la, lb = datasets[na], datasets[nb]
            cnt = 0
            max_iou = 0.0
            test_hits = 0
            for ra in la:
                a = ra["bbox"]
                for rb in lb:
                    b = rb["bbox"]
                    if a[2] <= b[0] or b[2] <= a[0] or a[3] <= b[1] or b[3] <= a[1]:
                        continue
                    iou = _iou(a, b)
                    if iou > 0.0:
                        cnt += 1
                        max_iou = max(max_iou, iou)
                        is_test = (ra["split"] == "test") or (rb["split"] == "test")
                        if is_test:
                            test_hits += 1
                        detail_rows.append({
                            "dataset_a": na, "id_a": ra["id"], "split_a": ra["split"],
                            "dataset_b": nb, "id_b": rb["id"], "split_b": rb["split"],
                            "bbox_iou": round(iou, 6),
                            "touches_any_test_split": is_test,
                        })
            pair_summary[f"{na} <-> {nb}"] = {
                "overlap_pairs": cnt,
                "max_bbox_iou": round(max_iou, 6),
                "touches_any_test_split": test_hits,
            }

    pd.DataFrame(detail_rows).to_csv(OUT_DIR / "pairwise_overlap_detail.csv", index=False)
    (OUT_DIR / "pairwise_overlap_summary.json").write_text(json.dumps(pair_summary, indent=2))
    (OUT_DIR / "burn2scar_internal_audit.json").write_text(json.dumps(b2s_audit, indent=2))
    write_matrices()

    print("=== burn2scar internal ===")
    print(json.dumps(b2s_audit, indent=2))
    print("\n=== 5x5 Cross-Dataset Overlap Summary ===")
    print(json.dumps(pair_summary, indent=2))
    print(f"Elapsed: {time.time() - t0:.2f}s")


if __name__ == "__main__":
    main()
