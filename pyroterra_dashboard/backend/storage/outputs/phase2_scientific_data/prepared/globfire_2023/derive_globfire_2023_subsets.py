#!/usr/bin/env python3
"""
Derive read-only Similipal subsets from GWIS GlobFire 2023 (.gpkg.gz):
  1. globfire_2023_similipal_tile_22_events.geojson (unclipped, full tile bbox)
  2. globfire_2023_similipal_core_3_events.geojson  (clipped to exact EPSG:32645 core raster extent)

Strictly read-only with respect to:
  - /Users/pragya/Downloads/Papers major/GlobFire_2023/globfire_2023.gpkg.gz
  - Existing GlobFire 2021 files
  - Original 22 Similipal workflow artifacts
"""

from __future__ import annotations

import csv
import gzip
import hashlib
import json
import shutil
import sqlite3
from pathlib import Path
from typing import Any

import numpy as np
import rasterio
import shapely
from pyproj import Geod, Transformer
from shapely import is_empty, is_valid, wkb
from shapely.geometry import MultiPolygon, Polygon, box, mapping, shape
from shapely.ops import unary_union
from shapely.validation import explain_validity

# Paths
PROJECT_ROOT = Path("/Users/pragya/Downloads/Papers major/wildfire_project")
SOURCE_GZ = Path("/Users/pragya/Downloads/Papers major/GlobFire_2023/globfire_2023.gpkg.gz")
SCRATCH_GPKG = Path(
    "/Users/pragya/.gemini/antigravity/brain/72d5f0f5-318f-4151-996a-ab989d7cbb54/scratch/globfire_2023_derive_ro.gpkg"
)
OUT_DIR = (
    PROJECT_ROOT
    / "pyroterra_dashboard/backend/storage/outputs/phase2_scientific_data/prepared/globfire_2023"
)
TILE_OUT = OUT_DIR / "globfire_2023_similipal_tile_22_events.geojson"
CORE_OUT = OUT_DIR / "globfire_2023_similipal_core_3_events.geojson"
QA_JSON_OUT = OUT_DIR / "globfire_2023_subset_derivation_qa.json"
INVENTORY_CSV = (
    PROJECT_ROOT
    / "pyroterra_dashboard/backend/storage/outputs/phase2_scientific_data/prepared/phase2_prepared_data_inventory.csv"
)
CORE_REF_RASTER = (
    PROJECT_ROOT
    / "pyroterra_dashboard/backend/storage/outputs/phase2_scientific_data/prepared/terrain_watershed/terrain_5band_core_20m.tif"
)
GF2021_GEOJSON = (
    PROJECT_ROOT / "datasets/similipal_gee/similipal_2021/reference/globfire_2021_valid.geojson"
)
ORIG_HASHES_JSON = (
    PROJECT_ROOT
    / "pyroterra_dashboard/backend/storage/outputs/similipal_phase1_stabilisation/original_artifact_hashes.json"
)

# Expected pre-verified hashes
EXPECTED_GZ_SHA256 = "1bee76870ac449d783a174edcd2a2da499679dded67e110a59649524ca81ed8b"
EXPECTED_GPKG_SHA256 = "46f7eff76fdd01c50e7688c9f32c2e16162fdb682294ef416605d9d9c325be8d"
EXPECTED_GF2021_SHA256 = "7e04c5c639627e446b9c6a5457af94386536b66d324ffff88bf46100cdfd5ba3"

# Study-area bboxes (EPSG:4326)
TILE_BBOX_4326 = (85.93244, 21.44255, 86.76355, 22.25887)
CORE_BBOX_4326_APPROX = (86.19832, 21.71883, 86.52100, 22.02128)

TO_UTM = Transformer.from_crs("EPSG:4326", "EPSG:32645", always_xy=True)
TO_LL = Transformer.from_crs("EPSG:32645", "EPSG:4326", always_xy=True)
GEOD = Geod(ellps="WGS84")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def parse_gpkg_geom(blob: bytes):
    assert blob[:2] == b"GP", f"Invalid GPKG geometry magic: {blob[:2]!r}"
    flags = blob[3]
    env_code = (flags >> 1) & 0x07
    env_len = {0: 0, 1: 32, 2: 48, 3: 48, 4: 64}[env_code]
    return wkb.loads(blob[8 + env_len :])


def to_utm45n(geom):
    def _tr(coords):
        xs, ys = TO_UTM.transform(coords[:, 0], coords[:, 1])
        return np.column_stack([xs, ys])

    return shapely.transform(geom, _tr)


def to_wgs84(geom):
    def _tr(coords):
        xs, ys = TO_LL.transform(coords[:, 0], coords[:, 1])
        return np.column_stack([xs, ys])

    return shapely.transform(geom, _tr)


def area_utm_ha(geom_4326) -> float:
    return float(to_utm45n(geom_4326).area / 10000.0)


def area_geod_ha(geom_4326) -> float:
    a, _ = GEOD.geometry_area_perimeter(geom_4326)
    return float(abs(a) / 10000.0)


def as_multipolygon(geom):
    if geom is None or is_empty(geom):
        raise ValueError("Cannot convert empty/None geometry to MultiPolygon")
    if isinstance(geom, MultiPolygon):
        return geom
    if isinstance(geom, Polygon):
        return MultiPolygon([geom])
    if hasattr(geom, "geoms"):
        polys = [g for g in geom.geoms if isinstance(g, (Polygon, MultiPolygon)) and not is_empty(g)]
        flat = []
        for g in polys:
            if isinstance(g, Polygon):
                flat.append(g)
            else:
                flat.extend(list(g.geoms))
        if not flat:
            raise ValueError(f"No polygonal parts in geometry type {geom.geom_type}")
        return MultiPolygon(flat)
    raise ValueError(f"Unsupported geometry type: {geom.geom_type}")


def round_coords(obj: Any, ndigits: int = 7) -> Any:
    if isinstance(obj, float):
        return round(obj, ndigits)
    if isinstance(obj, (list, tuple)):
        return [round_coords(x, ndigits) for x in obj]
    if isinstance(obj, dict):
        return {k: round_coords(v, ndigits) for k, v in obj.items()}
    return obj


def densify_segment_utm_to_wgs84(geom_utm, step_m: float = 100.0):
    """Preserve exact UTM raster-edge clip shape when transformed to EPSG:4326."""
    return to_wgs84(shapely.segmentize(geom_utm, max_segment_length=step_m))


def verify_original_workflow_hashes() -> dict[str, Any]:
    data = json.loads(ORIG_HASHES_JSON.read_text())
    checked = 0
    mismatches = []
    for wf_id, artifacts in data.items():
        if not isinstance(artifacts, dict):
            continue
        for key, info in artifacts.items():
            p = Path(info["path"])
            exp_hash = info["sha256"]
            if not p.exists():
                mismatches.append({"workflow": wf_id, "key": key, "path": str(p), "error": "MISSING"})
                continue
            actual = sha256_file(p)
            checked += 1
            if actual != exp_hash:
                mismatches.append(
                    {"workflow": wf_id, "key": key, "path": str(p), "expected": exp_hash, "actual": actual}
                )
    return {
        "checked": checked,
        "mismatches": mismatches,
        "status": "PASS" if not mismatches and checked == 22 else "FAIL",
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    SCRATCH_GPKG.parent.mkdir(parents=True, exist_ok=True)

    # 1. Verify source archive hash & GlobFire 2021 hash before doing anything
    src_gz_sha_before = sha256_file(SOURCE_GZ)
    assert src_gz_sha_before == EXPECTED_GZ_SHA256, f"Source .gpkg.gz SHA mismatch: {src_gz_sha_before}"
    gf21_sha_before = sha256_file(GF2021_GEOJSON)
    assert gf21_sha_before == EXPECTED_GF2021_SHA256, f"GlobFire 2021 SHA mismatch: {gf21_sha_before}"

    # 2. Read exact Similipal core raster extent directly from verified GeoTIFF
    with rasterio.open(CORE_REF_RASTER) as src:
        assert str(src.crs) == "EPSG:32645", f"Unexpected CRS: {src.crs}"
        core_bounds_utm = (
            float(src.bounds.left),
            float(src.bounds.bottom),
            float(src.bounds.right),
            float(src.bounds.top),
        )
        core_transform = list(src.transform)[:6]
        core_shape = (int(src.width), int(src.height))
    core_rect_utm = box(*core_bounds_utm)
    tile_box_4326 = box(*TILE_BBOX_4326)

    # 3. Decompress read-only copy to scratch
    with gzip.open(SOURCE_GZ, "rb") as fin, SCRATCH_GPKG.open("wb") as fout:
        shutil.copyfileobj(fin, fout, length=4 * 1024 * 1024)
    gpkg_sha = sha256_file(SCRATCH_GPKG)
    assert gpkg_sha == EXPECTED_GPKG_SHA256, f"Decompressed .gpkg SHA mismatch: {gpkg_sha}"

    try:
        con = sqlite3.connect(f"file:{SCRATCH_GPKG}?mode=ro", uri=True)
        con.row_factory = sqlite3.Row
        cur = con.cursor()
        xmin, ymin, xmax, ymax = TILE_BBOX_4326
        rows = cur.execute(
            """
            SELECT b.fid, b.id, b.initialdate, b.finaldate, b.area_ha, b.geom
            FROM ba b JOIN rtree_ba_geom r ON b.fid = r.id
            WHERE r.maxx >= ? AND r.minx <= ? AND r.maxy >= ? AND r.miny <= ?
            ORDER BY b.initialdate, b.id
            """,
            (xmin, xmax, ymin, ymax),
        ).fetchall()

        tile_features = []
        core_features = []
        for r in rows:
            geom_4326 = as_multipolygon(parse_gpkg_geom(r["geom"]))
            assert is_valid(geom_4326), f"Invalid source geom for id={r['id']}: {explain_validity(geom_4326)}"
            if not geom_4326.intersects(tile_box_4326):
                continue

            geom_utm = to_utm45n(geom_4326)
            orig_utm_ha = float(geom_utm.area / 10000.0)
            orig_geod_ha = area_geod_ha(geom_4326)
            within_tile = bool(geom_4326.within(tile_box_4326))
            intersects_core = bool(geom_utm.intersects(core_rect_utm))
            within_core = bool(geom_utm.within(core_rect_utm))

            # Tile bbox overlap area (informational; geometry itself is NOT clipped in tile file)
            tile_overlap_ha = float(to_utm45n(geom_4326.intersection(tile_box_4326)).area / 10000.0)
            core_overlap_ha = float(geom_utm.intersection(core_rect_utm).area / 10000.0) if intersects_core else 0.0

            idate = str(r["initialdate"])
            fdate = str(r["finaldate"])
            idate_short = idate[:10]
            fdate_short = fdate[:10]

            tile_props = {
                "id": int(r["id"]),
                "initialdate": idate,
                "finaldate": fdate,
                "area_ha": int(r["area_ha"]),
                "original_area_ha_attr": int(r["area_ha"]),
                "original_area_ha_utm45n": round(orig_utm_ha, 4),
                "original_area_ha_geod": round(orig_geod_ha, 4),
                "clipped_area_ha_utm45n": None,
                "clipped_area_ha_geod": None,
                "tile_bbox_overlap_area_ha_utm45n": round(tile_overlap_ha, 4),
                "core_raster_overlap_area_ha_utm45n": round(core_overlap_ha, 4),
                "is_clipped": False,
                "clip_extent_name": "none_unclipped_full_event",
                "within_tile_bbox": within_tile,
                "intersects_core_raster": intersects_core,
                "within_core_raster": within_core,
                "source_dataset": "GWIS GlobFire 2023",
                "source_layer": "ba",
                "source_crs": "EPSG:4326",
                "reference_role": "event_level_contextual_reference_not_20m_ground_truth",
            }
            tile_features.append(
                {
                    "type": "Feature",
                    "properties": tile_props,
                    "geometry": mapping(geom_4326),
                }
            )

            if intersects_core:
                clipped_utm = geom_utm.intersection(core_rect_utm)
                is_clipped = not within_core
                if is_clipped:
                    # Preserve straight UTM raster edge accurately during reprojection to EPSG:4326
                    clipped_4326 = as_multipolygon(densify_segment_utm_to_wgs84(clipped_utm, step_m=50.0))
                else:
                    clipped_4326 = geom_4326
                assert is_valid(clipped_4326), (
                    f"Invalid clipped geom for id={r['id']}: {explain_validity(clipped_4326)}"
                )
                clipped_utm_ha = float(clipped_utm.area / 10000.0)
                clipped_roundtrip_utm_ha = area_utm_ha(clipped_4326)
                clipped_geod_ha = area_geod_ha(clipped_4326)
                retained_pct = (clipped_utm_ha / orig_utm_ha * 100.0) if orig_utm_ha > 0 else 0.0

                core_props = {
                    "id": int(r["id"]),
                    "initialdate": idate,
                    "finaldate": fdate,
                    "area_ha": int(r["area_ha"]),
                    "original_area_ha_attr": int(r["area_ha"]),
                    "original_area_ha_utm45n": round(orig_utm_ha, 4),
                    "original_area_ha_geod": round(orig_geod_ha, 4),
                    "clipped_area_ha_utm45n": round(clipped_roundtrip_utm_ha, 4),
                    "clipped_area_ha_utm45n_direct": round(clipped_utm_ha, 4),
                    "clipped_area_ha_geod": round(clipped_geod_ha, 4),
                    "clipped_retained_pct": round(retained_pct, 2),
                    "is_clipped": is_clipped,
                    "clip_extent_name": "similipal_core_raster_epsg32645_1660x1667_20m",
                    "clip_bounds_epsg32645": list(core_bounds_utm),
                    "within_core_raster_original": within_core,
                    "initialdate_iso": idate_short,
                    "finaldate_iso": fdate_short,
                    "source_dataset": "GWIS GlobFire 2023",
                    "source_layer": "ba",
                    "source_crs": "EPSG:4326",
                    "reference_role": "event_level_contextual_reference_not_20m_ground_truth",
                }
                core_features.append(
                    {
                        "type": "Feature",
                        "properties": core_props,
                        "geometry": mapping(clipped_4326),
                    }
                )

        con.close()
    finally:
        if SCRATCH_GPKG.exists():
            SCRATCH_GPKG.unlink()

    assert len(tile_features) == 22, f"Expected 22 tile events, got {len(tile_features)}"
    assert len(core_features) == 3, f"Expected 3 core events, got {len(core_features)}"

    tile_fc = {
        "type": "FeatureCollection",
        "name": "globfire_2023_similipal_tile_22_events",
        "crs": {"type": "name", "properties": {"name": "urn:ogc:def:crs:EPSG::4326"}},
        "metadata": {
            "source_archive": str(SOURCE_GZ),
            "source_archive_sha256": src_gz_sha_before,
            "source_uncompressed_gpkg_sha256": gpkg_sha,
            "source_layer": "ba",
            "query_bbox_epsg4326": list(TILE_BBOX_4326),
            "geometry_clipped": False,
            "feature_count": len(tile_features),
            "reference_role": "event_level_contextual_reference_not_20m_ground_truth",
            "scientific_note": "MODIS MCD64A1 (~463 m) derived event perimeters; do not use as 20 m pixel-level ground truth.",
        },
        "features": tile_features,
    }
    core_fc = {
        "type": "FeatureCollection",
        "name": "globfire_2023_similipal_core_3_events",
        "crs": {"type": "name", "properties": {"name": "urn:ogc:def:crs:EPSG::4326"}},
        "metadata": {
            "source_archive": str(SOURCE_GZ),
            "source_archive_sha256": src_gz_sha_before,
            "source_uncompressed_gpkg_sha256": gpkg_sha,
            "source_layer": "ba",
            "clip_reference_raster": str(CORE_REF_RASTER.relative_to(PROJECT_ROOT)),
            "clip_extent_crs": "EPSG:32645",
            "clip_extent_bounds_epsg32645": list(core_bounds_utm),
            "clip_extent_transform": core_transform,
            "clip_extent_shape_wh": list(core_shape),
            "geometry_clipped": True,
            "clip_method": "Clipped in EPSG:32645 to exact core raster bounds, segmentized at 50 m along clip edges, reprojected to EPSG:4326.",
            "feature_count": len(core_features),
            "reference_role": "event_level_contextual_reference_not_20m_ground_truth",
            "scientific_note": "MODIS MCD64A1 (~463 m) derived event perimeters; do not use as 20 m pixel-level ground truth.",
        },
        "features": core_features,
    }

    TILE_OUT.write_text(json.dumps(tile_fc, indent=2) + "\n", encoding="utf-8")
    CORE_OUT.write_text(json.dumps(core_fc, indent=2) + "\n", encoding="utf-8")

    # 4. Independent reload QA verification of both written GeoJSON files
    qa: dict[str, Any] = {
        "source_archive_path": str(SOURCE_GZ),
        "source_archive_sha256_before": src_gz_sha_before,
        "source_uncompressed_gpkg_sha256": gpkg_sha,
        "core_reference_raster_bounds_epsg32645": list(core_bounds_utm),
        "core_reference_raster_transform": core_transform,
        "core_reference_raster_shape_wh": list(core_shape),
    }

    for label, path, expected_n in [("tile_22", TILE_OUT, 22), ("core_3", CORE_OUT, 3)]:
        loaded = json.loads(path.read_text(encoding="utf-8"))
        feats = loaded["features"]
        geoms = [shape(f["geometry"]) for f in feats]
        ids = [f["properties"]["id"] for f in feats]
        idates = sorted(f["properties"]["initialdate"][:10] for f in feats)
        fdates = sorted(f["properties"]["finaldate"][:10] for f in feats)
        valid_flags = [bool(is_valid(g)) for g in geoms]
        empty_flags = [bool(is_empty(g)) for g in geoms]
        gtypes = sorted(set(g.geom_type for g in geoms))
        sum_orig_attr = sum(f["properties"]["original_area_ha_attr"] for f in feats)
        sum_orig_utm = sum(f["properties"]["original_area_ha_utm45n"] for f in feats)
        sum_orig_geod = sum(f["properties"]["original_area_ha_geod"] for f in feats)
        sum_reloaded_utm = sum(area_utm_ha(g) for g in geoms)
        sum_reloaded_geod = sum(area_geod_ha(g) for g in geoms)
        union_utm = to_utm45n(unary_union(geoms)).area / 10000.0
        u_bounds = [round(x, 6) for x in unary_union(geoms).bounds]
        entry: dict[str, Any] = {
            "path": str(path),
            "size_bytes": path.stat().st_size,
            "sha256": sha256_file(path),
            "crs": loaded["crs"]["properties"]["name"],
            "feature_count": len(feats),
            "expected_count": expected_n,
            "count_ok": len(feats) == expected_n,
            "unique_ids": len(set(ids)),
            "geometry_types": gtypes,
            "all_valid": all(valid_flags),
            "any_empty": any(empty_flags),
            "initialdate_range": [idates[0], idates[-1]],
            "finaldate_range": [fdates[0], fdates[-1]],
            "bounds_epsg4326": u_bounds,
            "sum_original_area_ha_attr": sum_orig_attr,
            "sum_original_area_ha_utm45n": round(sum_orig_utm, 4),
            "sum_original_area_ha_geod": round(sum_orig_geod, 4),
            "sum_reloaded_geom_area_ha_utm45n": round(sum_reloaded_utm, 4),
            "sum_reloaded_geom_area_ha_geod": round(sum_reloaded_geod, 4),
            "dissolved_union_area_ha_utm45n": round(float(union_utm), 4),
            "inter_polygon_overlap_ha_utm45n": round(float(sum_reloaded_utm - union_utm), 6),
        }
        if label == "core_3":
            max_overshoot_m = 0.0
            for g in geoms:
                gu = to_utm45n(g)
                bx0, by0, bx1, by1 = gu.bounds
                ov = max(
                    0.0,
                    core_bounds_utm[0] - bx0,
                    core_bounds_utm[1] - by0,
                    bx1 - core_bounds_utm[2],
                    by1 - core_bounds_utm[3],
                )
                max_overshoot_m = max(max_overshoot_m, ov)
            sum_direct_clipped = sum(f["properties"]["clipped_area_ha_utm45n_direct"] for f in feats)
            entry["sum_clipped_area_ha_utm45n_direct"] = round(sum_direct_clipped, 4)
            entry["max_roundtrip_area_diff_ha"] = round(
                max(
                    abs(f["properties"]["clipped_area_ha_utm45n"] - f["properties"]["clipped_area_ha_utm45n_direct"])
                    for f in feats
                ),
                6,
            )
            entry["max_core_bounds_overshoot_m"] = round(max_overshoot_m, 6)
            entry["core_event_details"] = [
                {
                    "id": f["properties"]["id"],
                    "initialdate": f["properties"]["initialdate_iso"],
                    "finaldate": f["properties"]["finaldate_iso"],
                    "area_ha_attr": f["properties"]["area_ha"],
                    "original_area_ha_utm45n": f["properties"]["original_area_ha_utm45n"],
                    "clipped_area_ha_utm45n": f["properties"]["clipped_area_ha_utm45n"],
                    "clipped_area_ha_geod": f["properties"]["clipped_area_ha_geod"],
                    "clipped_retained_pct": f["properties"]["clipped_retained_pct"],
                    "is_clipped": f["properties"]["is_clipped"],
                }
                for f in feats
            ]
        assert entry["all_valid"], f"Reloaded geometries invalid in {label}!"
        assert not entry["any_empty"], f"Reloaded geometries empty in {label}!"
        qa[label] = entry

    # 5. Re-verify source .gpkg.gz, GlobFire 2021, and original 22 workflow artifacts
    src_gz_sha_after = sha256_file(SOURCE_GZ)
    gf21_sha_after = sha256_file(GF2021_GEOJSON)
    wf_check = verify_original_workflow_hashes()

    qa["source_archive_sha256_after"] = src_gz_sha_after
    qa["source_archive_unchanged"] = src_gz_sha_before == src_gz_sha_after
    qa["globfire_2021_sha256_before"] = gf21_sha_before
    qa["globfire_2021_sha256_after"] = gf21_sha_after
    qa["globfire_2021_unchanged"] = gf21_sha_before == gf21_sha_after
    qa["original_22_workflow_hashes"] = wf_check

    assert qa["source_archive_unchanged"], "Source archive hash changed!"
    assert qa["globfire_2021_unchanged"], "GlobFire 2021 hash changed!"
    assert wf_check["status"] == "PASS", f"Workflow hash check failed: {wf_check}"

    QA_JSON_OUT.write_text(json.dumps(qa, indent=2) + "\n", encoding="utf-8")

    # 6. Non-destructively update phase2_prepared_data_inventory.csv
    # Preserve the original 51 non-globfire_2023 rows verbatim; refresh/append globfire_2023 rows.
    with INVENTORY_CSV.open("r", encoding="utf-8", newline="") as f:
        all_rows = list(csv.DictReader(f))
        fieldnames = list(all_rows[0].keys())
    base_rows = [r for r in all_rows if r.get("category") != "globfire_2023"]
    assert len(base_rows) == 51, f"Expected 51 pre-existing rows, found {len(base_rows)}"

    new_files = [
        (TILE_OUT, "globfire_2023", "geojson", "PREPARED_VERIFIED_CONTEXTUAL_REF"),
        (CORE_OUT, "globfire_2023", "geojson", "PREPARED_VERIFIED_CONTEXTUAL_REF"),
        (Path(__file__), "globfire_2023", "py", "VERIFIED_SCRIPT"),
        (QA_JSON_OUT, "globfire_2023", "json", "PREPARED_VERIFIED"),
        (OUT_DIR / "globfire_2023_availability_audit.md", "globfire_2023", "md", "PREPARED_VERIFIED"),
        (OUT_DIR / "globfire_2023_tile_matches.json", "globfire_2023", "json", "PREPARED_VERIFIED"),
    ]
    gf_rows = []
    for fpath, cat, fmt, status in new_files:
        if not fpath.exists():
            continue
        rel = str(fpath.relative_to(PROJECT_ROOT))
        gf_rows.append(
            {
                "filename": fpath.name,
                "relative_path": rel,
                "category": cat,
                "format": fmt,
                "size_mb": round(fpath.stat().st_size / (1024 * 1024), 4),
                "status": status,
                "sha256": sha256_file(fpath),
            }
        )

    lines = [",".join(fieldnames) + "\r\n"]
    for row in base_rows + gf_rows:
        lines.append(",".join(str(row[c]) for c in fieldnames) + "\r\n")
    INVENTORY_CSV.write_bytes("".join(lines).encode("utf-8"))

    # Confirm all original 51 rows intact
    with INVENTORY_CSV.open("r", encoding="utf-8", newline="") as f:
        after_rows = list(csv.DictReader(f))
    assert after_rows[: len(base_rows)] == base_rows, "Existing inventory rows changed!"

    print(f"DONE. tile_22={TILE_OUT.name}, core_3={CORE_OUT.name}")
    print(f"Inventory rows: {len(base_rows)} -> {len(after_rows)} (+{len(after_rows) - len(base_rows)})")
    print(json.dumps(qa, indent=2))


if __name__ == "__main__":
    main()
