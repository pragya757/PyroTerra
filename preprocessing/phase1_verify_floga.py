"""Task 4 data quality verifier for all locally downloaded FLOGA events.

Checks:
- Original untouched event: datasets/floga/sample_2021_881961_635
- Phase 1 sen2_20_mod_500 events: datasets/floga/sen2_20_mod_500/event_*
- Phase 1 sen2_60_mod_500 events: datasets/floga/sen2_60_mod_500/event_*
"""

from pathlib import Path
import json
import math
import numpy as np
import rasterio

PROJ = Path("/Users/pragya/Downloads/Papers major/wildfire_project")
FDIR = PROJ / "datasets" / "floga"
OUT_JSON = PROJ / "results" / "floga_phase1_quality.json"


def find_role(ev_dir: Path, suffix: str):
    hits = sorted(ev_dir.glob(f"*{suffix}"))
    return hits[0] if hits else None


def verify_event(ev_dir: Path, collection: str, event_id: str, sen_tag: str):
    required = {
        "s2_before": f"SEN2_2a_{sen_tag}_before.tiff",
        "s2_after": f"SEN2_2a_{sen_tag}_after.tiff",
        "s2_label": f"SEN2_2a_{sen_tag}_label.tiff",
        "mod_before": "MODIS_500_before.tiff",
        "mod_after": "MODIS_500_after.tiff",
        "mod_label": "MODIS_500_label.tiff",
        "cloud_before": f"SEN2_2a_cloud_mask_{sen_tag}_before.tiff",
        "cloud_after": f"SEN2_2a_cloud_mask_{sen_tag}_after.tiff",
        "sea_before": f"SEN2_2a_{sen_tag}_sea_mask_before.tiff",
        "sea_after": f"SEN2_2a_{sen_tag}_sea_mask_after.tiff",
        "clc": f"SEN2_2a_{sen_tag}_clc_mask.tiff",
    }
    paths = {k: find_role(ev_dir, v) for k, v in required.items()}
    missing = [k for k, p in paths.items() if p is None or not p.exists()]
    corrupted = []
    rec = {
        "event_id": event_id,
        "collection": collection,
        "dir": str(ev_dir),
        "files_present": len(required) - len(missing),
        "missing_roles": missing,
        "corrupted_roles": corrupted,
    }
    if missing:
        return rec

    try:
        with rasterio.open(paths["s2_before"]) as s2b, \
             rasterio.open(paths["s2_after"]) as s2a, \
             rasterio.open(paths["s2_label"]) as s2l, \
             rasterio.open(paths["mod_before"]) as mb, \
             rasterio.open(paths["mod_after"]) as ma, \
             rasterio.open(paths["mod_label"]) as ml, \
             rasterio.open(paths["cloud_before"]) as cb, \
             rasterio.open(paths["cloud_after"]) as ca, \
             rasterio.open(paths["sea_after"]) as sa, \
             rasterio.open(paths["clc"]) as clc:

            # Basic metadata
            H, W = s2l.height, s2l.width
            shapes_ok = all(ds.height == H and ds.width == W for ds in (s2b, s2a, s2l, mb, ma, ml, cb, ca, sa, clc))
            crs_ok = len({str(ds.crs) for ds in (s2b, s2a, s2l, mb, ma, ml, cb, ca, sa, clc)}) == 1

            s2_lbl = s2l.read(1)
            mod_lbl = ml.read(1)
            sea = sa.read(1)
            cld_b = cb.read(1)
            cld_a = ca.read(1)

            # Sample nodata / pixel validity without reading all 20m bands into huge arrays unnecessarily
            s2_nodata_px = int((cld_a == 0).sum())  # SCL==0 corresponds to no-data fill
            s2_cloud_px_after = int(np.isin(cld_a, [3, 8, 9, 10]).sum())
            s2_cloud_px_before = int(np.isin(cld_b, [3, 8, 9, 10]).sum())
            s2_land_px = int((sea == 0).sum())
            # Also verify S2 & MODIS images actually decode cleanly (read 1st band + check finiteness)
            s2b_b1 = s2b.read(1); s2a_b1 = s2a.read(1)
            mb_b1 = mb.read(1); ma_b1 = ma.read(1)
            s2b_all_zero_b1 = int((s2b_b1 == 0).sum())
            s2a_all_zero_b1 = int((s2a_b1 == 0).sum())
            # Read band 7 of MODIS before just to count partial nodata
            mb_b7_nd = int((mb.read(7) == -28672).sum())

            # Patch stats (non-overlapping 256x256 floor)
            ps = 256
            ny, nx = H // ps, W // ps
            s2_p_burn = s2_p_other2 = s2_p_unburn = s2_p_land = 0
            mod_p_burn = mod_p_other2 = mod_p_unburn = 0
            for iy in range(ny):
                for ix in range(nx):
                    y0, y1 = iy * ps, (iy + 1) * ps
                    x0, x1 = ix * ps, (ix + 1) * ps
                    sl = s2_lbl[y0:y1, x0:x1]
                    ml_p = mod_lbl[y0:y1, x0:x1]
                    sp = sea[y0:y1, x0:x1]
                    if np.any(sp == 0):
                        s2_p_land += 1
                    if np.any(sl == 1):
                        s2_p_burn += 1
                    elif np.any(sl == 2):
                        s2_p_other2 += 1
                    else:
                        s2_p_unburn += 1
                    if np.any(ml_p == 1):
                        mod_p_burn += 1
                    elif np.any(ml_p == 2):
                        mod_p_other2 += 1
                    else:
                        mod_p_unburn += 1

            rec.update({
                "ok": bool(shapes_ok and crs_ok),
                "shapes_match": shapes_ok,
                "crs_match": crs_ok,
                "height": H,
                "width": W,
                "total_pixels": H * W,
                "crs": str(s2l.crs),
                "res_deg": [round(float(s2l.res[0]), 6), round(float(s2l.res[1]), 6)],
                "s2_bands": s2a.count,
                "s2_band_names": list(s2a.descriptions),
                "s2_dtype": s2a.dtypes[0],
                "s2_nodata": s2a.nodata,
                "mod_bands": ma.count,
                "mod_dtype": ma.dtypes[0],
                "mod_nodata": ma.nodata,
                "s2_label_0": int((s2_lbl == 0).sum()),
                "s2_label_1": int((s2_lbl == 1).sum()),
                "s2_label_2": int((s2_lbl == 2).sum()),
                "mod_label_0": int((mod_lbl == 0).sum()),
                "mod_label_1": int((mod_lbl == 1).sum()),
                "mod_label_2": int((mod_lbl == 2).sum()),
                "land_px": s2_land_px,
                "scl0_nodata_px_after": s2_nodata_px,
                "s2b_b1_zero_px": s2b_all_zero_b1,
                "s2a_b1_zero_px": s2a_all_zero_b1,
                "mod_before_b7_nodata_px": mb_b7_nd,
                "scl_cloud_shadow_px_before": s2_cloud_px_before,
                "scl_cloud_shadow_px_after": s2_cloud_px_after,
                "patches_256_floor_total": ny * nx,
                "patches_256_land": s2_p_land,
                "s2_patches_burn_1": s2_p_burn,
                "s2_patches_other2_only": s2_p_other2,
                "s2_patches_unburned_0_only": s2_p_unburn,
                "mod_patches_burn_1": mod_p_burn,
                "mod_patches_other2_only": mod_p_other2,
                "mod_patches_unburned_0_only": mod_p_unburn,
                "size_bytes": sum(p.stat().st_size for p in paths.values() if p is not None),
            })
    except Exception as exc:
        corrupted.append(repr(exc))
        rec["ok"] = False
    return rec


def main():
    events = []
    # Original untouched sample
    orig_dir = FDIR / "sample_2021_881961_635"
    if orig_dir.exists():
        events.append(verify_event(orig_dir, "sen2_60_mod_500_original", "2021/881961_635", "60"))
    # Phase 1 20m events
    for d in sorted((FDIR / "sen2_20_mod_500").glob("event_*")) if (FDIR / "sen2_20_mod_500").exists() else []:
        ev_id = d.name.replace("event_", "", 1).replace("_", "/", 1)
        events.append(verify_event(d, "sen2_20_mod_500", ev_id, "20"))
    # Phase 1 60m events
    for d in sorted((FDIR / "sen2_60_mod_500").glob("event_*")) if (FDIR / "sen2_60_mod_500").exists() else []:
        ev_id = d.name.replace("event_", "", 1).replace("_", "/", 1)
        events.append(verify_event(d, "sen2_60_mod_500", ev_id, "60"))

    summary = {
        "total_events": len(events),
        "events_ok": sum(1 for e in events if e.get("ok")),
        "events_failed_or_incomplete": [e["event_id"] for e in events if not e.get("ok")],
        "total_geotiffs": sum(e["files_present"] for e in events),
        "total_bytes": sum(e.get("size_bytes", 0) for e in events),
        "total_s2_label_0": sum(e.get("s2_label_0", 0) for e in events),
        "total_s2_label_1": sum(e.get("s2_label_1", 0) for e in events),
        "total_s2_label_2": sum(e.get("s2_label_2", 0) for e in events),
        "total_mod_label_0": sum(e.get("mod_label_0", 0) for e in events),
        "total_mod_label_1": sum(e.get("mod_label_1", 0) for e in events),
        "total_mod_label_2": sum(e.get("mod_label_2", 0) for e in events),
        "total_patches_256_floor": sum(e.get("patches_256_floor_total", 0) for e in events),
        "total_patches_256_land": sum(e.get("patches_256_land", 0) for e in events),
        "total_s2_patches_burn_1": sum(e.get("s2_patches_burn_1", 0) for e in events),
        "total_s2_patches_other2_only": sum(e.get("s2_patches_other2_only", 0) for e in events),
        "total_s2_patches_unburned_0_only": sum(e.get("s2_patches_unburned_0_only", 0) for e in events),
        "events": events,
    }
    OUT_JSON.write_text(json.dumps(summary, indent=2))
    print(f"Verified {summary['events_ok']}/{summary['total_events']} events | {summary['total_geotiffs']} GeoTIFFs | {summary['total_bytes']/1e9:.2f} GB")
    for e in events:
        if e.get("ok"):
            print(f"  {e['collection']:24s} | {e['event_id']:16s} | {e['height']}x{e['width']} | b={e['s2_bands']} | res={e['res_deg'][0]} | s2_1={e['s2_label_1']:5d} s2_2={e['s2_label_2']:6d} | patches={e['patches_256_floor_total']:3d} (burn={e['s2_patches_burn_1']:2d}, land={e['patches_256_land']:3d}) | cld_a={e['scl_cloud_shadow_px_after']}")
        else:
            print(f"  FAIL {e['event_id']}: missing={e['missing_roles']} corrupt={e['corrupted_roles']}")


if __name__ == "__main__":
    main()
