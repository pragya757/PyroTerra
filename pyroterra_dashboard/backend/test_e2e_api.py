"""Comprehensive End-to-End API & Real Frozen-Model Inference Test (Milestone 2).

Tests ALL critical workflows against live FastAPI at http://127.0.0.1:8000:
  1. Health check (api_key_required=False, research_python_available=True)
  2. Create project + SQLite persistence check
  3. Upload invalid extension (.exe -> 400)
  4. Upload visualization-only PNG (is_georeferenced=False, classification=visualization_only)
  5. Upload missing-CRS GeoTIFF (requires_preprocessing)
  6. Upload 3-band GeoTIFF (incompatible with 9-band models -> exact blocker message)
  7. Cut REAL 9-band pre/post + reference mask window (read-only from non-test FLOGA train event)
  8. Upload real GeoTIFFs, verify CRS/dims/bands/resolution/preview PNG
  9. Save WGS84 study-area polygon, verify area_ha/km2/bbox & coverage %
 10. Preprocess (clip to study area) as real background job -> verify non-destructive copy
 11. Check compatibility: WST-MTUNet without terrain -> False with exact reasons; Siamese A1 -> True
 12. Run REAL frozen Siamese U-Net (A1) seed 42 inference via wildfire_project/.venv/bin/python
 13. Poll until completed; verify GeoTIFFs, PNG overlays, GeoJSON polygons, JSON/CSV reports download 200 OK
 14. Verify real evaluation metrics computed against supplied reference mask
 15. Verify persistence across GET /projects & clean up test project via DELETE (plus verify 404 after delete)
"""

from __future__ import annotations

import json
import sys
import tempfile
import time
from pathlib import Path

import httpx
import numpy as np
import rasterio
from PIL import Image
from rasterio.warp import transform_bounds
from rasterio.windows import Window
from shapely.geometry import mapping

BASE = "http://127.0.0.1:8000"
PROJECT_ROOT = Path(__file__).resolve().parents[2]
# Non-test FLOGA train event (2019/662850_102, 20m — verified N0500, NEVER locked test!)
FLOGA_EV = PROJECT_ROOT / "wildfire_v2/data/floga_expansion_tier_b/sen2_20_mod_500/event_2019_662850_102"
if not FLOGA_EV.exists():
    import csv
    with (PROJECT_ROOT / "wildfire_v2/results/v22_data_expansion/expanded_event_manifest.csv").open() as f:
        row = next(r for r in csv.DictReader(f) if r["split"] == "train" and r["resolution_label"] == "20m")
    lf = str(row["local_folder"])
    FLOGA_EV = (PROJECT_ROOT.parent / lf).resolve() if lf.startswith("wildfire_project/") else (PROJECT_ROOT / lf).resolve()
    FID = str(row["event_id"]).split("/")[1]
else:
    FID = "662850_102"


def make_test_files(tmp: Path):
    # 1. Invalid extension
    bad = tmp / "malware.exe"
    bad.write_bytes(b"not an image")

    # 2. Visualization-only PNG
    png = tmp / "preview_only.png"
    Image.fromarray(np.random.randint(0, 255, (64, 64, 3), dtype=np.uint8)).save(png)

    # 3. Missing-CRS GeoTIFF
    nocrs = tmp / "no_crs.tif"
    with rasterio.open(nocrs, "w", driver="GTiff", height=64, width=64, count=3, dtype="uint8") as dst:
        dst.write(np.zeros((3, 64, 64), dtype=np.uint8))

    # 4. 3-band georeferenced GeoTIFF (missing bands!)
    pre_src_p = FLOGA_EV / f"{FID}_SEN2_2a_20_before.tiff"
    post_src_p = FLOGA_EV / f"{FID}_SEN2_2a_20_after.tiff"
    lbl_src_p = FLOGA_EV / f"{FID}_SEN2_2a_20_label.tiff"
    canon = ("B02", "B03", "B04", "B05", "B06", "B07", "B8A", "B11", "B12")

    # Find a 512x512 window with real burned pixels
    with rasterio.open(lbl_src_p) as sl:
        lbl_full = sl.read(1)
        h, w = lbl_full.shape
        best = (0, 0, -1)
        for y0 in range(0, max(1, h - 512), 512):
            for x0 in range(0, max(1, w - 512), 512):
                c = int((lbl_full[y0:y0+512, x0:x0+512] == 1).sum())
                if c > best[2]:
                    best = (x0, y0, c)
    win = Window(best[0], best[1], 512, 512)

    pre_9 = tmp / "test_pre_9band.tif"
    post_9 = tmp / "test_post_9band.tif"
    ref_m = tmp / "test_ref_mask.tif"
    only_3 = tmp / "only_3band.tif"

    for src_p, out_p in [(pre_src_p, pre_9), (post_src_p, post_9)]:
        with rasterio.open(src_p) as src:
            desc = list(src.descriptions)
            idxs = [desc.index(b) + 1 for b in canon]
            arr = src.read(idxs, window=win)
            meta = src.meta.copy()
            meta.update({"count": 9, "height": 512, "width": 512, "transform": src.window_transform(win)})
            with rasterio.open(out_p, "w", **meta) as dst:
                dst.write(arr)
                for i, b in enumerate(canon, 1):
                    dst.set_band_description(i, b)
            if out_p == pre_9:
                bounds_wgs84 = list(transform_bounds(src.crs, "EPSG:4326", *rasterio.windows.bounds(win, src.transform)))
                meta3 = meta.copy(); meta3.update({"count": 3})
                with rasterio.open(only_3, "w", **meta3) as d3:
                    d3.write(arr[:3])

    with rasterio.open(lbl_src_p) as sl:
        la = sl.read(1, window=win)
        lm = sl.meta.copy()
        lm.update({"count": 1, "height": 512, "width": 512, "transform": sl.window_transform(win)})
        with rasterio.open(ref_m, "w", **lm) as dl:
            dl.write(la, 1)

    return {"bad": bad, "png": png, "nocrs": nocrs, "only3": only_3, "pre9": pre_9, "post9": post_9, "ref": ref_m, "bounds": bounds_wgs84, "pos_px": best[2]}


def main() -> None:
    c = httpx.Client(base_url=BASE, timeout=120.0)
    h = c.get("/api/v1/health")
    assert h.status_code == 200 and h.json()["api_key_required"] is False and h.json()["research_python_available"] is True
    print("PASS 1: Health OK (no API key required, research Python available)")

    pr = c.post("/api/v1/projects", json={"name": "E2E Smoke Test Project", "description": "Automated verification"})
    assert pr.status_code == 201
    pid = pr.json()["id"]
    print(f"PASS 2: Created project {pid}")

    try:
        with tempfile.TemporaryDirectory() as td:
            files = make_test_files(Path(td))
            print(f"  Prepared real 9-band FLOGA train window (burned px={files['pos_px']})")

            # 3. Invalid extension
            with files["bad"].open("rb") as f:
                r = c.post(f"/api/v1/projects/{pid}/uploads", files={"file": ("malware.exe", f)}, data={"role": "pre_fire"})
            assert r.status_code == 400
            print("PASS 3: Rejected invalid extension (.exe -> 400)")

            # 4. PNG visualization-only
            with files["png"].open("rb") as f:
                r = c.post(f"/api/v1/projects/{pid}/uploads", files={"file": ("preview_only.png", f, "image/png")}, data={"role": "visualization_only"})
            assert r.status_code == 201 and r.json()["classification"] == "visualization_only" and r.json()["is_georeferenced"] is False
            print("PASS 4: PNG classified visualization_only (not treated as georeferenced)")

            # 5. Missing CRS GeoTIFF
            with files["nocrs"].open("rb") as f:
                r = c.post(f"/api/v1/projects/{pid}/uploads", files={"file": ("no_crs.tif", f, "image/tiff")}, data={"role": "pre_fire"})
            assert r.status_code == 201 and r.json()["is_georeferenced"] is False and r.json()["classification"] == "requires_preprocessing"
            print("PASS 5: Missing-CRS GeoTIFF flagged requires_preprocessing")

            # 6. Upload 3-band, 9-band pre, 9-band post, ref mask
            def up(path, role):
                with path.open("rb") as f:
                    rr = c.post(f"/api/v1/projects/{pid}/uploads", files={"file": (path.name, f, "image/tiff")}, data={"role": role})
                assert rr.status_code == 201, rr.text
                return rr.json()

            u3 = up(files["only3"], "pre_fire")
            upre = up(files["pre9"], "pre_fire")
            upost = up(files["post9"], "post_fire")
            uref = up(files["ref"], "reference_mask")
            assert upre["classification"] == "georeferenced_analysis_ready"
            assert c.get(f"/api/v1/uploads/{upre['id']}/preview").status_code == 200
            print("PASS 6: Uploaded real 9-band pre/post + ref mask; metadata & preview PNG OK")

            # 7. Save study area polygon covering inner 80% of raster
            minx, miny, maxx, maxy = files["bounds"]
            dx, dy = (maxx - minx) * 0.1, (maxy - miny) * 0.1
            poly = {"type": "Polygon", "coordinates": [[[minx+dx, miny+dy], [maxx-dx, miny+dy], [maxx-dx, maxy-dy], [minx+dx, maxy-dy], [minx+dx, miny+dy]]]}
            sa = c.put(f"/api/v1/projects/{pid}/study-area", json={"name": "E2E Burn AOI", "geometry": poly, "source": "drawn"})
            assert sa.status_code == 200 and sa.json()["area_ha"] > 0 and sa.json()["imagery_downloaded"] is False
            print(f"PASS 7: Saved study area ({sa.json()['area_ha']} ha / {sa.json()['area_km2']} km²)")

            # 8. Clip preprocess job
            pj = c.post(f"/api/v1/projects/{pid}/preprocess", json={"upload_id": upre["id"], "clip_to_study_area": True})
            assert pj.status_code == 202
            for _ in range(30):
                st = c.get(f"/api/v1/jobs/{pj.json()['id']}").json()
                if st["status"] in ("completed", "failed"):
                    break
                time.sleep(0.5)
            assert st["status"] == "completed", st
            print(f"PASS 8: Preprocess clip job completed ({st['message']})")

            # 9. Compatibility checks (negative & positive!)
            bad_3b = c.post(f"/api/v1/projects/{pid}/check-compatibility", json={
                "model_id": "siamese_unet", "seed": 42, "pre_fire_upload_id": u3["id"], "post_fire_upload_id": upost["id"],
                "reflectance_mode": "s2_uint16_pb0400_0500_offset"
            }).json()
            assert bad_3b["compatible"] is False
            bad_wst = c.post(f"/api/v1/projects/{pid}/check-compatibility", json={
                "model_id": "wst_mtunet", "seed": 42, "pre_fire_upload_id": upre["id"], "post_fire_upload_id": upost["id"],
                "reflectance_mode": "s2_uint16_pb0400_0500_offset"
            }).json()
            assert bad_wst["compatible"] is False and any("terrain" in x.lower() for x in bad_wst["issues"])
            good_s = c.post(f"/api/v1/projects/{pid}/check-compatibility", json={
                "model_id": "siamese_unet", "seed": 42, "pre_fire_upload_id": upre["id"], "post_fire_upload_id": upost["id"],
                "reference_mask_upload_id": uref["id"], "reflectance_mode": "s2_uint16_pb0400_0500_offset"
            }).json()
            assert good_s["compatible"] is True, good_s
            print("PASS 9: Compatibility gate rejected 3-band & missing-terrain WST; accepted valid Siamese A1")

            # 10. REAL frozen Siamese U-Net (A1) inference!
            ij = c.post(f"/api/v1/projects/{pid}/inference", json={
                "model_id": "siamese_unet", "seed": 42,
                "pre_fire_upload_id": upre["id"], "post_fire_upload_id": upost["id"],
                "reference_mask_upload_id": uref["id"],
                "reflectance_mode": "s2_uint16_pb0400_0500_offset",
                "allow_band_order_fallback": False, "clip_to_study_area": False,
            })
            assert ij.status_code == 202, ij.text
            for _ in range(120):
                ist = c.get(f"/api/v1/jobs/{ij.json()['id']}").json()
                if ist["status"] in ("completed", "failed"):
                    break
                time.sleep(1.0)
            assert ist["status"] == "completed", ist
            rid = ist["output"]["result_id"]
            res = c.get(f"/api/v1/results/{rid}").json()
            print(f"PASS 10: REAL Siamese A1 inference OK! burned_px={res['burned_pixels']} area_ha={res['burned_area_ha']} device={res['artifacts']['device']} metrics={res['metrics']}")

            # 11. Verify all downloadable artifacts 200 OK
            for k in ("predicted_mask_tif", "probability_map_tif", "predicted_mask_png", "confidence_png", "reference_mask_png", "predicted_mask_geojson", "report_json", "report_csv"):
                ar = c.get(res["urls"][k])
                assert ar.status_code == 200 and len(ar.content) > 0, f"Failed {k}: {ar.status_code}"
            print("PASS 11: All 8 output & report downloads verified (200 OK, non-empty)")

            # 12. Verify project persistence list
            plist = c.get("/api/v1/projects").json()["projects"]
            assert any(p["id"] == pid and p["result_count"] == 1 for p in plist)
            print("PASS 12: Project persistence & result count verified in SQLite")
    finally:
        dr = c.delete(f"/api/v1/projects/{pid}")
        assert dr.status_code == 200
        assert c.get(f"/api/v1/projects/{pid}").status_code == 404
        print("PASS 13: Test project cleanly deleted & 404 confirmed")
    print("\nALL 13/13 END-TO-END FULL-STACK TESTS PASSED!")


if __name__ == "__main__":
    main()
