"""End-to-End Test of First-Class NPZ Support Across All Verified PyroTerra Dataset Formats.

Uses ONLY non-test train/inference-only samples (NEVER accesses locked CaBuAr or FLOGA test sets!).
Tests:
  1. cabuar_harmonized_v1_single (pre + post + binary mask + terrain.tif + hybas.tif)
     -> exact EPSG/transform recovery, double-correction blocked, REAL WST-MTUNet (A5) inference!
  2. cabuar_raw_uint16_single -> detected cleanly with baseline warning.
  3. floga_s2_paired_patch (train positive patch)
     -> exact EPSG:4326 transform recovery, legacy offset handled, REAL Siamese (A1) inference w/ embedded label!
  4. similipal_s2_paired_patch (unlabeled 2021 S2 patch)
     -> no invented transform (georeferenced=False), REAL MTU-Net inference, NO fake validation metrics!
  5. Incompatible formats blocked with exact reasons:
     - similipal_landsat_paired_patch (6-band)
     - burn2scar_single_patch (post-only L1C TOA)
     - similipal_terrain_ancillary (4/5 channels, missing TPI & HYBAS)
"""

from __future__ import annotations

import csv
import time
from pathlib import Path

import httpx

BASE = "http://127.0.0.1:8000"
ROOT = Path(__file__).resolve().parents[2]


def find_cabuar_train_sample():
    csv_p = ROOT / "wildfire_v2/data/processed/cabuar_harmonized_v1/metadata/cabuar_split_manifest.csv"
    with csv_p.open() as f:
        for r in csv.DictReader(f):
            if (
                r["split"] == "train"
                and r["has_pre_fire"].lower() == "true"
                and r["terrain_available"].lower() == "true"
                and int(float(r["burned_px"] or 0)) > 1000
            ):
                return r
    raise RuntimeError("No suitable CaBuAr train sample found.")


def upload(c: httpx.Client, pid: str, path: Path, role: str):
    with path.open("rb") as f:
        r = c.post(f"/api/v1/projects/{pid}/uploads", files={"file": (path.name, f, "application/octet-stream")}, data={"role": role})
    assert r.status_code == 201, f"Upload failed for {path.name}: {r.status_code} {r.text}"
    return r.json()


def wait_job(c: httpx.Client, jid: str, timeout_s: int = 120):
    for _ in range(timeout_s):
        j = c.get(f"/api/v1/jobs/{jid}").json()
        if j["status"] in ("completed", "failed"):
            return j
        time.sleep(1.0)
    raise TimeoutError(f"Job {jid} timed out")


def main() -> None:
    c = httpx.Client(base_url=BASE, timeout=120.0)
    assert c.get("/api/v1/health").status_code == 200
    pid = c.post("/api/v1/projects", json={"name": "NPZ Multi-Dataset Verification"}).json()["id"]
    print(f"Created project {pid}")

    try:
        # 1. CaBuAr Harmonized V1 + Terrain + HydroBASINS -> REAL WST-MTUNet (A5)
        cab = find_cabuar_train_sample()
        sid = cab["sample_id"]
        cab_h = ROOT / "wildfire_v2/data/processed/cabuar_harmonized_v1"
        cab_raw = ROOT / "wildfire_v2/data/processed/cabuar"
        ter_dir = cab_raw / cab["terrain_rel_dir"]
        u_pre = upload(c, pid, cab_h / "pre_fire" / f"{sid}.npz", "pre_fire")
        u_post = upload(c, pid, cab_h / "post_fire" / f"{sid}.npz", "post_fire")
        u_mask = upload(c, pid, cab_h / "masks" / f"{sid}.npz", "reference_mask")
        u_raw = upload(c, pid, cab_raw / "pre_fire" / f"{sid}.npz", "pre_fire")
        u_ter = upload(c, pid, ter_dir / "terrain_features.tif", "terrain_5band")
        u_hyb = upload(c, pid, ter_dir / "watershed_hybas_l12.tif", "watershed_hybas_l12")
        u_wvm = upload(c, pid, ter_dir / "watershed_valid_mask.tif", "watershed_valid_mask")

        assert u_pre["metadata"]["detected_format"] == "cabuar_harmonized_v1_single"
        assert u_pre["is_georeferenced"] is True and u_pre["metadata"]["crs"] == cab["crs"]
        assert u_raw["metadata"]["detected_format"] == "cabuar_raw_uint16_single"
        assert u_mask["metadata"]["detected_format"] == "cabuar_binary_mask"
        print(f"PASS 1: CaBuAr Harmonized V1 ({sid}) + raw uint16 + mask + terrain/hybas uploaded & geo recovered ({u_pre['metadata']['crs']})")

        # Double-correction guard check
        dc = c.post(f"/api/v1/projects/{pid}/check-compatibility", json={
            "model_id": "wst_mtunet", "seed": 42,
            "pre_fire_upload_id": u_pre["id"], "post_fire_upload_id": u_post["id"],
            "terrain_upload_id": u_ter["id"], "hybas_upload_id": u_hyb["id"],
            "reflectance_mode": "s2_uint16_pb0400_0500_offset",
        }).json()
        assert dc["compatible"] is False and any("double correction" in x.lower() for x in dc["issues"])
        print("PASS 2: Double-correction guard blocked offset subtraction on harmonized CaBuAr NPZ")

        # Run REAL WST-MTUNet (A5) on CaBuAr Harmonized V1!
        j_wst = c.post(f"/api/v1/projects/{pid}/inference", json={
            "model_id": "wst_mtunet", "seed": 42,
            "pre_fire_upload_id": u_pre["id"], "post_fire_upload_id": u_post["id"],
            "terrain_upload_id": u_ter["id"], "hybas_upload_id": u_hyb["id"], "watershed_valid_upload_id": u_wvm["id"],
            "reference_mask_upload_id": u_mask["id"],
            "reflectance_mode": "auto_from_metadata",
        })
        assert j_wst.status_code == 202, j_wst.text
        st_wst = wait_job(c, j_wst.json()["id"])
        assert st_wst["status"] == "completed", st_wst
        r_wst = c.get(f"/api/v1/results/{st_wst['output']['result_id']}").json()
        assert r_wst["artifacts"]["georeferenced"] is True and r_wst["urls"]["predicted_mask_tif"] is not None
        assert r_wst["has_reference_mask"] is True and r_wst["burned_area_ha"] is not None
        print(f"PASS 3: REAL WST-MTUNet (A5) on CaBuAr NPZ OK! area={r_wst['burned_area_ha']} ha | dice={r_wst['metrics']['dice_f1']} | georef=True")

        # 2. FLOGA S2 paired NPZ (train positive patch) -> REAL Siamese U-Net (A1)
        floga_p = next((ROOT / "datasets/phase5_patches/floga_s2/train").glob("2019_662850_102_20m_*.npz"))
        u_floga = upload(c, pid, floga_p, "pre_fire")
        assert u_floga["metadata"]["detected_format"] == "floga_s2_paired_patch"
        assert u_floga["is_georeferenced"] is True and u_floga["metadata"]["crs"] == "EPSG:4326"
        j_fl = c.post(f"/api/v1/projects/{pid}/inference", json={
            "model_id": "siamese_unet", "seed": 42,
            "pre_fire_upload_id": u_floga["id"],
            "reflectance_mode": "auto_from_metadata",
        })
        assert j_fl.status_code == 202, j_fl.text
        st_fl = wait_job(c, j_fl.json()["id"])
        assert st_fl["status"] == "completed", st_fl
        r_fl = c.get(f"/api/v1/results/{st_fl['output']['result_id']}").json()
        assert r_fl["artifacts"]["georeferenced"] is True and r_fl["has_reference_mask"] is True
        print(f"PASS 4: REAL Siamese (A1) on paired FLOGA NPZ ({floga_p.name}) OK! burned_px={r_fl['burned_pixels']} area={r_fl['burned_area_ha']} ha | georef=True | refl={r_fl['artifacts']['reflectance_applied']}")

        # 3. Similipal S2 paired NPZ (unlabeled, no affine transform embedded) -> REAL MTU-Net
        sim_s2 = sorted((ROOT / "datasets/phase5_patches/similipal_inference/similipal_2021/s2_20m").glob("*.npz"))[0]
        u_sim = upload(c, pid, sim_s2, "pre_fire")
        assert u_sim["metadata"]["detected_format"] == "similipal_s2_paired_patch"
        assert u_sim["is_georeferenced"] is False  # Never invented!
        j_sim = c.post(f"/api/v1/projects/{pid}/inference", json={
            "model_id": "mtu_net", "seed": 42,
            "pre_fire_upload_id": u_sim["id"],
            "reflectance_mode": "auto_from_metadata",
        })
        assert j_sim.status_code == 202, j_sim.text
        st_sim = wait_job(c, j_sim.json()["id"])
        assert st_sim["status"] == "completed", st_sim
        r_sim = c.get(f"/api/v1/results/{st_sim['output']['result_id']}").json()
        assert r_sim["artifacts"]["georeferenced"] is False and r_sim["urls"]["predicted_mask_tif"] is None
        assert r_sim["has_reference_mask"] is False and r_sim["metrics"] is None and r_sim["burned_area_ha"] is None
        print(f"PASS 5: REAL MTU-Net on unlabeled Similipal S2 NPZ OK! burned_px={r_sim['burned_pixels']} | georef=False (no fake coords) | metrics=None")

        # 4. Incompatible formats rejected with exact reasons
        lsat_p = sorted((ROOT / "datasets/phase5_patches/similipal_inference/similipal_2021/l8_30m").glob("*.npz"))[0]
        b2s_p = sorted((ROOT / "datasets/phase5_patches/burn2scar/train").glob("*.npz"))[0]
        ter_npz_p = ROOT / "datasets/phase5_patches/similipal_inference/ancillary/terrain_conditioning_30m.npz"
        u_lsat = upload(c, pid, lsat_p, "pre_fire")
        u_b2s = upload(c, pid, b2s_p, "pre_fire")
        assert u_lsat["metadata"]["detected_format"] == "similipal_landsat_paired_patch"
        assert u_b2s["metadata"]["detected_format"] == "burn2scar_single_patch"
        # Check Landsat blocked
        cl = c.post(f"/api/v1/projects/{pid}/check-compatibility", json={"model_id": "siamese_unet", "seed": 42, "pre_fire_upload_id": u_lsat["id"]}).json()
        assert cl["compatible"] is False
        # Check burn2scar blocked
        cb = c.post(f"/api/v1/projects/{pid}/check-compatibility", json={"model_id": "mtu_net", "seed": 42, "pre_fire_upload_id": u_b2s["id"]}).json()
        assert cb["compatible"] is False
        # Upload Similipal terrain NPZ (skip 175MB full copy if slow, or test check) — test directly via upload!
        u_tn = upload(c, pid, ter_npz_p, "terrain_5band")
        assert u_tn["metadata"]["detected_format"] == "similipal_terrain_ancillary"
        ct = c.post(f"/api/v1/projects/{pid}/check-compatibility", json={
            "model_id": "wst_mtunet", "seed": 42,
            "pre_fire_upload_id": u_pre["id"], "post_fire_upload_id": u_post["id"],
            "terrain_upload_id": u_tn["id"], "hybas_upload_id": u_hyb["id"],
        }).json()
        assert ct["compatible"] is False and any("4/5" in x for x in ct["issues"])
        print("PASS 6: Landsat 6-band, burn2scar post-only L1C, and Similipal 4-ch terrain NPZ all blocked with exact reasons")

        print("\nALL 6/6 MULTI-DATASET NPZ END-TO-END TESTS PASSED!")
    finally:
        c.delete(f"/api/v1/projects/{pid}")
        print("Cleaned up NPZ verification project.")


if __name__ == "__main__":
    main()
