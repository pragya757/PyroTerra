"""Automated verification suite for V2.3 DEM and HydroBASINS Preparation.

Verifies:
  1. All 46 FLOGA events have generated terrain_features.tif, watershed_hybas_l12.tif,
     watershed_valid_mask.tif, and metadata.json.
  2. Exact CRS, dimensions (H, W), and affine transform match each event's Sentinel-2
     header metadata (header-only for locked test — ZERO test burned-area labels read).
  3. Terrain bands, dtypes, nodata sentinel (-9999.0), consistent nodata propagation,
     zero NaN/Inf in valid pixels, slope in [0, 90], aspect_sin/cos in [-1, 1].
  4. HydroBASINS categorical uint32 IDs preserved (no accidental normalization),
     watershed_valid == (HYBAS_ID > 0), and non-zero coverage on land events.
  5. Train-only continuous terrain normalization config (floga_v23_terrain_norm_stats.json):
     train_only provenance, zero val/test pixels, finite positive stds, unit-range aspect,
     HYBAS_ID excluded from normalization.
  6. Manifest split counts (34 / 10 / 2) and locked test events unchanged.
  7. Protected legacy & V2.2 SHA-256 baseline checksums unchanged.
  8. Verification JSON & coverage CSV reports present and COMPLETE_PASS.
"""

from __future__ import annotations

import hashlib
import json
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
from rasterio.windows import Window

V2_ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = V2_ROOT.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from wildfire_v2.preprocessing.v23_terrain_pipeline import (
    DEM_NODATA,
    HYDRO_NODATA,
    TERRAIN_BANDS,
    _compute_local_terrain_bands,
    choose_utm_crs,
    event_s2_header_path,
    read_s2_grid_spec,
)

MANIFEST_PATH = V2_ROOT / "results" / "v22_data_expansion" / "expanded_event_manifest.csv"
TERRAIN_ROOT = V2_ROOT / "data" / "terrain"
RES_DIR = V2_ROOT / "results" / "v23_terrain_preparation"
NORM_PATH = V2_ROOT / "configs" / "floga_v23_terrain_norm_stats.json"
VERIF_PATH = RES_DIR / "v23_verification.json"

LOCKED_TEST_EVENTS = ["2019/637342_48", "2021/887929_754"]
EXPECTED_PROTECTED_SHA256 = {
    "datasets/phase5_patches/norm_stats.json": "94a74dba6ff8d58b38810c93dd221022a3aeafa504b29404967f7ad9a7fdb373",
    "results/phase5b_patch_manifest.csv": "d0d31541759b6bcdc2245528362cdb29af1c4b38e1a71cb5a0bd988376141875",
    "wildfire_v2/configs/dataset_pointers.json": "8d825cb32781d96f10cb5cb576189af7dede8ef24499c299dc2acbba3279c397",
    "wildfire_v2/configs/floga_v2_train_norm_stats.json": "de85797904ee2b434cd607cb4ac8318577de3e13f03efa47fbec9e5ac5493f03",
    "wildfire_v2/results/v22_data_expansion/expanded_event_manifest.csv": "110030964c9129f91f1c1a48076a7a19b9abda3cf550754bb99fa8e2befa21ea",
}


def _sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class TestV23Terrain(unittest.TestCase):
    def test_01_utm_zone_selection(self):
        self.assertEqual(choose_utm_crs(20.5, 38.0), "EPSG:32634")
        self.assertEqual(choose_utm_crs(23.9, 38.0), "EPSG:32634")
        self.assertEqual(choose_utm_crs(24.1, 38.0), "EPSG:32635")
        self.assertEqual(choose_utm_crs(27.5, 36.0), "EPSG:32635")

    def test_01b_horn_slope_aspect_and_tpi_analytic(self):
        yy, xx = np.meshgrid(np.arange(100, dtype=np.float32), np.arange(100, dtype=np.float32), indexing="ij")
        # 1) Flat plane => slope=0, sin=0, cos=1, TPI=0
        flat = np.full((100, 100), 250.0, dtype=np.float32)
        sf = _compute_local_terrain_bands(flat, res_m=30.0, tpi_radius_px=5)
        self.assertAlmostEqual(float(sf[1, 50, 50]), 0.0, places=5)
        self.assertAlmostEqual(float(sf[2, 50, 50]), 0.0, places=5)
        self.assertAlmostEqual(float(sf[3, 50, 50]), 1.0, places=5)
        self.assertAlmostEqual(float(sf[4, 50, 50]), 0.0, places=4)
        # 2) East-facing 45-deg slope (drops 30 m per 30 m step eastward) => aspect=90 deg (sin=1, cos=0)
        east = (3000.0 - xx * 30.0).astype(np.float32)
        se = _compute_local_terrain_bands(east, res_m=30.0, tpi_radius_px=5)
        self.assertAlmostEqual(float(se[1, 50, 50]), 45.0, places=3)
        self.assertAlmostEqual(float(se[2, 50, 50]), 1.0, places=4)
        self.assertAlmostEqual(float(se[3, 50, 50]), 0.0, places=4)
        # 3) South-facing 45-deg slope (drops 30 m per 30 m step southward) => aspect=180 deg (sin=0, cos=-1)
        south = (3000.0 - yy * 30.0).astype(np.float32)
        ss = _compute_local_terrain_bands(south, res_m=30.0, tpi_radius_px=5)
        self.assertAlmostEqual(float(ss[1, 50, 50]), 45.0, places=3)
        self.assertAlmostEqual(float(ss[2, 50, 50]), 0.0, places=4)
        self.assertAlmostEqual(float(ss[3, 50, 50]), -1.0, places=4)
        # 4) North-facing 45-deg slope => aspect=0 deg (sin=0, cos=+1)
        north = (yy * 30.0).astype(np.float32)
        sn = _compute_local_terrain_bands(north, res_m=30.0, tpi_radius_px=5)
        self.assertAlmostEqual(float(sn[1, 50, 50]), 45.0, places=3)
        self.assertAlmostEqual(float(sn[2, 50, 50]), 0.0, places=4)
        self.assertAlmostEqual(float(sn[3, 50, 50]), 1.0, places=4)
        # 5) Nodata propagation: missing center => all 5 bands nodata
        bump = flat.copy()
        bump[50, 50] = DEM_NODATA
        sb = _compute_local_terrain_bands(bump, res_m=30.0, tpi_radius_px=5)
        self.assertTrue(np.all(sb[:, 50, 50] == DEM_NODATA))

    def test_02_all_46_events_exist_and_align_to_s2_headers(self):
        m = pd.read_csv(MANIFEST_PATH)
        self.assertEqual(len(m), 46)
        for _, r in m.iterrows():
            eid = r["event_id"]
            y, fid = eid.split("/")
            ev_dir = TERRAIN_ROOT / "events" / r["collection"] / f"event_{y}_{fid}"
            t_tif = ev_dir / "terrain_features.tif"
            h_tif = ev_dir / "watershed_hybas_l12.tif"
            m_tif = ev_dir / "watershed_valid_mask.tif"
            meta_p = ev_dir / "metadata.json"
            for p in (t_tif, h_tif, m_tif, meta_p):
                self.assertTrue(p.exists(), f"Missing {p}")

            spec = read_s2_grid_spec(event_s2_header_path(PROJECT_ROOT, r))
            meta = json.loads(meta_p.read_text())
            self.assertFalse(meta["test_labels_read"])
            self.assertEqual(meta["split"], r["split"])

            with rasterio.open(t_tif) as ts, rasterio.open(h_tif) as hs, rasterio.open(m_tif) as ms:
                self.assertEqual(tuple(ts.descriptions), TERRAIN_BANDS)
                self.assertEqual(ts.dtypes, ("float32",) * 5)
                self.assertEqual(ts.nodata, DEM_NODATA)
                self.assertEqual(hs.dtypes, ("uint32",))
                self.assertEqual(hs.nodata, HYDRO_NODATA)
                self.assertEqual(ms.dtypes, ("uint8",))
                for ds in (ts, hs, ms):
                    self.assertEqual(str(ds.crs), spec["crs"])
                    self.assertEqual((ds.height, ds.width), (spec["height"], spec["width"]))
                    diff = max(abs(a - b) for a, b in zip(tuple(ds.transform)[:6], spec["transform"]))
                    self.assertLess(diff, 1e-8)

    def test_03_terrain_values_nodata_and_watershed_mask_spotcheck(self):
        # Check one sen2_20 train, one sen2_60 train, one val, and both locked test events
        sample_ids = [
            "2019/662850_102",
            "2017/501230_16",
            "2020/794018_404",
            "2019/637342_48",
            "2021/887929_754",
        ]
        m = pd.read_csv(MANIFEST_PATH)
        for eid in sample_ids:
            r = m.loc[m["event_id"] == eid].iloc[0]
            y, fid = eid.split("/")
            ev_dir = TERRAIN_ROOT / "events" / r["collection"] / f"event_{y}_{fid}"
            with rasterio.open(ev_dir / "terrain_features.tif") as ts, \
                 rasterio.open(ev_dir / "watershed_hybas_l12.tif") as hs, \
                 rasterio.open(ev_dir / "watershed_valid_mask.tif") as ms:
                arr = ts.read(window=Window(0, 0, min(512, ts.width), min(512, ts.height)))
                hid = hs.read(1, window=Window(0, 0, min(512, ts.width), min(512, ts.height)))
                wm = ms.read(1, window=Window(0, 0, min(512, ts.width), min(512, ts.height)))

                any_nd = np.any(arr == DEM_NODATA, axis=0)
                all_nd = np.all(arr == DEM_NODATA, axis=0)
                self.assertTrue(np.array_equal(any_nd, all_nd))
                valid = ~any_nd
                if np.any(valid):
                    vv = arr[:, valid]
                    self.assertTrue(np.all(np.isfinite(vv)))
                    self.assertTrue(np.all((vv[1] >= 0.0) & (vv[1] <= 90.0)))
                    self.assertTrue(np.all((vv[2] >= -1.0) & (vv[2] <= 1.0)))
                    self.assertTrue(np.all((vv[3] >= -1.0) & (vv[3] <= 1.0)))
                self.assertTrue(np.array_equal(wm, (hid > 0).astype(np.uint8)))

    def test_04_train_only_norm_stats_valid(self):
        self.assertTrue(NORM_PATH.exists())
        payload = json.loads(NORM_PATH.read_text())
        pri = payload["floga_v23_terrain_5band_land_only"]
        self.assertEqual(pri["computed_from_split"], "train_only")
        self.assertFalse(pri["uses_val_or_test_pixels"])
        self.assertEqual(pri["total_train_events"], 34)
        self.assertEqual(tuple(pri["bands"]), TERRAIN_BANDS)
        self.assertTrue(pri["aspect_in_unit_range"])
        self.assertTrue(np.all(np.isfinite(pri["mean"])))
        self.assertTrue(np.all(np.isfinite(pri["std"])))
        self.assertTrue(np.all(np.asarray(pri["std"]) > 0))
        self.assertNotIn("HYBAS_ID", pri["bands"])

    def test_05_reports_splits_and_verification_json(self):
        self.assertTrue((RES_DIR / "dem_coverage_report.csv").exists())
        self.assertTrue((RES_DIR / "hydrobasins_coverage_report.csv").exists())
        self.assertTrue(VERIF_PATH.exists())
        verif = json.loads(VERIF_PATH.read_text())
        self.assertEqual(verif["status"], "COMPLETE_PASS")
        self.assertEqual(verif["events_validated"], 46)
        self.assertEqual(verif["events_passed"], 46)
        self.assertFalse(verif["test_labels_read"])
        self.assertEqual(verif["locked_test_events"], LOCKED_TEST_EVENTS)
        self.assertFalse(verif["normalization"]["hybas_id_normalized"])

        dem_df = pd.read_csv(RES_DIR / "dem_coverage_report.csv")
        hy_df = pd.read_csv(RES_DIR / "hydrobasins_coverage_report.csv")
        self.assertEqual(len(dem_df), 46)
        self.assertEqual(len(hy_df), 46)
        self.assertTrue((dem_df["status"] == "PASS").all())
        self.assertTrue((hy_df["watershed_valid_pct"] > 0.0).all())

    def test_06_protected_legacy_and_v22_sha256_unchanged(self):
        for rel, exp in EXPECTED_PROTECTED_SHA256.items():
            self.assertEqual(_sha256(PROJECT_ROOT / rel), exp, f"Modified protected file: {rel}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
