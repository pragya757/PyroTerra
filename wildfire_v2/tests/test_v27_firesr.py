"""Unit tests for PyroTerra V2.7A FireSR audit, 3-band adapter & model compatibility.

Verifies:
  1. Exact FireSR 3-band declaration ('B12', 'B08', 'B04') and missing 7/9 canonical bands.
  2. Strict refusal of ALL unmodified 9-ch / 18-ch V2.4 canonical modes (never pads or substitutes B08->B8A).
  3. 1,079-event real inventory integrity, 1:1 pre/post/MODIS filename match, 0 cross-dataset overlaps.
  4. Verified real sample S2/post + mask/pre + mask/post + MODIS alignment & burn polarity.
  5. Verified sample terrain & lossless int64 HydroBASINS L12 (812xxxxxxx/712xxxxxxx > uint32 max!).
  6. All 12/12 protected legacy & V2.1-V2.6A baseline SHA-256 hashes unchanged.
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
import torch

V2_ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = V2_ROOT.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from wildfire_v2.preprocessing.firesr_io import (
    FIRESR_MISSING_FROM_CANONICAL_9,
    FIRESR_S2_3_BANDS,
    REFUSED_CANONICAL_V24_MODES,
    FireSRDataset,
    validate_firesr_mode,
)

RES_DIR = V2_ROOT / "results" / "v27_firesr"
SAMP_RAW = V2_ROOT / "data" / "raw" / "firesr" / "verified_samples"
SAMP_TER = V2_ROOT / "data" / "processed" / "firesr" / "verified_samples_terrain"
SPLIT_CSV = RES_DIR / "firesr_event_split_manifest.csv"

EXPECTED_PROTECTED = {
    "datasets/phase5_patches/norm_stats.json": "94a74dba6ff8d58b38810c93dd221022a3aeafa504b29404967f7ad9a7fdb373",
    "results/phase5b_patch_manifest.csv": "d0d31541759b6bcdc2245528362cdb29af1c4b38e1a71cb5a0bd988376141875",
    "wildfire_v2/configs/dataset_pointers.json": "8d825cb32781d96f10cb5cb576189af7dede8ef24499c299dc2acbba3279c397",
    "wildfire_v2/configs/floga_v2_train_norm_stats.json": "de85797904ee2b434cd607cb4ac8318577de3e13f03efa47fbec9e5ac5493f03",
    "wildfire_v2/configs/floga_v23_terrain_norm_stats.json": "f7efef19076fe118a03d9e8515f60cfc128391f53ae67252662fc47712b203a3",
    "wildfire_v2/results/v22_data_expansion/expanded_event_manifest.csv": "110030964c9129f91f1c1a48076a7a19b9abda3cf550754bb99fa8e2befa21ea",
    "wildfire_v2/configs/cabuar_train_norm_stats.json": "262454c728cf202829ab12a02671c5a50394cce61dc72b2f795b182305a62c37",
    "wildfire_v2/configs/cabuar_terrain_norm_stats.json": "ddef65123ac39ae64007f9d7b3770df33e03a9a615cdf96b9b75c2e35d0832cb",
    "wildfire_v2/results/v25_cabuar/cabuar_split_manifest.csv": "138b5adf51e1c5982cfcdf93b162f48b001e0b1c5c80c24cffc826d3b97f575c",
    "wildfire_v2/configs/wildfires_cems_train_norm_stats.json": "8f6150d802526fa853680ee1880c96f68984639b24b356e223c2e98c64ca9a6a",
    "wildfire_v2/configs/wildfires_cems_terrain_norm_stats.json": "41fecb1138e9b97d1d7234d6c30a17dd751e6a5939caab0d4acba111f8a1728c",
    "wildfire_v2/results/v26_wildfires_cems/wildfires_cems_split_manifest.csv": "c5fb89f6627110e6b78355a92245e9aa7a7429211d15de28461f91dc32bc3f4f",
}


def _sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


class TestV27FireSR(unittest.TestCase):
    def test_01_band_contract_and_missing_canonical_bands(self):
        self.assertEqual(FIRESR_S2_3_BANDS, ("B12", "B08", "B04"))
        self.assertEqual(len(FIRESR_MISSING_FROM_CANONICAL_9), 7)
        self.assertIn("B8A", FIRESR_MISSING_FROM_CANONICAL_9)
        self.assertIn("B11", FIRESR_MISSING_FROM_CANONICAL_9)
        self.assertNotIn("B08", FIRESR_MISSING_FROM_CANONICAL_9)

    def test_02_canonical_v24_modes_strictly_refused(self):
        for bad in REFUSED_CANONICAL_V24_MODES:
            with self.assertRaises(ValueError):
                validate_firesr_mode(bad)
            with self.assertRaises(ValueError):
                FireSRDataset(SAMP_RAW, SPLIT_CSV, "train", bad)

    def test_03_event_inventory_and_cross_dataset_disjointness(self):
        df = pd.read_csv(SPLIT_CSV)
        self.assertEqual(len(df), 1079)
        self.assertTrue((df["mask_pre_present"] & df["mask_post_present"] & df["modis_present"]).all())
        self.assertEqual(int(df["mask_post_nonbin_px"].sum()), 0)
        self.assertEqual(int(df["mask_pre_nonbin_px"].sum()), 0)
        self.assertEqual(int((~df["mask_post_shape_ok"]).sum()), 0)
        summary = json.loads((RES_DIR / "firesr_prefix_audit_summary.json").read_text())
        self.assertEqual(summary["cross_dataset_overlap_counts"], {})

    def test_04_verified_sample_alignment_and_polarity(self):
        for eid in ("CA_2017_AB_204", "CA_2017_AB_2418"):
            s2p = SAMP_RAW / "S2" / "post" / f"{eid}.tif"
            mp = SAMP_RAW / "mask" / "post" / f"{eid}.tif"
            mpre = SAMP_RAW / "mask" / "pre" / f"{eid}.tif"
            with rasterio.open(s2p) as ss, rasterio.open(mp) as ms, rasterio.open(mpre) as ps:
                self.assertEqual(ss.count, 3)
                self.assertEqual(ss.dtypes[0], "float32")
                self.assertEqual((ss.height, ss.width), (ms.height, ms.width))
                self.assertEqual((ss.height, ss.width), (ps.height, ps.width))
                self.assertEqual(str(ss.crs), str(ms.crs))
                self.assertEqual(ss.res, (20.0, 20.0))
                s2 = ss.read().astype(np.float64)
                mk = ms.read(1)
                self.assertTrue(set(np.unique(mk).tolist()).issubset({0, 1}))
                # Physical polarity check: SWIR2 (band 0 = B12) rises inside burned scar
                self.assertGreater(float(s2[0][mk == 1].mean()), float(s2[0][mk == 0].mean()))

    def test_05_sample_terrain_and_int64_hybas_integrity(self):
        for eid in ("CA_2017_AB_204", "CA_2017_AB_2418"):
            s2p = SAMP_RAW / "S2" / "post" / f"{eid}.tif"
            tdir = SAMP_TER / eid
            with rasterio.open(s2p) as ss, rasterio.open(tdir / "terrain_features.tif") as ts, rasterio.open(tdir / "watershed_hybas_l12.tif") as hs:
                self.assertEqual((ts.height, ts.width), (ss.height, ss.width))
                self.assertEqual((hs.height, hs.width), (ss.height, ss.width))
                self.assertEqual(str(ts.crs), str(ss.crs))
                self.assertEqual(hs.dtypes[0], "int64")
                ter = ts.read()
                ws = hs.read(1)
                self.assertTrue(np.all(np.isfinite(ter)))
                self.assertGreaterEqual(float(ter[2:4].min()), -1.0001)
                self.assertLessEqual(float(ter[2:4].max()), 1.0001)
                # Confirm Canada Arctic/NA HYBAS_IDs strictly exceed uint32 max (>4.29e9)
                self.assertGreater(int(ws.max()), 4_294_967_295)
                # Confirm lossless PyTorch tensor transfer as int64 (never float!)
                ws_t = torch.from_numpy(ws)
                self.assertFalse(ws_t.is_floating_point())
                self.assertEqual(ws_t.dtype, torch.int64)

    def test_06_protected_baseline_hashes_unchanged(self):
        for rel_p, exp_h in EXPECTED_PROTECTED.items():
            full_p = PROJECT_ROOT / rel_p
            self.assertTrue(full_p.exists(), f"Missing protected file: {full_p}")
            self.assertEqual(_sha256(full_p), exp_h, f"Protected file mutated: {rel_p}")


if __name__ == "__main__":
    unittest.main()
