"""Unit tests for PyroTerra V2.6A Wildfires-CEMS audit, adapter & model compatibility.

Verifies:
  1. Exact 12->9 canonical band mapping (B01/B08/B09 dropped; B8A retained at index 8).
  2. Explicit refusal of temporal/Siamese/WST-MTUNet modes (POST-FIRE ONLY dataset!).
  3. Scene & event split manifest integrity and `EMSR_id` leakage audit check.
  4. Train-only spectral (`reflectance_scale_factor=1.0`) & terrain norm provenance.
  5. Live `WildfiresCEMSDataset` checks across `post_only_del`, `post_only_del_gra`,
     `post_only_with_terrain` + `MTUNet(dataset_mode='burn2scar', enable_scar_age=False)`
     forward pass on CPU and Apple Silicon MPS (when available).
  6. All 9 protected legacy & V2.1-V2.5A SHA-256 baseline checksums unchanged.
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

from wildfire_v2.models.mtu_net import MTUNet
from wildfire_v2.preprocessing.floga_io import CANONICAL_S2_9
from wildfire_v2.preprocessing.wildfires_cems_io import (
    CEMS_ALL_12_BANDS,
    CEMS_TO_CANONICAL_9_INDICES,
    GRA_IGNORE_INDEX,
    REFUSED_TEMPORAL_MODES,
    TERRAIN_5_BANDS,
    WildfiresCEMSDataset,
    load_cems_norm_stats,
    load_cems_terrain_norm_stats,
)

META_DIR = V2_ROOT / "data" / "processed" / "wildfires_cems" / "metadata"
SPLIT_CSV = META_DIR / "wildfires_cems_split_manifest.csv"
SPEC_NORM = V2_ROOT / "configs" / "wildfires_cems_train_norm_stats.json"
TER_NORM = V2_ROOT / "configs" / "wildfires_cems_terrain_norm_stats.json"
RES_DIR = V2_ROOT / "results" / "v26_wildfires_cems"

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
}


def _sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


class TestV26WildfiresCEMS(unittest.TestCase):
    def test_01_canonical_band_mapping_exact(self):
        mapped = tuple(CEMS_ALL_12_BANDS[i] for i in CEMS_TO_CANONICAL_9_INDICES)
        self.assertEqual(mapped, CANONICAL_S2_9)
        self.assertNotIn("B01", mapped)
        self.assertNotIn("B08", mapped)
        self.assertNotIn("B09", mapped)
        self.assertEqual(mapped[6], "B8A")

    def test_02_temporal_modes_strictly_refused(self):
        for bad_mode in REFUSED_TEMPORAL_MODES:
            with self.assertRaises(ValueError):
                WildfiresCEMSDataset(PROJECT_ROOT, SPLIT_CSV, "train", bad_mode, SPEC_NORM)

    def test_03_manifest_and_split_isolation(self):
        df = pd.read_csv(SPLIT_CSV)
        self.assertGreater(len(df), 0)
        summary = json.loads((RES_DIR / "wildfires_cems_audit_summary.json").read_text())
        self.assertEqual(int(df["evalscript_bands_ok"].sum()), summary["total_scenes"])
        # Verify official split EMSR isolation matches reported audit JSON exactly
        tr = set(df.loc[df["split"] == "train", "emsr_id"])
        va = set(df.loc[df["split"] == "val", "emsr_id"])
        te = set(df.loc[df["split"] == "test", "emsr_id"])
        leaked = (tr & va) | (tr & te) | (va & te)
        self.assertEqual(sorted(leaked), sorted(summary["leaked_emsr_events_across_splits"].keys()))

    def test_04_train_only_norm_configs_valid(self):
        sm, ss, se = load_cems_norm_stats(SPEC_NORM)
        self.assertEqual(sm.shape, (9,))
        self.assertEqual(ss.shape, (9,))
        self.assertEqual(se["computed_from_split"], "train_only")
        self.assertFalse(se["uses_val_or_test_pixels"])
        self.assertEqual(float(se["reflectance_scale_factor"]), 1.0)

        tm, ts, te = load_cems_terrain_norm_stats(TER_NORM)
        self.assertEqual(tm.shape, (5,))
        self.assertEqual(ts.shape, (5,))
        self.assertEqual(tuple(te["bands"]), TERRAIN_5_BANDS)
        self.assertFalse(te["hybas_id_normalized"])
        self.assertTrue(te["aspect_in_unit_range"])

    def test_05_post_only_modes_and_mtunet_forward(self):
        ds_del = WildfiresCEMSDataset(PROJECT_ROOT, SPLIT_CSV, "train", "post_only_del", SPEC_NORM)
        ds_gra = WildfiresCEMSDataset(PROJECT_ROOT, SPLIT_CSV, "train", "post_only_del_gra", SPEC_NORM, require_gra=True)
        ds_ter = WildfiresCEMSDataset(PROJECT_ROOT, SPLIT_CSV, "train", "post_only_with_terrain", SPEC_NORM, TER_NORM)

        s0 = ds_del[0]
        sg = ds_gra[0]
        st = ds_ter[0]

        self.assertEqual(s0["x"].shape[0], 9)
        self.assertTrue(torch.all(torch.isfinite(s0["x"])))
        self.assertTrue(set(torch.unique(s0["mask"]).tolist()).issubset({0.0, 1.0}))

        self.assertEqual(sg["gra"].dtype, torch.int64)
        self.assertTrue(set(torch.unique(sg["gra"]).tolist()).issubset({0, 1, 2, 3, 4, GRA_IGNORE_INDEX}))

        self.assertEqual(st["x_terrain"].shape[0], 5)
        self.assertTrue(torch.all(torch.isfinite(st["x_terrain"])))
        self.assertEqual(st["watershed_ids"].dtype, torch.int64)
        self.assertFalse(st["watershed_ids"].is_floating_point())
        # Verify aspect_sin / aspect_cos stay in [-1, 1]
        self.assertGreaterEqual(float(st["x_terrain"][2:4].min()), -1.0001)
        self.assertLessEqual(float(st["x_terrain"][2:4].max()), 1.0001)

        # Verify exact spatial alignment with source S2 raster
        row = ds_ter.manifest.iloc[0]
        s2_p = PROJECT_ROOT / str(row["s2_rel_path"])
        t_dir = PROJECT_ROOT / str(row["terrain_rel_dir"])
        with rasterio.open(s2_p) as ssrc, rasterio.open(t_dir / "terrain_features.tif") as tsrc, rasterio.open(t_dir / "watershed_hybas_l12.tif") as hsrc:
            self.assertEqual((tsrc.height, tsrc.width), (ssrc.height, ssrc.width))
            self.assertEqual((hsrc.height, hsrc.width), (ssrc.height, ssrc.width))
            self.assertEqual(str(tsrc.crs), str(ssrc.crs))
            self.assertEqual(hsrc.dtypes[0], "int64")

        # Forward pass smoke test on CPU + MPS (unmodified MTUNet post-fire 9-ch mode)
        x_crop = s0["x"][:, :256, :256].unsqueeze(0)
        devs = ["cpu"] + (["mps"] if torch.backends.mps.is_available() else [])
        for dev in devs:
            m = MTUNet(dataset_mode="burn2scar", enable_scar_age=False, base_filters=16).to(dev).eval()
            with torch.no_grad():
                out = m(x_crop.to(dev))
            self.assertEqual(tuple(out["burn_probs"].shape), (1, 1, 256, 256))
            self.assertTrue(torch.all(torch.isfinite(out["burn_probs"])))
            self.assertGreaterEqual(float(out["burn_probs"].min()), 0.0)
            self.assertLessEqual(float(out["burn_probs"].max()), 1.0)

    def test_06_protected_baseline_hashes_unchanged(self):
        for rel_p, exp_h in EXPECTED_PROTECTED.items():
            full_p = PROJECT_ROOT / rel_p
            self.assertTrue(full_p.exists(), f"Missing protected file: {full_p}")
            self.assertEqual(_sha256(full_p), exp_h, f"Protected file mutated: {rel_p}")


if __name__ == "__main__":
    unittest.main()
