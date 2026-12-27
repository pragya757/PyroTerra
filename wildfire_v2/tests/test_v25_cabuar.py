"""Unit tests for PyroTerra V2.5A CaBuAr preprocessing, loader & model compatibility.

Tests all 4 CaBuArDataset input modes (`mtu_temporal`, `siamese`, `wst_mtunet`,
`mtu_post_only`) directly against the existing unmodified V2.4 model architectures
on both CPU and Apple Silicon MPS (when available), plus checks:
  - Verified 12->9 canonical band mapping (drops B01, B08, B09; keeps B8A at idx 8)
  - Event-level split leakage check (zero uuid overlap across train/val/test)
  - Train-only spectral & terrain normalization provenance (no val/test, no HYBAS_ID)
  - Categorical integer watershed IDs preserved (never float)
  - Exact spatial alignment of terrain & watershed rasters
  - Protected legacy & V2.1–V2.3 SHA-256 baseline checksums unchanged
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
from wildfire_v2.models.siamese_unet import SiameseUNet
from wildfire_v2.models.wst_mtunet import WSTMTUNet
from wildfire_v2.preprocessing.cabuar_io import (
    CABUAR_ALL_12_BANDS,
    CABUAR_TO_CANONICAL_9_INDICES,
    TERRAIN_5_BANDS,
    CaBuArDataset,
    load_cabuar_norm_stats,
    load_cabuar_terrain_norm_stats,
)
from wildfire_v2.preprocessing.floga_io import CANONICAL_S2_9

PROC_ROOT = V2_ROOT / "data" / "processed" / "cabuar"
SPLIT_CSV = PROC_ROOT / "metadata" / "cabuar_split_manifest.csv"
SPEC_NORM = V2_ROOT / "configs" / "cabuar_train_norm_stats.json"
TER_NORM = V2_ROOT / "configs" / "cabuar_terrain_norm_stats.json"
RES_DIR = V2_ROOT / "results" / "v25_cabuar"

EXPECTED_PROTECTED = {
    "datasets/phase5_patches/norm_stats.json": "94a74dba6ff8d58b38810c93dd221022a3aeafa504b29404967f7ad9a7fdb373",
    "results/phase5b_patch_manifest.csv": "d0d31541759b6bcdc2245528362cdb29af1c4b38e1a71cb5a0bd988376141875",
    "wildfire_v2/configs/dataset_pointers.json": "8d825cb32781d96f10cb5cb576189af7dede8ef24499c299dc2acbba3279c397",
    "wildfire_v2/configs/floga_v2_train_norm_stats.json": "de85797904ee2b434cd607cb4ac8318577de3e13f03efa47fbec9e5ac5493f03",
    "wildfire_v2/configs/floga_v23_terrain_norm_stats.json": "f7efef19076fe118a03d9e8515f60cfc128391f53ae67252662fc47712b203a3",
    "wildfire_v2/results/v22_data_expansion/expanded_event_manifest.csv": "110030964c9129f91f1c1a48076a7a19b9abda3cf550754bb99fa8e2befa21ea",
}


def _sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


class TestV25CaBuAr(unittest.TestCase):
    def test_01_canonical_band_mapping_exact(self):
        mapped = tuple(CABUAR_ALL_12_BANDS[i] for i in CABUAR_TO_CANONICAL_9_INDICES)
        self.assertEqual(mapped, CANONICAL_S2_9)
        self.assertNotIn("B01", mapped)
        self.assertNotIn("B08", mapped)
        self.assertNotIn("B09", mapped)
        self.assertEqual(mapped[6], "B8A")

    def test_02_event_split_zero_leakage(self):
        df = pd.read_csv(SPLIT_CSV)
        tr = set(df.loc[df["split"] == "train", "event_id"])
        va = set(df.loc[df["split"] == "val", "event_id"])
        te = set(df.loc[df["split"] == "test", "event_id"])
        self.assertFalse(tr & va)
        self.assertFalse(tr & te)
        self.assertFalse(va & te)
        self.assertGreater(len(tr), 0)
        self.assertGreater(len(va), 0)
        self.assertGreater(len(te), 0)

    def test_03_train_only_norm_configs_valid(self):
        sm, ss, se = load_cabuar_norm_stats(SPEC_NORM)
        self.assertEqual(sm.shape, (9,))
        self.assertEqual(ss.shape, (9,))
        self.assertEqual(se["computed_from_split"], "train_only")
        self.assertFalse(se["uses_val_or_test_pixels"])

        tm, ts, te = load_cabuar_terrain_norm_stats(TER_NORM)
        self.assertEqual(tm.shape, (5,))
        self.assertEqual(ts.shape, (5,))
        self.assertEqual(tuple(te["bands"]), TERRAIN_5_BANDS)
        self.assertFalse(te["hybas_id_normalized"])
        self.assertTrue(te["aspect_in_unit_range"])

    def test_04_all_four_loader_modes_and_model_forward_compatibility(self):
        devs = ["cpu"] + (["mps"] if torch.backends.mps.is_available() else [])
        # Synthetic interface smoke test using ONE real train sample (no eval/training!)
        ds_mtu = CaBuArDataset(PROC_ROOT, SPLIT_CSV, "train", "mtu_temporal", SPEC_NORM)
        ds_sia = CaBuArDataset(PROC_ROOT, SPLIT_CSV, "train", "siamese", SPEC_NORM)
        ds_wst = CaBuArDataset(PROC_ROOT, SPLIT_CSV, "train", "wst_mtunet", SPEC_NORM, TER_NORM)
        ds_post = CaBuArDataset(PROC_ROOT, SPLIT_CSV, "train", "mtu_post_only", SPEC_NORM)

        s_mtu = ds_mtu[0]
        s_sia = ds_sia[0]
        s_wst = ds_wst[0]
        s_post = ds_post[0]

        self.assertEqual(tuple(s_mtu["x"].shape), (18, 512, 512))
        self.assertEqual(tuple(s_sia["x_pre"].shape), (9, 512, 512))
        self.assertEqual(tuple(s_sia["x_post"].shape), (9, 512, 512))
        self.assertEqual(tuple(s_wst["x_terrain"].shape), (5, 512, 512))
        self.assertEqual(tuple(s_wst["watershed_ids"].shape), (512, 512))
        self.assertFalse(s_wst["watershed_ids"].is_floating_point())
        self.assertEqual(tuple(s_post["x"].shape), (9, 512, 512))
        self.assertTrue(torch.all(torch.isfinite(s_mtu["x"])))
        self.assertTrue(torch.all(torch.isfinite(s_wst["x_terrain"])))
        # Invalid pixels must be zeroed post-normalization
        if not bool(torch.all(s_mtu["valid_mask"])):
            self.assertTrue(torch.all(s_mtu["x"][:, ~s_mtu["valid_mask"]] == 0.0))

        # Check shape-only forward compatibility using a 128x128 crop of real tensor (no real-data eval/training)
        with torch.no_grad():
            for dev in devs:
                m_mtu = MTUNet("floga", base_filters=16).to(dev)
                o1 = m_mtu(s_mtu["x"][:, :128, :128].unsqueeze(0).to(dev))
                self.assertEqual(tuple(o1["burn_probs"].shape), (1, 1, 128, 128))
                self.assertTrue(torch.all(torch.isfinite(o1["burn_logits"])))

                m_sia = SiameseUNet(9, base_filters=16).to(dev)
                o2 = m_sia(
                    s_sia["x_pre"][:, :128, :128].unsqueeze(0).to(dev),
                    s_sia["x_post"][:, :128, :128].unsqueeze(0).to(dev),
                )
                self.assertEqual(tuple(o2["burn_probs"].shape), (1, 1, 128, 128))

                m_wst = WSTMTUNet(9, 5, base_filters=16).to(dev)
                o3 = m_wst(
                    s_wst["x_pre"][:, :128, :128].unsqueeze(0).to(dev),
                    s_wst["x_post"][:, :128, :128].unsqueeze(0).to(dev),
                    s_wst["x_terrain"][:, :128, :128].unsqueeze(0).to(dev),
                    s_wst["watershed_ids"][:128, :128].unsqueeze(0).to(dev),
                    s_wst["watershed_valid_mask"][:128, :128].unsqueeze(0).to(dev),
                )
                self.assertEqual(tuple(o3["burn_probs"].shape), (1, 1, 128, 128))

    def test_05_terrain_raster_alignment_spotcheck(self):
        df = pd.read_csv(SPLIT_CSV)
        sub = df[df["terrain_available"].astype(bool)].head(5)
        for r in sub.itertuples(index=False):
            tdir = PROC_ROOT / r.terrain_rel_dir
            with rasterio.open(tdir / "terrain_features.tif") as ts, \
                 rasterio.open(tdir / "watershed_hybas_l12.tif") as hs, \
                 rasterio.open(tdir / "watershed_valid_mask.tif") as ms:
                self.assertEqual((ts.height, ts.width), (512, 512))
                self.assertEqual((hs.height, hs.width), (512, 512))
                self.assertEqual(str(ts.crs), r.crs)
                self.assertEqual(tuple(ts.descriptions), TERRAIN_5_BANDS)
                self.assertEqual(hs.dtypes, ("int64",))
                self.assertTrue(np.array_equal(ms.read(1), (hs.read(1) > 0).astype(np.uint8)))

    def test_06_protected_files_and_verification_json(self):
        for rel, exp in EXPECTED_PROTECTED.items():
            self.assertEqual(_sha256(PROJECT_ROOT / rel), exp, f"Protected file changed: {rel}")
        verif_p = RES_DIR / "cabuar_verification.json"
        self.assertTrue(verif_p.exists())
        v = json.loads(verif_p.read_text())
        self.assertEqual(v["status"], "COMPLETE_PASS")
        self.assertEqual(v["events_overlap_across_splits"], 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
