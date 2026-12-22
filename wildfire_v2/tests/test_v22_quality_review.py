"""Automated verification tests for V2.2 Post-Expansion Quality Review (Notebook 09).

Verifies:
  1. Spatial overlap helper functions & boundary cases (touching, 1-px overlap, multi-box union).
  2. Negative-crop anchor exclusion & crop-window encroachment guard on RandomizedFireCropSampler
     (including deterministic fallback on narrow safe strips and RuntimeError when fully blocked).
  3. Real expanded_event_manifest.csv integrity: 46 events (34 train / 10 val / 2 locked test),
     exact locked test IDs, and 2018/571879_115 retained in official train split.
  4. High-cloud/invalid pixel exclusion contract (SCL in {0,1,3,8,9,10}, sea!=0, label==2, nodata).
  5. Expanded V2 train-only normalization stats (floga_v2_train_norm_stats.json):
     canonical 9-band order, train_only provenance, zero val/test pixels, SHA-256 deduplication,
     no NaN/Inf, strictly positive std, plausible reflectance range.
  6. Legacy baseline SHA-256 checksums unchanged (zero modification to legacy norm_stats/manifests).
  7. Locked test split refusal via discover_floga_events(..., allow_test=False).
"""

from __future__ import annotations

import hashlib
import json
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from rasterio.transform import from_bounds

V2_ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = V2_ROOT.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from wildfire_v2.preprocessing.floga_io import (
    CANONICAL_S2_9,
    DEFAULT_SCL_EXCLUDE,
    build_valid_mask,
    discover_floga_events,
    load_train_only_norm_stats,
)
from wildfire_v2.preprocessing.random_crop_sampler import (
    RandomizedFireCropSampler,
    _boxes_intersect,
    build_event_mask_index,
    lonlat_bounds_to_pixel_box,
)

MANIFEST_PATH = V2_ROOT / "results" / "v22_data_expansion" / "expanded_event_manifest.csv"
OVERLAP_CSV_PATH = V2_ROOT / "results" / "v22_data_expansion" / "spatial_overlap_review.csv"
NEW_NORM_PATH = V2_ROOT / "configs" / "floga_v2_train_norm_stats.json"
VERIF_JSON_PATH = V2_ROOT / "results" / "v22_data_expansion" / "v22_post_expansion_verification.json"
POINTERS_PATH = V2_ROOT / "configs" / "dataset_pointers.json"

LOCKED_TEST_EVENTS = ["2019/637342_48", "2021/887929_754"]
EXPECTED_LEGACY_SHA256 = {
    "datasets/phase5_patches/norm_stats.json": "94a74dba6ff8d58b38810c93dd221022a3aeafa504b29404967f7ad9a7fdb373",
    "results/phase5b_patch_manifest.csv": "d0d31541759b6bcdc2245528362cdb29af1c4b38e1a71cb5a0bd988376141875",
    "wildfire_v2/configs/dataset_pointers.json": "8d825cb32781d96f10cb5cb576189af7dede8ef24499c299dc2acbba3279c397",
}


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class TestV22QualityReview(unittest.TestCase):
    def test_01_box_geometry_and_pixel_conversion(self):
        # Touching edges must NOT intersect (half-open intervals)
        self.assertFalse(_boxes_intersect((0, 0, 100, 100), (0, 100, 100, 200)))
        self.assertFalse(_boxes_intersect((0, 0, 100, 100), (100, 0, 200, 100)))
        # 1-pixel corner overlap MUST intersect
        self.assertTrue(_boxes_intersect((0, 0, 101, 101), (100, 100, 200, 200)))

        tf = from_bounds(20.0, 35.0, 21.0, 36.0, 100, 100)
        self.assertIsNone(
            lonlat_bounds_to_pixel_box(tf, 100, 100, (21.2, 35.0, 22.0, 36.0), (20.0, 35.0, 21.0, 36.0))
        )
        self.assertEqual(
            lonlat_bounds_to_pixel_box(tf, 100, 100, (20.9, 35.9, 21.5, 36.5), (20.0, 35.0, 21.0, 36.0)),
            (0, 90, 10, 100),
        )

    def test_02_negative_anchor_exclusion_and_window_guard(self):
        lbl = np.zeros((600, 600), dtype=np.uint8)
        lbl[480:500, 480:500] = 1
        vm = np.ones((600, 600), dtype=bool)
        forb = [(0, 0, 150, 200), (100, 100, 220, 250)]
        # Union = 150*200 + 120*150 - 50*100 = 30000 + 18000 - 5000 = 43000
        idx = build_event_mask_index("syn", lbl, vm, max_neg_anchors=400000, forbidden_neg_boxes_yx=forb)
        self.assertEqual(idx.excluded_neg_anchors_overlap, 43000)
        self.assertEqual(idx.total_pos_px, 400)

        # Verify no sampled negative anchor sits inside forbidden boxes
        for y, x in idx.neg_yx[:5000]:
            for by0, bx0, by1, bx1 in forb:
                self.assertFalse(by0 <= y < by1 and bx0 <= x < bx1)

        # Verify no 256x256 negative crop window intersects forbidden boxes
        sampler = RandomizedFireCropSampler(
            [idx], crop_size=256, pos_per_batch=1, neg_per_batch=10, batches_per_epoch=5, seed=42
        )
        for ep in range(3):
            for spec in sampler.sample_epoch(ep):
                if not spec.is_positive:
                    cbox = (spec.y0, spec.x0, spec.y0 + 256, spec.x0 + 256)
                    for fb in forb:
                        self.assertFalse(_boxes_intersect(cbox, fb))

    def test_03_narrow_fallback_and_fully_blocked_error(self):
        # Narrow safe strip exists at x0 in [200, 234]
        lbl_n = np.zeros((256, 520), dtype=np.uint8)
        lbl_n[10:20, 490:500] = 1
        vm_n = np.ones((256, 520), dtype=bool)
        idx_n = build_event_mask_index("narrow", lbl_n, vm_n, max_neg_anchors=200000, forbidden_neg_boxes_yx=[(0, 0, 256, 200)])
        samp_n = RandomizedFireCropSampler([idx_n], crop_size=256, pos_per_batch=1, neg_per_batch=3, batches_per_epoch=3, seed=7)
        for spec in samp_n.sample_epoch(0):
            if not spec.is_positive:
                self.assertFalse(_boxes_intersect((spec.y0, spec.x0, spec.y0 + 256, spec.x0 + 256), (0, 0, 256, 200)))

        # Completely blocked raster MUST raise RuntimeError
        lbl_b = np.zeros((300, 300), dtype=np.uint8)
        lbl_b[5:10, 5:10] = 1
        vm_b = np.ones((300, 300), dtype=bool)
        idx_b = build_event_mask_index("blocked", lbl_b, vm_b, max_neg_anchors=50000, forbidden_neg_boxes_yx=[(0, 0, 200, 200)])
        samp_b = RandomizedFireCropSampler([idx_b], crop_size=256, pos_per_batch=1, neg_per_batch=1, batches_per_epoch=1, seed=1)
        with self.assertRaises(RuntimeError):
            samp_b.sample_epoch(0)

    def test_04_manifest_splits_locked_test_and_high_cloud_retained(self):
        m = pd.read_csv(MANIFEST_PATH)
        self.assertEqual(len(m), 46)
        self.assertEqual(int((m["split"] == "train").sum()), 34)
        self.assertEqual(int((m["split"] == "val").sum()), 10)
        self.assertEqual(int((m["split"] == "test").sum()), 2)
        self.assertEqual(sorted(m.loc[m["split"] == "test", "event_id"].tolist()), sorted(LOCKED_TEST_EVENTS))
        self.assertIn("2018/571879_115", m.loc[m["split"] == "train", "event_id"].values)

        with self.assertRaises(PermissionError):
            discover_floga_events(POINTERS_PATH, split="test", allow_test=False)

    def test_05_cloud_shadow_and_invalid_exclusion_contract(self):
        pre = np.full((9, 10, 10), 0.2, dtype=np.float32)
        post = np.full((9, 10, 10), 0.2, dtype=np.float32)
        lbl = np.zeros((10, 10), dtype=np.uint8)
        scl_pre = np.full((10, 10), 4, dtype=np.uint8)
        scl_post = np.full((10, 10), 4, dtype=np.uint8)
        sea_pre = np.zeros((10, 10), dtype=np.uint8)
        sea_post = np.zeros((10, 10), dtype=np.uint8)

        for i, code in enumerate(DEFAULT_SCL_EXCLUDE):
            scl_post[0, i] = code
        sea_pre[1, 0] = 1
        lbl[1, 1] = 2
        raw_nd = np.zeros((10, 10), dtype=bool)
        raw_nd[1, 2] = True

        vm = build_valid_mask(pre, post, lbl, scl_pre, scl_post, sea_pre, sea_post, raw_post_nodata=raw_nd)
        for i in range(len(DEFAULT_SCL_EXCLUDE)):
            self.assertFalse(bool(vm[0, i]))
        self.assertFalse(bool(vm[1, 0]))
        self.assertFalse(bool(vm[1, 1]))
        self.assertFalse(bool(vm[1, 2]))
        self.assertEqual(int(vm.sum()), 100 - len(DEFAULT_SCL_EXCLUDE) - 3)

    def test_06_v2_train_only_norm_stats_valid(self):
        self.assertTrue(NEW_NORM_PATH.exists(), "Run Notebook 09 first to produce floga_v2_train_norm_stats.json")
        mean, std, entry = load_train_only_norm_stats(NEW_NORM_PATH, key="floga_v2_s2_l2a_9band")
        self.assertEqual(entry["computed_from_split"], "train_only")
        self.assertFalse(entry["uses_val_or_test_pixels"])
        self.assertEqual(tuple(entry["bands"]), CANONICAL_S2_9)
        self.assertEqual(entry["total_train_events"], 34)
        self.assertEqual(entry["unique_scene_pairs"], 31)
        self.assertEqual(mean.shape, (9,))
        self.assertEqual(std.shape, (9,))
        self.assertTrue(np.all(np.isfinite(mean)))
        self.assertTrue(np.all(np.isfinite(std)))
        self.assertTrue(np.all(std > 0.0))
        self.assertTrue(np.all((mean > 0.0) & (mean < 1.0)))
        self.assertEqual(entry["total_band_observations_pre_plus_post"], 2 * entry["valid_pair_pixels"])

    def test_07_overlap_csv_and_verification_json(self):
        self.assertTrue(OVERLAP_CSV_PATH.exists(), "Run Notebook 09 first to generate spatial_overlap_review.csv")
        self.assertTrue(VERIF_JSON_PATH.exists(), "Run Notebook 09 first to generate v22_post_expansion_verification.json")
        ov = pd.read_csv(OVERLAP_CSV_PATH)
        self.assertEqual(int((ov["split_pair"] == "val_vs_test").sum()), 0)
        self.assertEqual(int(ov["train_overlap_raw_pos_px"].max()), 0)

        verif = json.loads(VERIF_JSON_PATH.read_text())
        self.assertEqual(verif["review_status"], "COMPLETE_PASS")
        self.assertFalse(verif["dataset_counts"]["test_raster_pixels_read"])
        self.assertEqual(verif["issue_1_spatial_overlap"]["encroaching_neg_crops_post_fix"], 0)
        self.assertEqual(verif["issue_2_high_cloud_event"]["status"], "RETAINED_IN_TRAIN")
        self.assertEqual(verif["issue_2_high_cloud_event"]["cloud_shadow_leaked_into_valid_mask"], 0)
        self.assertFalse(verif["issue_3_expanded_normalization"]["legacy_norm_stats_modified"])

    def test_08_legacy_sha256_unchanged(self):
        for rel, exp in EXPECTED_LEGACY_SHA256.items():
            got = _sha256(PROJECT_ROOT / rel)
            self.assertEqual(got, exp, f"Protected legacy file modified: {rel}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
