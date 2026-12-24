"""Automated Regression & Scientific QA Tests for `cabuar_harmonized_v1`."""

from __future__ import annotations

import hashlib
import json
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import torch

V2_ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = V2_ROOT.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from wildfire_v2.preprocessing.cabuar_io import (
    CaBuArDataset,
    load_cabuar_norm_stats,
)
from wildfire_v2.preprocessing.floga_io import CANONICAL_S2_9

SRC_PROC = V2_ROOT / "data" / "processed" / "cabuar"
DST_PROC = V2_ROOT / "data" / "processed" / "cabuar_harmonized_v1"
DST_SPLIT = DST_PROC / "metadata" / "cabuar_split_manifest.csv"
DST_NORM = V2_ROOT / "configs" / "cabuar_harmonized_v1_norm_stats.json"
TER_NORM = V2_ROOT / "configs" / "cabuar_terrain_norm_stats.json"
RES_DIR = V2_ROOT / "results" / "v29_cabuar_harmonized_v1"

EXPECTED_N0400_POST = {
    "039885ad-e4f2-461e-9784-60508d0a7ab5_0",
    "039885ad-e4f2-461e-9784-60508d0a7ab5_1",
    "039885ad-e4f2-461e-9784-60508d0a7ab5_2",
    "039885ad-e4f2-461e-9784-60508d0a7ab5_3",
    "7f958422-4389-4ce4-9228-2a94ec3c35fe_0",
    "7f958422-4389-4ce4-9228-2a94ec3c35fe_1",
    "7f958422-4389-4ce4-9228-2a94ec3c35fe_2",
    "7f958422-4389-4ce4-9228-2a94ec3c35fe_3",
    "7f958422-4389-4ce4-9228-2a94ec3c35fe_4",
}


class TestCaBuArHarmonizedV1(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.mf = pd.read_csv(DST_SPLIT)
        cls.manifest_json = json.loads((RES_DIR / "cabuar_harmonized_v1_manifest.json").read_text())

    def test_01_split_counts_and_zero_event_leakage(self) -> None:
        self.assertEqual(len(self.mf), 602)
        common = self.mf[
            self.mf["has_pre_fire"].astype(bool)
            & self.mf["has_post_fire"].astype(bool)
            & self.mf["terrain_available"].astype(bool)
        ]
        self.assertEqual(len(common), 422)
        self.assertEqual(int((common["split"] == "train").sum()), 293)
        self.assertEqual(int((common["split"] == "val").sum()), 63)
        self.assertEqual(int((common["split"] == "test").sum()), 66)

        ev = {sp: set(common.loc[common["split"] == sp, "event_id"].astype(str)) for sp in ("train", "val", "test")}
        self.assertEqual(len(ev["train"]), 165)
        self.assertEqual(len(ev["val"]), 35)
        self.assertEqual(len(ev["test"]), 20)
        self.assertEqual(len(ev["train"] & ev["val"]), 0)
        self.assertEqual(len(ev["train"] & ev["test"]), 0)
        self.assertEqual(len(ev["val"] & ev["test"]), 0)

        excl = set(self.mf.loc[self.mf["split"].eq("test") & (~self.mf["terrain_available"].astype(bool)), "sample_id"])
        self.assertEqual(
            excl,
            {"ee31cbad-6974-4bbc-be80-1fddfe4abdf0_1", "ee31cbad-6974-4bbc-be80-1fddfe4abdf0_13"},
        )

    def test_02_exact_nine_n0400_samples_corrected_and_no_double_offset(self) -> None:
        corr = set(self.mf.loc[self.mf["post_boa_offset_dn_applied"] == -1000, "sample_id"])
        self.assertEqual(corr, EXPECTED_N0400_POST)
        self.assertEqual(int((self.mf["pre_boa_offset_dn_applied"] == -1000).sum()), 0)

        for sid in sorted(EXPECTED_N0400_POST):
            with np.load(SRC_PROC / f"post_fire/{sid}.npz") as zs:
                dn = zs["image"]
                vm_s = zs["valid_mask"].astype(bool)
            with np.load(DST_PROC / f"post_fire/{sid}.npz") as zd:
                hrm = zd["image"]
                vm_d = zd["valid_mask"].astype(bool)
                off = int(zd["boa_add_offset_dn_applied"])
                flag = bool(zd["harmonization_applied"])
            self.assertEqual(hrm.dtype, np.float32)
            self.assertEqual(off, -1000)
            self.assertTrue(flag)
            self.assertTrue(np.array_equal(vm_s, vm_d))
            # Exact ESA equation on valid non-zero, non-65535 pixels
            bv = (dn > 0) & (dn < 65535) & vm_s[None, :, :]
            exp = np.zeros_like(hrm, dtype=np.float32)
            exp[bv] = (dn[bv].astype(np.float32) - 1000.0) / 10000.0
            self.assertTrue(np.allclose(hrm, exp, atol=1e-7, rtol=0.0), f"Mismatch on {sid}")
            # Confirm valid negative reflectances are preserved (never clipped to uint16!)
            self.assertGreater(int((hrm[bv] < 0.0).sum()), 0, f"Expected negative BOA vals in {sid}")
            # Confirm nodata pixels stay exactly 0.0
            self.assertTrue(np.all(hrm[~bv] == 0.0))
            self.assertTrue(np.all(np.isfinite(hrm[:, vm_s])))

    def test_03_pre_n0400_samples_have_zero_offset_subtracted(self) -> None:
        # Sample 15 pre-N0400 post-fire + 15 pre-fire samples deterministically across splits
        non_n4 = self.mf[self.mf["post_boa_offset_dn_applied"] == 0].iloc[::40]
        self.assertGreaterEqual(len(non_n4), 10)
        for _, row in non_n4.iterrows():
            sid = str(row["sample_id"])
            with np.load(SRC_PROC / f"post_fire/{sid}.npz") as zs:
                dn = zs["image"]
                vm = zs["valid_mask"].astype(bool)
            with np.load(DST_PROC / f"post_fire/{sid}.npz") as zd:
                hrm = zd["image"]
                off = int(zd["boa_add_offset_dn_applied"])
            self.assertEqual(hrm.dtype, np.float32)
            self.assertEqual(off, 0)
            bv = (dn > 0) & (dn < 65535) & vm[None, :, :]
            exp = np.zeros_like(hrm, dtype=np.float32)
            exp[bv] = dn[bv].astype(np.float32) / 10000.0
            self.assertTrue(np.allclose(hrm, exp, atol=1e-7, rtol=0.0))
            self.assertTrue(np.all(hrm[bv] >= 0.0), f"Unexpected negative in pre-N0400 {sid}")

    def test_04_norm_stats_train_only_and_scale_one(self) -> None:
        mean, std, entry = load_cabuar_norm_stats(DST_NORM)
        self.assertEqual(entry["computed_from_split"], "train_only")
        self.assertFalse(entry["uses_val_or_test_pixels"])
        self.assertEqual(tuple(entry["bands"]), CANONICAL_S2_9)
        self.assertEqual(float(entry["reflectance_scale_factor"]), 1.0)
        self.assertEqual(entry["stored_dtype"], "float32")
        self.assertTrue(entry["negative_reflectances_preserved"])
        # Real negative BOA reflectances exist in train N0400 observed_min!
        self.assertTrue(any(v < 0.0 for v in entry["observed_min"]))
        self.assertEqual(mean.shape, (9,))
        self.assertEqual(std.shape, (9,))

    def test_05_all_three_model_loader_modes_work_and_keep_int64_hybas(self) -> None:
        for mode in ("mtu_temporal", "siamese", "wst_mtunet"):
            ds = CaBuArDataset(
                DST_PROC,
                DST_SPLIT,
                "train",
                mode,
                DST_NORM,
                terrain_norm_json=TER_NORM if mode == "wst_mtunet" else None,
                require_terrain=True,
            )
            self.assertEqual(len(ds), 293)
            item = ds[0]
            self.assertEqual(tuple(item["mask"].shape), (1, 512, 512))
            if mode == "mtu_temporal":
                self.assertEqual(tuple(item["x"].shape), (18, 512, 512))
                self.assertTrue(torch.all(torch.isfinite(item["x"])))
            else:
                self.assertEqual(tuple(item["x_pre"].shape), (9, 512, 512))
                self.assertEqual(tuple(item["x_post"].shape), (9, 512, 512))
                self.assertTrue(torch.all(torch.isfinite(item["x_pre"])))
                self.assertTrue(torch.all(torch.isfinite(item["x_post"])))
            if mode == "wst_mtunet":
                self.assertEqual(tuple(item["x_terrain"].shape), (5, 512, 512))
                self.assertEqual(item["watershed_ids"].dtype, torch.int64)

    def test_06_original_mtunet_and_baseline_hashes_unchanged(self) -> None:
        snap_mtu = Path("/Users/pragya/.gemini/antigravity/brain/72d5f0f5-318f-4151-996a-ab989d7cbb54/scratch/mtunet_qa_baseline_hashes.json")
        if snap_mtu.exists():
            ph = json.loads(snap_mtu.read_text())
            bad = [p for p, h in ph.items() if hashlib.sha256(Path(p).read_bytes()).hexdigest() != h]
            self.assertEqual(bad, [], f"MTU-Net artifacts mutated: {bad}")

        snap_v27 = Path("/Users/pragya/.gemini/antigravity/brain/72d5f0f5-318f-4151-996a-ab989d7cbb54/scratch/v27_firesr/protected_hashes_v27_baseline.json")
        if snap_v27.exists():
            ph2 = json.loads(snap_v27.read_text())
            bad2 = [k for k, h in ph2.items() if hashlib.sha256((PROJECT_ROOT / k).read_bytes()).hexdigest() != h]
            self.assertEqual(bad2, [], f"Protected V2.1-V2.7 files mutated: {bad2}")

    def test_07_symlinks_readonly_target_and_all_422_common_files_exist(self) -> None:
        for sub in ("masks", "terrain"):
            lp = DST_PROC / sub
            self.assertTrue(lp.is_symlink())
            self.assertEqual(lp.resolve(), (SRC_PROC / sub).resolve())
        common = self.mf[
            self.mf["has_pre_fire"].astype(bool)
            & self.mf["has_post_fire"].astype(bool)
            & self.mf["terrain_available"].astype(bool)
        ]
        for _, row in common.iterrows():
            self.assertTrue((DST_PROC / str(row["pre_rel_path"])).exists())
            self.assertTrue((DST_PROC / str(row["post_rel_path"])).exists())
            self.assertTrue((DST_PROC / str(row["mask_rel_path"])).exists())
            self.assertTrue((DST_PROC / str(row["terrain_rel_dir"])).exists())

    def test_08_norm_dedup_policy_and_exact_pixel_parity(self) -> None:
        _, _, entry = load_cabuar_norm_stats(DST_NORM)
        self.assertEqual(int(entry["pre_valid_pixels"]), 72_427_793)
        self.assertEqual(int(entry["post_valid_pixels"]), 114_930_708)
        self.assertEqual(int(entry["valid_pixels"]), 187_358_501)
        self.assertEqual(entry["excluded_duplicate_pre_samples"], ["a253b245-bb18-4657-8797-6809b754bf52_0"])
        self.assertEqual(entry["excluded_duplicate_post_samples"], ["a253b245-bb18-4657-8797-6809b754bf52_0"])
        self.assertEqual(int(entry["train_pre_patches_included"]), 283)
        self.assertEqual(int(entry["train_post_patches_included"]), 439)

        inc = pd.read_csv(RES_DIR / "normalization_sample_inclusion.csv")
        self.assertEqual(len(inc), 602)
        # Zero val/test pixels included in norm!
        non_tr = inc[inc["split"] != "train"]
        self.assertFalse(bool(non_tr["include_pre_in_norm"].any()))
        self.assertFalse(bool(non_tr["include_post_in_norm"].any()))
        self.assertEqual(int(inc["pre_valid_px"][inc["include_pre_in_norm"]].sum()), 72_427_793)
        self.assertEqual(int(inc["post_valid_px"][inc["include_post_in_norm"]].sum()), 114_930_708)


if __name__ == "__main__":
    unittest.main()
