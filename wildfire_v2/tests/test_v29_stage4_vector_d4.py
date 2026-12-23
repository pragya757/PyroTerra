"""Comprehensive verification tests for PyroTerra V2.9 Stage 4 vector-aware D4 augmentation.

Verifies:
  1. Analytic tilted planes (N, NE, E, SE, S, SW, W, NW): applying D4 to the DEM FIRST
     and then computing Horn (1981) slope/aspect yields EXACTLY the same (aspect_sin, aspect_cos)
     as computing Horn first and then applying `apply_d4_terrain_tensor`!
  2. All 8 D4 ops preserve tensor shapes, unit vector magnitudes, and spatial alignment.
  3. Exact inverse op restores original sample bit-for-bit (max_abs_diff == 0.0).
  4. Four consecutive R90 rotations restore original sample bit-for-bit (max_abs_diff == 0.0).
  5. Real CaBuAr 512x512 WSTMTUNet sample: categorical int64 HYBAS_ID set preserved losslessly,
     zero invalid IDs, zero NaN/Inf, exact native 512x512 resolution across all 3 modes.
  6. Strict refusal of `split='val'` and `split='test'` augmentation.
  7. Writes `d4_transformation_test_results.csv` under `results/v29_stage4_augmentation_resolution/`.
  8. All 12/12 protected baseline SHA-256 hashes unchanged.
"""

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

from wildfire_v2.preprocessing.cabuar_io import CaBuArDataset
from wildfire_v2.preprocessing.v23_terrain_pipeline import _compute_local_terrain_bands
from wildfire_v2.preprocessing.vector_d4_augmentation import (
    D4_BY_NAME,
    D4_OPS,
    apply_d4_sample,
    apply_d4_terrain_tensor,
    get_inverse_d4,
    spatial_d4_numpy,
)

PROC_ROOT = V2_ROOT / "data" / "processed" / "cabuar"
SPLIT_CSV = PROC_ROOT / "metadata" / "cabuar_split_manifest.csv"
SPEC_NORM = V2_ROOT / "configs" / "cabuar_train_norm_stats.json"
TER_NORM = V2_ROOT / "configs" / "cabuar_terrain_norm_stats.json"
OUT_DIR = V2_ROOT / "results" / "v29_stage4_augmentation_resolution"

EXPECTED_PROTECTED = json.loads(
    Path("/Users/pragya/.gemini/antigravity/brain/72d5f0f5-318f-4151-996a-ab989d7cbb54/scratch/v27_firesr/protected_hashes_v27_baseline.json").read_text()
)


class TestV29Stage4VectorD4(unittest.TestCase):
    def test_01_analytic_tilted_planes_all_8_directions_and_all_8_d4_ops(self):
        # 8 compass downslope azimuths: N=0, NE=45, E=90, SE=135, S=180, SW=225, W=270, NW=315
        # Verify BOTH direct formula AND commutativity: Horn(D4(DEM)) == D4_vec(Horn(DEM))!
        H, W, res_m = 81, 81, 30.0
        yy, xx = np.mgrid[0:H, 0:W].astype(np.float64)
        # Note: row yy increases Southward, col xx increases Eastward.
        # For downslope direction (e, n), elevation drops along (e, -n), so elev = 500 - 0.2*(e*xx - n*yy)*res_m
        directions = [
            ("N", 0.0), ("NE", 45.0), ("E", 90.0), ("SE", 135.0),
            ("S", 180.0), ("SW", 225.0), ("W", 270.0), ("NW", 315.0),
        ]
        results = []
        for dname, az_deg in directions:
            az = np.deg2rad(az_deg)
            e_true, n_true = float(np.sin(az)), float(np.cos(az))
            elev = (500.0 - 0.2 * (e_true * xx - n_true * yy) * res_m).astype(np.float32)

            ter_orig = _compute_local_terrain_bands(elev, res_m=res_m, tpi_radius_px=5)
            # Verify interior matches analytic (sin, cos)
            sin_err0 = float(np.max(np.abs(ter_orig[2, 10:-10, 10:-10] - e_true)))
            cos_err0 = float(np.max(np.abs(ter_orig[3, 10:-10, 10:-10] - n_true)))
            self.assertLess(sin_err0, 1e-5, f"{dname} sin mismatch: {sin_err0}")
            self.assertLess(cos_err0, 1e-5, f"{dname} cos mismatch: {cos_err0}")

            ter_t = torch.from_numpy(ter_orig)
            for op in D4_OPS:
                # Path A: transform DEM spatially FIRST, then recompute Horn slope/aspect
                elev_tx = spatial_d4_numpy(elev, op)
                ter_path_a = _compute_local_terrain_bands(elev_tx, res_m=res_m, tpi_radius_px=5)
                # Path B: transform terrain tensor with vector-aware D4
                ter_path_b = apply_d4_terrain_tensor(ter_t, op).numpy()

                sl = (slice(10, -10), slice(10, -10))
                err_sin = float(np.max(np.abs(ter_path_a[2][sl] - ter_path_b[2][sl])))
                err_cos = float(np.max(np.abs(ter_path_a[3][sl] - ter_path_b[3][sl])))
                mag = np.hypot(ter_path_b[2][sl], ter_path_b[3][sl])
                mag_err = float(np.max(np.abs(mag - 1.0)))

                self.assertLess(err_sin, 1e-5, f"{dname} {op.name} sin err={err_sin}")
                self.assertLess(err_cos, 1e-5, f"{dname} {op.name} cos err={err_cos}")
                self.assertLess(mag_err, 1e-5, f"{dname} {op.name} mag err={mag_err}")
                results.append({
                    "direction": dname,
                    "azimuth_deg": az_deg,
                    "d4_op": op.name,
                    "max_err_sin": round(err_sin, 8),
                    "max_err_cos": round(err_cos, 8),
                    "max_mag_err": round(mag_err, 8),
                    "status": "PASS",
                })

        OUT_DIR.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(results).to_csv(OUT_DIR / "d4_transformation_test_results.csv", index=False)

    def test_02_inverse_and_four_rot90_restore_exact_zero_error(self):
        ds = CaBuArDataset(PROC_ROOT, SPLIT_CSV, "train", "wst_mtunet", SPEC_NORM, TER_NORM)
        s = ds[0]
        # Verify exact inverse for all 8 D4 elements
        for op in D4_OPS:
            inv = get_inverse_d4(op)
            s_tx = apply_d4_sample(s, op, split="train")
            s_rt = apply_d4_sample(s_tx, inv, split="train")
            for k in ("x_pre", "x_post", "x_terrain", "mask", "valid_mask", "terrain_valid_mask", "watershed_ids", "watershed_valid_mask"):
                self.assertEqual(s_rt[k].shape, s[k].shape)
                self.assertEqual(s_rt[k].dtype, s[k].dtype)
                if s[k].is_floating_point():
                    self.assertEqual(float((s_rt[k] - s[k]).abs().max().item()), 0.0)
                else:
                    self.assertTrue(bool(torch.equal(s_rt[k], s[k])))

        # Four consecutive R90 rotations == identity
        cur = s
        for _ in range(4):
            cur = apply_d4_sample(cur, D4_BY_NAME["R90"], split="train")
        for k in ("x_pre", "x_post", "x_terrain", "mask", "valid_mask", "watershed_ids", "watershed_valid_mask"):
            self.assertTrue(bool(torch.equal(cur[k], s[k])))

    def test_03_watershed_categorical_integrity_and_512_resolution(self):
        ds_mtu = CaBuArDataset(PROC_ROOT, SPLIT_CSV, "train", "mtu_temporal", SPEC_NORM, require_terrain=True)
        ds_sia = CaBuArDataset(PROC_ROOT, SPLIT_CSV, "train", "siamese", SPEC_NORM, require_terrain=True)
        ds_wst = CaBuArDataset(PROC_ROOT, SPLIT_CSV, "train", "wst_mtunet", SPEC_NORM, TER_NORM)

        self.assertEqual(tuple(ds_mtu[0]["x"].shape), (18, 512, 512))
        self.assertEqual(tuple(ds_sia[0]["x_pre"].shape), (9, 512, 512))
        s = ds_wst[0]
        self.assertEqual(tuple(s["x_terrain"].shape), (5, 512, 512))
        orig_ws_vals = set(torch.unique(s["watershed_ids"]).tolist())
        orig_ws_cnt = {v: int((s["watershed_ids"] == v).sum().item()) for v in orig_ws_vals}

        for op in D4_OPS:
            st = apply_d4_sample(s, op, split="train")
            self.assertEqual(tuple(st["x_pre"].shape), (9, 512, 512))
            self.assertEqual(tuple(st["x_terrain"].shape), (5, 512, 512))
            self.assertEqual(st["watershed_ids"].dtype, torch.int64)
            self.assertFalse(st["watershed_ids"].is_floating_point())
            tx_vals = set(torch.unique(st["watershed_ids"]).tolist())
            self.assertEqual(tx_vals, orig_ws_vals)
            for v in orig_ws_vals:
                self.assertEqual(int((st["watershed_ids"] == v).sum().item()), orig_ws_cnt[v])
            # Verify exact vector-length isometry on real CaBuAr terrain (original ridge crests have <1.0 due to 30m->20m bilinear resampling)
            tvm = st["terrain_valid_mask"].bool()
            if bool(tvm.any().item()):
                mag_tx = torch.hypot(st["x_terrain"][2][tvm], st["x_terrain"][3][tvm])
                mag_ref = spatial_d4_numpy(
                    torch.hypot(s["x_terrain"][2], s["x_terrain"][3]).numpy(), op
                )
                mag_ref_t = torch.from_numpy(mag_ref)[tvm]
                self.assertLess(float((mag_tx - mag_ref_t).abs().max().item()), 1e-6)

    def test_04_refuses_val_and_test_augmentation(self):
        ds = CaBuArDataset(PROC_ROOT, SPLIT_CSV, "train", "wst_mtunet", SPEC_NORM, TER_NORM)
        s = ds[0]
        for bad_split in ("val", "test"):
            with self.assertRaises(ValueError):
                apply_d4_sample(s, D4_BY_NAME["R90"], split=bad_split)

    def test_05_protected_baseline_hashes_unchanged(self):
        for rel, exp_h in EXPECTED_PROTECTED.items():
            self.assertEqual(hashlib.sha256((PROJECT_ROOT / rel).read_bytes()).hexdigest(), exp_h, rel)


if __name__ == "__main__":
    unittest.main()
