"""Unit tests for PyroTerra V2.9 Ablation A4: SiameseWatershedContextUNet (no terrain)."""

from __future__ import annotations

import inspect
import sys
import unittest
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from wildfire_v2.models.ablations.siamese_terrain_concat import SiameseTerrainConcatUNet
from wildfire_v2.models.ablations.siamese_terrain_film import SiameseTerrainFiLMUNet
from wildfire_v2.models.ablations.siamese_watershed_context import SiameseWatershedContextUNet
from wildfire_v2.models.common import assert_no_shared_parameters
from wildfire_v2.models.siamese_unet import SiameseUNet
from wildfire_v2.models.wst_mtunet import WSTMTUNet, WatershedContextModule
from wildfire_v2.preprocessing.vector_d4_augmentation import D4_BY_NAME, apply_d4_sample


def _devices():
    devs = ["cpu"]
    if torch.backends.mps.is_available():
        devs.append("mps")
    return devs


def _make_ws(bsz: int, h: int, w: int, device: str = "cpu"):
    ids = torch.zeros((bsz, h, w), dtype=torch.int64, device=device)
    vm = torch.zeros((bsz, h, w), dtype=torch.uint8, device=device)
    ids[:, : h // 2, : w // 2] = 7120546040
    ids[:, : h // 2, w // 2 :] = 7120612340
    ids[:, h // 2 :, : w // 2] = 7121077560
    vm[:, : h // 2, :] = 1
    vm[:, h // 2 :, : w // 2] = 1
    return ids, vm


class TestV29AblationA4(unittest.TestCase):
    def test_01_architecture_contract_no_terrain_single_shared_encoder(self):
        m = SiameseWatershedContextUNet(base_filters=32)
        self.assertTrue(hasattr(m, "shared_encoder"))
        self.assertEqual(len([n for n, _ in m.named_children() if "encoder" in n]), 1)
        self.assertTrue(hasattr(m, "watershed_pool"))
        self.assertEqual(len(m.ws_fusions), 5)
        self.assertFalse(hasattr(m, "terrain_encoder"))
        self.assertFalse(hasattr(m, "film_blocks"))
        self.assertFalse(hasattr(m, "terrain_concats"))
        self.assertFalse(hasattr(m, "tri_fusions"))
        self.assertFalse(hasattr(m, "scar_age_head"))
        self.assertFalse(m.get_config()["hybas_id_normalized"])

    def test_02_float_watershed_id_strictly_rejected(self):
        m = SiameseWatershedContextUNet(base_filters=16)
        xp = torch.randn(2, 9, 64, 64)
        xq = torch.randn(2, 9, 64, 64)
        ids, vm = _make_ws(2, 64, 64)
        with self.assertRaises(ValueError):
            m(xp, xq, ids.float(), vm)

    def test_03_watershed_masking_and_empty_region_safety(self):
        pool = WatershedContextModule()
        feat = torch.zeros((2, 2, 4, 4), dtype=torch.float32)
        feat[0, 0, :2, :2] = torch.tensor([[1.0, 3.0], [5.0, 7.0]])  # mean = 4.0
        feat[0, 1, :2, :2] = torch.tensor([[2.0, 2.0], [6.0, 6.0]])  # mean = 4.0
        feat[0, :, 2:, :] = 999.0  # invalid region must stay 0.0 in ctx
        ids = torch.zeros((2, 4, 4), dtype=torch.int64)
        vm = torch.zeros((2, 4, 4), dtype=torch.uint8)
        ids[0, :2, :2] = 7120002420
        vm[0, :2, :2] = 1
        ctx = pool(feat, ids, vm)
        self.assertTrue(torch.allclose(ctx[0, :, :2, :2], torch.full((2, 2, 2), 4.0)))
        self.assertTrue(torch.all(ctx[0, :, 2:, :] == 0.0))
        self.assertTrue(torch.all(ctx[1] == 0.0))
        self.assertTrue(torch.all(torch.isfinite(ctx)))

    def test_04_watershed_context_changes_output_when_basins_change(self):
        m = SiameseWatershedContextUNet(base_filters=16)
        m.eval()
        xp = torch.randn(1, 9, 64, 64)
        xq = torch.randn(1, 9, 64, 64)
        ids1, vm1 = _make_ws(1, 64, 64)
        ids2 = torch.full((1, 64, 64), 7120546040, dtype=torch.int64)
        vm2 = torch.ones((1, 64, 64), dtype=torch.uint8)
        with torch.no_grad():
            d = float((m(xp, xq, ids1, vm1)["burn_probs"] - m(xp, xq, ids2, vm2)["burn_probs"]).abs().max().item())
        self.assertGreater(d, 0.0)

    def test_05_cpu_and_mps_shapes_empty_batch_and_gradients(self):
        for dev in _devices():
            m = SiameseWatershedContextUNet(base_filters=16).to(dev)
            xp = torch.randn(2, 9, 65, 63, device=dev)  # odd dims
            xq = torch.randn(2, 9, 65, 63, device=dev)
            ids, vm = _make_ws(2, 65, 63, device=dev)
            ids[1].zero_()
            vm[1].zero_()  # mixed valid + empty sample

            out = m(xp, xq, ids, vm)
            self.assertEqual(tuple(out["burn_probs"].shape), (2, 1, 65, 63))
            self.assertTrue(torch.all(torch.isfinite(out["burn_logits"])))
            self.assertTrue(torch.all((out["burn_probs"] >= 0.0) & (out["burn_probs"] <= 1.0)))

            out["burn_logits"].pow(2).mean().backward()
            tot = sum(1 for _ in m.parameters())
            nz = sum(1 for p in m.parameters() if p.grad is not None and float(p.grad.abs().max().item()) > 0.0)
            self.assertEqual(nz, tot, f"Expected all {tot} params nonzero grads on {dev}, got {nz}")
            self.assertTrue(all(torch.all(torch.isfinite(p.grad)) for p in m.parameters() if p.grad is not None))

            # All-empty watershed batch
            m.zero_grad()
            out_e = m(xp, xq, torch.zeros_like(ids), torch.zeros_like(vm))
            self.assertTrue(torch.all(torch.isfinite(out_e["burn_logits"])))
            out_e["burn_logits"].mean().backward()
            self.assertTrue(all(torch.all(torch.isfinite(p.grad)) for p in m.parameters() if p.grad is not None))

    def test_06_d4_preserves_int64_ids_and_refuses_val(self):
        ids, vm = _make_ws(1, 32, 32)
        sample = {
            "x_pre": torch.randn(9, 32, 32),
            "x_post": torch.randn(9, 32, 32),
            "watershed_ids": ids[0],
            "watershed_valid_mask": vm[0],
            "mask": torch.zeros(1, 32, 32),
            "valid_mask": torch.ones(32, 32, dtype=torch.bool),
        }
        aug = apply_d4_sample(sample, D4_BY_NAME["R90"], split="train")
        self.assertEqual(aug["watershed_ids"].dtype, torch.int64)
        self.assertEqual(set(sample["watershed_ids"].unique().tolist()), set(aug["watershed_ids"].unique().tolist()))
        with self.assertRaises(ValueError):
            apply_d4_sample(sample, D4_BY_NAME["R90"], split="val")

    def test_07_runner_never_loads_test_split(self):
        import wildfire_v2.training.v29_ablation_a4_runner as runner
        src = inspect.getsource(runner)
        self.assertNotIn('"test"', src)
        self.assertNotIn("'test'", src)

    def test_08_independent_from_A1_A2_A3_A5(self):
        assert_no_shared_parameters(
            SiameseUNet(base_filters=16),
            SiameseTerrainConcatUNet(base_filters=16),
            SiameseTerrainFiLMUNet(base_filters=16),
            SiameseWatershedContextUNet(base_filters=16),
            WSTMTUNet(base_filters=16),
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
