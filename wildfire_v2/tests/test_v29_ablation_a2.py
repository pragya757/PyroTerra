"""Unit tests for PyroTerra V2.9 Ablation A2: SiameseTerrainConcatUNet."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from wildfire_v2.models.ablations import SiameseTerrainConcatUNet
from wildfire_v2.models.common import assert_no_shared_parameters
from wildfire_v2.models.siamese_unet import SiameseUNet
from wildfire_v2.models.wst_mtunet import WSTMTUNet


def _devices():
    devs = ["cpu"]
    if torch.backends.mps.is_available():
        devs.append("mps")
    return devs


class TestV29AblationA2(unittest.TestCase):
    def test_01_architecture_contract_and_no_extra_modules(self):
        m = SiameseTerrainConcatUNet(base_filters=32)
        self.assertTrue(hasattr(m, "shared_encoder"))
        self.assertEqual(len([n for n, _ in m.named_children() if "encoder" in n]), 1)
        self.assertFalse(hasattr(m, "terrain_encoder"))
        self.assertFalse(hasattr(m, "film_blocks"))
        self.assertFalse(hasattr(m, "watershed_pool"))
        self.assertFalse(hasattr(m, "tri_fusions"))
        self.assertEqual(len(m.temp_fusions), 5)
        self.assertEqual(len(m.terrain_concats), 5)

    def test_02_shapes_finite_and_terrain_gradients(self):
        for dev in _devices():
            m = SiameseTerrainConcatUNet(base_filters=16).to(dev)
            x_pre = torch.randn(2, 9, 65, 63, device=dev)
            x_post = torch.randn(2, 9, 65, 63, device=dev)
            x_ter = torch.randn(2, 5, 65, 63, device=dev, requires_grad=True)

            out = m(x_pre, x_post, x_ter)
            self.assertEqual(tuple(out["burn_probs"].shape), (2, 1, 65, 63))
            self.assertTrue(torch.all(torch.isfinite(out["burn_logits"])))
            self.assertTrue(torch.all((out["burn_probs"] >= 0.0) & (out["burn_probs"] <= 1.0)))

            loss = out["burn_logits"].pow(2).mean()
            loss.backward()
            self.assertIsNotNone(x_ter.grad)
            self.assertGreater(float(x_ter.grad.abs().max().item()), 0.0)
            grads = [p.grad for p in m.parameters() if p.grad is not None]
            self.assertEqual(len(grads), sum(1 for _ in m.parameters()))
            self.assertTrue(all(torch.all(torch.isfinite(g)) for g in grads))

    def test_03_terrain_input_changes_prediction(self):
        m = SiameseTerrainConcatUNet(base_filters=16)
        m.eval()
        xp = torch.randn(1, 9, 64, 64)
        xq = torch.randn(1, 9, 64, 64)
        t1 = torch.zeros(1, 5, 64, 64)
        t2 = torch.ones(1, 5, 64, 64)
        with torch.no_grad():
            d = float((m(xp, xq, t1)["burn_probs"] - m(xp, xq, t2)["burn_probs"]).abs().max().item())
        self.assertGreater(d, 0.0)

    def test_04_rejects_mismatched_shapes(self):
        m = SiameseTerrainConcatUNet(base_filters=16)
        xp = torch.randn(2, 9, 64, 64)
        xq = torch.randn(2, 9, 64, 64)
        with self.assertRaises(ValueError):
            m(xp, xq, torch.randn(2, 4, 64, 64))
        with self.assertRaises(ValueError):
            m(xp, xq, torch.randn(2, 5, 32, 32))

    def test_05_independent_from_A1_and_A5(self):
        a1 = SiameseUNet(base_filters=16)
        a2 = SiameseTerrainConcatUNet(base_filters=16)
        a5 = WSTMTUNet(base_filters=16)
        assert_no_shared_parameters(a1, a2, a5)


if __name__ == "__main__":
    unittest.main(verbosity=2)
