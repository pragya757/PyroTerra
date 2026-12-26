"""Unit tests for PyroTerra V2.9 Ablation A3: SiameseTerrainFiLMUNet (no watershed)."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from wildfire_v2.models.ablations.siamese_terrain_concat import SiameseTerrainConcatUNet
from wildfire_v2.models.ablations.siamese_terrain_film import SiameseTerrainFiLMUNet
from wildfire_v2.models.common import assert_no_shared_parameters
from wildfire_v2.models.siamese_unet import SiameseUNet
from wildfire_v2.models.wst_mtunet import WSTMTUNet


def _devices():
    devs = ["cpu"]
    if torch.backends.mps.is_available():
        devs.append("mps")
    return devs


class TestV29AblationA3(unittest.TestCase):
    def test_01_architecture_contract_and_no_watershed(self):
        m = SiameseTerrainFiLMUNet(base_filters=32)
        self.assertTrue(hasattr(m, "temporal_encoder"))
        self.assertTrue(hasattr(m, "terrain_encoder"))
        self.assertTrue(hasattr(m, "film_blocks"))
        self.assertEqual(len(m.film_blocks), 5)
        self.assertFalse(hasattr(m, "watershed_pool"))
        self.assertFalse(hasattr(m, "tri_fusions"))
        self.assertFalse(hasattr(m, "scar_age_head"))

    def test_02_film_identity_init(self):
        m = SiameseTerrainFiLMUNet(base_filters=16)
        xp = torch.randn(2, 9, 64, 64)
        xq = torch.randn(2, 9, 64, 64)
        xt = torch.randn(2, 5, 64, 64)
        out = m(xp, xq, xt, return_diagnostics=True)
        self.assertTrue(torch.allclose(out["film_gamma_means"], torch.ones(5), atol=1e-6))
        self.assertTrue(torch.allclose(out["film_gamma_stds"], torch.zeros(5), atol=1e-6))
        self.assertTrue(torch.allclose(out["film_beta_means"], torch.zeros(5), atol=1e-6))
        self.assertTrue(torch.allclose(out["film_beta_stds"], torch.zeros(5), atol=1e-6))

    def test_03_cpu_and_mps_two_step_backward_activates_terrain_encoder(self):
        for dev in _devices():
            m = SiameseTerrainFiLMUNet(base_filters=16).to(dev)
            opt = torch.optim.AdamW(m.parameters(), lr=1e-3)
            xp = torch.randn(2, 9, 65, 63, device=dev)
            xq = torch.randn(2, 9, 65, 63, device=dev)
            xt = torch.randn(2, 5, 65, 63, device=dev)
            # Step 0: FiLM is identity (0-init), so film_proj moves off zero
            opt.zero_grad(set_to_none=True)
            out0 = m(xp, xq, xt)
            self.assertEqual(tuple(out0["burn_probs"].shape), (2, 1, 65, 63))
            self.assertTrue(torch.all(torch.isfinite(out0["burn_logits"])))
            out0["burn_logits"].pow(2).mean().backward()
            opt.step()
            # Step 1: EVERY parameter (including terrain_encoder) must have finite nonzero grad!
            opt.zero_grad(set_to_none=True)
            out1 = m(xp, xq, xt)
            out1["burn_logits"].pow(2).mean().backward()
            tot = sum(1 for _ in m.parameters())
            nz = sum(1 for p in m.parameters() if p.grad is not None and float(p.grad.abs().max().item()) > 0.0)
            self.assertEqual(nz, tot, f"Expected all {tot} params to receive nonzero grads on step 1 ({dev}), got {nz}")
            self.assertTrue(all(torch.all(torch.isfinite(p.grad)) for p in m.parameters() if p.grad is not None))

    def test_04_rejects_mismatched_shapes(self):
        m = SiameseTerrainFiLMUNet(base_filters=16)
        xp = torch.randn(2, 9, 64, 64)
        xq = torch.randn(2, 9, 64, 64)
        with self.assertRaises(ValueError):
            m(xp, xq, torch.randn(2, 4, 64, 64))
        with self.assertRaises(ValueError):
            m(xp, xq, torch.randn(2, 5, 32, 32))

    def test_05_independent_from_A1_A2_and_A5(self):
        a1 = SiameseUNet(base_filters=16)
        a2 = SiameseTerrainConcatUNet(base_filters=16)
        a3 = SiameseTerrainFiLMUNet(base_filters=16)
        a5 = WSTMTUNet(base_filters=16)
        assert_no_shared_parameters(a1, a2, a3, a5)


if __name__ == "__main__":
    unittest.main(verbosity=2)
