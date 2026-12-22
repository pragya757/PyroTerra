"""Unit tests for V2.4 WST-MTUNet (wildfire_v2/models/wst_mtunet/model.py)."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from wildfire_v2.models.common import assert_no_shared_parameters
from wildfire_v2.models.mtu_net import MTUNet
from wildfire_v2.models.siamese_unet import SiameseUNet
from wildfire_v2.models.wst_mtunet import WSTMTUNet, WatershedContextModule


def _devices():
    devs = ["cpu"]
    if torch.backends.mps.is_available():
        devs.append("mps")
    return devs


def _make_watershed_ids(bsz: int, h: int, w: int, device: str = "cpu"):
    ids = torch.zeros((bsz, h, w), dtype=torch.int64, device=device)
    vm = torch.zeros((bsz, h, w), dtype=torch.uint8, device=device)
    # Realistic 10-digit HydroBASINS Level 12 integer IDs
    ids[:, : h // 2, : w // 2] = 2120589687
    ids[:, : h // 2, w // 2 :] = 2120612340
    ids[:, h // 2 :, : w // 2] = 2120999001
    vm[:, : h // 2, :] = 1
    vm[:, h // 2 :, : w // 2] = 1
    return ids, vm


class TestV24WSTMTUNet(unittest.TestCase):
    def test_01_film_identity_init_and_float_id_rejection(self):
        m = WSTMTUNet(base_filters=16)
        x_pre = torch.randn(2, 9, 64, 64)
        x_post = torch.randn(2, 9, 64, 64)
        x_ter = torch.randn(2, 5, 64, 64)
        ids, vm = _make_watershed_ids(2, 64, 64)

        out = m(x_pre, x_post, x_ter, ids, vm, return_diagnostics=True)
        # FiLM must start at EXACT identity: gamma=1.0, beta=0.0 across all 5 levels
        self.assertTrue(torch.allclose(out["film_gamma_means"], torch.ones(5), atol=1e-6))
        self.assertTrue(torch.allclose(out["film_beta_means"], torch.zeros(5), atol=1e-6))

        # Must reject float watershed IDs (never treat IDs as continuous floats!)
        with self.assertRaises(ValueError):
            m(x_pre, x_post, x_ter, ids.float(), vm)

    def test_02_watershed_pooling_exactness_and_empty_fallback(self):
        pool = WatershedContextModule()
        feat = torch.zeros((2, 2, 4, 4), dtype=torch.float32)
        feat[0, 0, :2, :2] = torch.tensor([[1.0, 3.0], [5.0, 7.0]])  # mean = 4.0
        feat[0, 1, :2, :2] = torch.tensor([[2.0, 2.0], [6.0, 6.0]])  # mean = 4.0
        feat[0, :, 2:, :] = 100.0  # invalid watershed -> must stay 0.0 in ctx!
        ids = torch.zeros((2, 4, 4), dtype=torch.int64)
        vm = torch.zeros((2, 4, 4), dtype=torch.uint8)
        ids[0, :2, :2] = 2120002420
        vm[0, :2, :2] = 1
        # Sample 1 has EMPTY watershed mask -> must return all zeros with ZERO NaNs!
        ctx = pool(feat, ids, vm)
        self.assertTrue(torch.allclose(ctx[0, :, :2, :2], torch.full((2, 2, 2), 4.0)))
        self.assertTrue(torch.all(ctx[0, :, 2:, :] == 0.0))
        self.assertTrue(torch.all(ctx[1] == 0.0))
        self.assertTrue(torch.all(torch.isfinite(ctx)))

    def test_03_empty_and_partial_watershed_end_to_end_backward(self):
        for dev in _devices():
            for bf in (16, 24, 32):
                m = WSTMTUNet(base_filters=bf).to(dev)
                x_pre = torch.randn(2, 9, 65, 63, device=dev)  # odd spatial dims!
                x_post = torch.randn(2, 9, 65, 63, device=dev)
                x_ter = torch.randn(2, 5, 65, 63, device=dev)
                # Mix: sample 0 valid basins, sample 1 EMPTY watershed mask!
                ids, vm = _make_watershed_ids(2, 65, 63, device=dev)
                ids[1].zero_()
                vm[1].zero_()

                out = m(x_pre, x_post, x_ter, ids, vm)
                self.assertEqual(tuple(out["burn_probs"].shape), (2, 1, 65, 63))
                self.assertTrue(torch.all((out["burn_probs"] >= 0.0) & (out["burn_probs"] <= 1.0)))
                self.assertTrue(torch.all(torch.isfinite(out["burn_logits"])))

                loss = out["burn_logits"].pow(2).mean()
                loss.backward()
                grads = [p.grad for p in m.parameters() if p.grad is not None]
                self.assertGreater(len(grads), 0)
                self.assertTrue(all(torch.all(torch.isfinite(g)) for g in grads))

                # Also test ALL-empty batch
                m.zero_grad()
                out_e = m(x_pre, x_post, x_ter, torch.zeros_like(ids), torch.zeros_like(vm))
                self.assertTrue(torch.all(torch.isfinite(out_e["burn_logits"])))
                out_e["burn_logits"].mean().backward()
                self.assertTrue(
                    all(torch.all(torch.isfinite(p.grad)) for p in m.parameters() if p.grad is not None)
                )

    def test_04_independent_across_all_three_architectures(self):
        mtu = MTUNet(dataset_mode="floga", base_filters=16)
        sia = SiameseUNet(base_filters=16)
        wst = WSTMTUNet(base_filters=16)
        assert_no_shared_parameters(mtu, sia, wst)


if __name__ == "__main__":
    unittest.main(verbosity=2)
