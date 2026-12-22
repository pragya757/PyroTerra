"""Unit tests for V2.4 MTU-Net (wildfire_v2/models/mtu_net/model.py)."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from wildfire_v2.models.common import assert_no_shared_parameters, count_parameters
from wildfire_v2.models.mtu_net import MTUNet


def _devices():
    devs = ["cpu"]
    if torch.backends.mps.is_available():
        devs.append("mps")
    return devs


class TestV24MTUNet(unittest.TestCase):
    def test_01_floga_18ch_burn_only_and_guards(self):
        # Must forbid scar-age head on FLOGA
        with self.assertRaises(ValueError):
            MTUNet(dataset_mode="floga", enable_scar_age=True)
        # Must forbid dummy dual decoder when scar-age disabled
        with self.assertRaises(ValueError):
            MTUNet(dataset_mode="floga", decoder_mode="dual")

        m = MTUNet(dataset_mode="floga", base_filters=32)
        x = torch.randn(2, 18, 256, 256)
        out = m(x)
        self.assertEqual(set(out.keys()), {"burn_logits", "burn_probs"})
        self.assertEqual(tuple(out["burn_logits"].shape), (2, 1, 256, 256))
        self.assertTrue(torch.all((out["burn_probs"] >= 0.0) & (out["burn_probs"] <= 1.0)))
        self.assertTrue(torch.all(torch.isfinite(out["burn_logits"])))
        # Reject wrong channel count
        with self.assertRaises(ValueError):
            m(torch.randn(2, 9, 64, 64))

    def test_02_burn2scar_9ch_shared_and_dual_decoders(self):
        for dec_mode in ("shared", "dual"):
            m = MTUNet(dataset_mode="burn2scar", base_filters=16, decoder_mode=dec_mode)
            x = torch.randn(2, 9, 128, 128)
            out = m(x)
            self.assertEqual(set(out.keys()), {"burn_logits", "burn_probs", "scar_age_logits", "scar_age_probs"})
            self.assertEqual(tuple(out["burn_probs"].shape), (2, 1, 128, 128))
            self.assertEqual(tuple(out["scar_age_probs"].shape), (2, 4, 128, 128))
            # Softmax sums to 1.0 across the 4 scar-age classes
            sums = out["scar_age_probs"].sum(dim=1)
            self.assertTrue(torch.allclose(sums, torch.ones_like(sums), atol=1e-5))

        # Dual decoder must have strictly more parameters than shared decoder
        p_shared = count_parameters(MTUNet("burn2scar", base_filters=16, decoder_mode="shared"))["total_params"]
        p_dual = count_parameters(MTUNet("burn2scar", base_filters=16, decoder_mode="dual"))["total_params"]
        self.assertGreater(p_dual, p_shared)

    def test_03_base_filters_odd_sizes_and_backward_on_devices(self):
        for dev in _devices():
            for bf in (16, 24, 32):
                m = MTUNet(dataset_mode="floga", base_filters=bf).to(dev)
                x = torch.randn(2, 18, 65, 63, device=dev)  # odd spatial dims!
                out = m(x)
                self.assertEqual(tuple(out["burn_logits"].shape), (2, 1, 65, 63))
                self.assertTrue(torch.all(torch.isfinite(out["burn_logits"])))
                loss = out["burn_logits"].pow(2).mean()
                loss.backward()
                grads = [p.grad for p in m.parameters() if p.grad is not None]
                self.assertGreater(len(grads), 0)
                self.assertTrue(all(torch.all(torch.isfinite(g)) for g in grads))

    def test_04_independent_instances_no_shared_params(self):
        m1 = MTUNet("floga", base_filters=16)
        m2 = MTUNet("floga", base_filters=16)
        assert_no_shared_parameters(m1, m2)


if __name__ == "__main__":
    unittest.main(verbosity=2)
