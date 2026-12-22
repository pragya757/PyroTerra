"""Unit tests for V2.4 Siamese U-Net (wildfire_v2/models/siamese_unet/model.py)."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from wildfire_v2.models.common import assert_no_shared_parameters, count_parameters
from wildfire_v2.models.siamese_unet import ALLOWED_FUSION_MODES, SiameseUNet


def _devices():
    devs = ["cpu"]
    if torch.backends.mps.is_available():
        devs.append("mps")
    return devs


class TestV24SiameseUNet(unittest.TestCase):
    def test_01_strict_shared_encoder_weights(self):
        m = SiameseUNet(in_channels_per_branch=9, base_filters=16, fusion_mode="concat_diff")
        m.eval()
        # Running identical pre and post MUST produce exact identical encoder outputs (zero diff!)
        x = torch.randn(2, 9, 64, 64)
        skips_pre, bot_pre = m.shared_encoder(x)
        skips_post, bot_post = m.shared_encoder(x)
        for fp, fq in zip(skips_pre, skips_post):
            self.assertTrue(torch.equal(fp, fq))
        self.assertTrue(torch.equal(bot_pre, bot_post))

        # Parameter count must contain only ONE encoder (verify no duplicate encoder attribute)
        enc_mods = [name for name, _ in m.named_children() if "encoder" in name]
        self.assertEqual(enc_mods, ["shared_encoder"])

    def test_02_all_fusion_ablations_and_shape_guards(self):
        for fm in ALLOWED_FUSION_MODES:
            m = SiameseUNet(base_filters=16, fusion_mode=fm)
            x_pre = torch.randn(2, 9, 65, 63)  # odd spatial size
            x_post = torch.randn(2, 9, 65, 63)
            out = m(x_pre, x_post)
            self.assertEqual(set(out.keys()), {"burn_logits", "burn_probs"})
            self.assertEqual(tuple(out["burn_probs"].shape), (2, 1, 65, 63))
            self.assertTrue(torch.all((out["burn_probs"] >= 0.0) & (out["burn_probs"] <= 1.0)))
            self.assertTrue(torch.all(torch.isfinite(out["burn_logits"])))

        # Mismatched pre/post shapes must raise
        m = SiameseUNet(base_filters=16)
        with self.assertRaises(ValueError):
            m(torch.randn(2, 9, 64, 64), torch.randn(2, 9, 32, 32))

        # concat_diff must have more fusion params than abs_diff
        p_cd = count_parameters(SiameseUNet(base_filters=16, fusion_mode="concat_diff"))["total_params"]
        p_ad = count_parameters(SiameseUNet(base_filters=16, fusion_mode="abs_diff"))["total_params"]
        self.assertGreater(p_cd, p_ad)

    def test_03_base_filters_and_backward_on_devices(self):
        for dev in _devices():
            for bf in (16, 24, 32):
                m = SiameseUNet(base_filters=bf, fusion_mode="concat_diff").to(dev)
                x_pre = torch.randn(2, 9, 64, 64, device=dev)
                x_post = torch.randn(2, 9, 64, 64, device=dev)
                out = m(x_pre, x_post)
                loss = out["burn_logits"].pow(2).mean()
                loss.backward()
                grads = [p.grad for p in m.parameters() if p.grad is not None]
                self.assertGreater(len(grads), 0)
                self.assertTrue(all(torch.all(torch.isfinite(g)) for g in grads))

    def test_04_independent_instances_no_shared_params(self):
        m1 = SiameseUNet(base_filters=16)
        m2 = SiameseUNet(base_filters=16)
        assert_no_shared_parameters(m1, m2)


if __name__ == "__main__":
    unittest.main(verbosity=2)
