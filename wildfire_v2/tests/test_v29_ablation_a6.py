"""Unit tests for PyroTerra V2.9 Ablation A6: SiameseCapacityMatchedUNet."""

from __future__ import annotations

import inspect
import sys
import tempfile
import unittest
from pathlib import Path

import torch
import torch.nn as nn

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from wildfire_v2.models.ablations.siamese_capacity_matched import (
    DEFAULT_A6_STAGE_CHANNELS,
    SiameseCapacityMatchedUNet,
)
from wildfire_v2.models.ablations.siamese_terrain_concat import SiameseTerrainConcatUNet
from wildfire_v2.models.ablations.siamese_terrain_film import SiameseTerrainFiLMUNet
from wildfire_v2.models.ablations.siamese_watershed_context import SiameseWatershedContextUNet
from wildfire_v2.models.common import assert_no_shared_parameters, count_parameters
from wildfire_v2.models.siamese_unet import SiameseUNet
from wildfire_v2.models.wst_mtunet import WSTMTUNet
from wildfire_v2.preprocessing.vector_d4_augmentation import D4_BY_NAME, apply_d4_sample


def _devices():
    devs = ["cpu"]
    if torch.backends.mps.is_available():
        devs.append("mps")
    return devs


class TestV29AblationA6(unittest.TestCase):
    def test_01_architecture_contract_and_no_terrain_or_watershed(self):
        m = SiameseCapacityMatchedUNet()
        cfg = m.get_config()

        # Exactly one shared encoder, no terrain/FiLM/watershed/extra heads
        self.assertTrue(hasattr(m, "shared_encoder"))
        self.assertEqual(len([n for n, _ in m.named_children() if "encoder" in n]), 1)
        self.assertEqual(len(m.skip_fusions), 4)
        self.assertTrue(hasattr(m, "bottleneck_fusion"))
        self.assertEqual(m.fusion_mode, "concat_diff")
        self.assertFalse(hasattr(m, "terrain_encoder"))
        self.assertFalse(hasattr(m, "film_blocks"))
        self.assertFalse(hasattr(m, "terrain_concats"))
        self.assertFalse(hasattr(m, "watershed_pool"))
        self.assertFalse(hasattr(m, "ws_fusions"))
        self.assertFalse(hasattr(m, "tri_fusions"))
        self.assertFalse(hasattr(m, "scar_age_head"))

        # Exact GroupNorm(8) across every stage (matches A1's normalization structure)
        self.assertEqual(cfg["stage_channels"], list(DEFAULT_A6_STAGE_CHANNELS))
        self.assertEqual(cfg["group_norm_groups_per_stage"], [8, 8, 8, 8, 8])
        gn_groups = [mod.num_groups for mod in m.modules() if isinstance(mod, nn.GroupNorm)]
        self.assertTrue(len(gn_groups) > 0 and all(g == 8 for g in gn_groups))

        # Only x_pre and x_post accepted in forward signature
        params = list(inspect.signature(m.forward).parameters.keys())
        self.assertEqual(params, ["x_pre", "x_post"])
        for k in ("uses_terrain", "separate_terrain_encoder", "uses_film", "uses_terrain_concat", "uses_watershed_context", "extra_prediction_heads"):
            self.assertFalse(cfg[k])

    def test_02_parameter_count_in_capacity_matched_range(self):
        m = SiameseCapacityMatchedUNet()
        cnt = count_parameters(m)
        self.assertEqual(cnt["total_params"], cnt["trainable_params"])
        self.assertGreaterEqual(cnt["trainable_params"], 14_000_000)
        self.assertLessEqual(cnt["trainable_params"], 15_000_000)
        self.assertEqual(cnt["trainable_params"], 14_518_513)

    def test_03_exact_structural_equivalence_to_a1_at_width_32(self):
        a1 = SiameseUNet(in_channels_per_branch=9, base_filters=32, norm="group", bottleneck_dropout=0.2, fusion_mode="concat_diff")
        a6_32 = SiameseCapacityMatchedUNet(in_channels_per_branch=9, stage_channels=None, base_filters=32, norm="group", bottleneck_dropout=0.2, fusion_mode="concat_diff")
        self.assertEqual(count_parameters(a1)["trainable_params"], count_parameters(a6_32)["trainable_params"])
        self.assertEqual(list(a1.state_dict().keys()), list(a6_32.state_dict().keys()))
        a6_32.load_state_dict(a1.state_dict())
        a1.eval(); a6_32.eval()
        xp = torch.randn(1, 9, 64, 64)
        xq = torch.randn(1, 9, 64, 64)
        with torch.no_grad():
            diff_logits = float((a1(xp, xq)["burn_logits"] - a6_32(xp, xq)["burn_logits"]).abs().max().item())
            diff_probs = float((a1(xp, xq)["burn_probs"] - a6_32(xp, xq)["burn_probs"]).abs().max().item())
        self.assertEqual(diff_logits, 0.0)
        self.assertEqual(diff_probs, 0.0)

    def test_04_shared_weight_encoder_and_concat_diff_behavior(self):
        m = SiameseCapacityMatchedUNet(stage_channels=(16, 32, 64, 128, 256))
        m.eval()
        calls = []
        hook = m.shared_encoder.register_forward_hook(lambda _mod, inp, _out: calls.append(inp[0].shape))
        xp = torch.randn(2, 9, 64, 64)
        xq = torch.randn(2, 9, 64, 64)
        with torch.no_grad():
            out_diff = m(xp, xq)
            self.assertEqual(len(calls), 2)
            out_swap = m(xq, xp)
        hook.remove()
        self.assertEqual(len(calls), 4)
        # Signed concat_diff is NOT symmetric under swapping (pre, post)
        self.assertGreater(float((out_diff["burn_logits"] - out_swap["burn_logits"]).abs().max().item()), 1e-5)

        # Verify shared_encoder receives gradients from both pre and post paths
        m.train()
        m.zero_grad()
        m(xp, xq)["burn_logits"].pow(2).mean().backward()
        enc_grad_1 = m.shared_encoder.enc1.block[0].weight.grad.clone()
        m.zero_grad()
        m(xp, xp)["burn_logits"].pow(2).mean().backward()
        enc_grad_same = m.shared_encoder.enc1.block[0].weight.grad.clone()
        self.assertGreater(float((enc_grad_1 - enc_grad_same).abs().max().item()), 0.0)

    def test_05_output_shapes_cpu_and_mps_forward_backward_finite_grads(self):
        for dev in _devices():
            m = SiameseCapacityMatchedUNet().to(dev)
            xp = torch.randn(2, 9, 65, 63, device=dev)  # odd spatial dims
            xq = torch.randn(2, 9, 65, 63, device=dev)
            out = m(xp, xq)
            self.assertEqual(tuple(out["burn_logits"].shape), (2, 1, 65, 63))
            self.assertEqual(tuple(out["burn_probs"].shape), (2, 1, 65, 63))
            self.assertTrue(torch.all(torch.isfinite(out["burn_logits"])))
            self.assertTrue(torch.all((out["burn_probs"] >= 0.0) & (out["burn_probs"] <= 1.0)))

            m.zero_grad(set_to_none=True)
            out["burn_logits"].pow(2).mean().backward()
            tot = sum(1 for _ in m.parameters())
            nz = sum(1 for p in m.parameters() if p.grad is not None and float(p.grad.abs().max().item()) > 0.0)
            self.assertEqual(nz, tot, f"Expected all {tot} params to receive nonzero grads on {dev}, got {nz}")
            self.assertTrue(all(torch.all(torch.isfinite(p.grad)) for p in m.parameters() if p.grad is not None))

    def test_06_checkpoint_save_and_reload_parity(self):
        m = SiameseCapacityMatchedUNet()
        m.eval()
        xp = torch.randn(1, 9, 64, 64)
        xq = torch.randn(1, 9, 64, 64)
        with torch.no_grad():
            ref = m(xp, xq)["burn_probs"]

        with tempfile.TemporaryDirectory() as td:
            ckpt_path = Path(td) / "a6_test.pt"
            torch.save({"model_config": m.get_config(), "model_state_dict": m.state_dict()}, ckpt_path)
            ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
            cfg = ck["model_config"]
            m2 = SiameseCapacityMatchedUNet(
                in_channels_per_branch=int(cfg["in_channels_per_branch"]),
                stage_channels=cfg["stage_channels"],
                base_filters=None,
                norm=str(cfg["norm"]),
                bottleneck_dropout=float(cfg["bottleneck_dropout"]),
                fusion_mode=str(cfg["fusion_mode"]),
            )
            m2.load_state_dict(ck["model_state_dict"])
            m2.eval()
            with torch.no_grad():
                rel = m2(xp, xq)["burn_probs"]
            self.assertEqual(float((ref - rel).abs().max().item()), 0.0)

    def test_07_train_only_d4_augmentation_refuses_val(self):
        sample = {
            "x_pre": torch.randn(9, 32, 32),
            "x_post": torch.randn(9, 32, 32),
            "mask": torch.zeros(1, 32, 32),
            "valid_mask": torch.ones(32, 32, dtype=torch.bool),
        }
        aug = apply_d4_sample(sample, D4_BY_NAME["R90"], split="train")
        self.assertEqual(tuple(aug["x_pre"].shape), (9, 32, 32))
        self.assertEqual(tuple(aug["x_post"].shape), (9, 32, 32))
        with self.assertRaises(ValueError):
            apply_d4_sample(sample, D4_BY_NAME["R90"], split="val")

    def test_08_runner_never_loads_test_split(self):
        import wildfire_v2.training.v29_ablation_a6_runner as runner
        src = inspect.getsource(runner)
        self.assertNotIn('"test"', src)
        self.assertNotIn("'test'", src)

    def test_09_independent_from_A1_to_A5(self):
        assert_no_shared_parameters(
            SiameseUNet(base_filters=16),
            SiameseTerrainConcatUNet(base_filters=16),
            SiameseTerrainFiLMUNet(base_filters=16),
            SiameseWatershedContextUNet(base_filters=16),
            WSTMTUNet(base_filters=16),
            SiameseCapacityMatchedUNet(stage_channels=(16, 32, 64, 128, 256)),
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
