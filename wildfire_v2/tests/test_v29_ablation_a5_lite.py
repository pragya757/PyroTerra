"""Unit tests for PyroTerra V2.9 Ablation A5-Lite (`WSTMTUNetV2`).

Covers all 12 required preflight checks + static no-test-split guard + independence from A1–A6.
"""

from __future__ import annotations

import inspect
import sys
import tempfile
import unittest
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
V2_ROOT = PROJECT_ROOT / "wildfire_v2"
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from wildfire_v2.models.ablations.siamese_capacity_matched import SiameseCapacityMatchedUNet
from wildfire_v2.models.ablations.siamese_terrain_concat import SiameseTerrainConcatUNet
from wildfire_v2.models.ablations.siamese_terrain_film import SiameseTerrainFiLMUNet
from wildfire_v2.models.ablations.siamese_watershed_context import SiameseWatershedContextUNet
from wildfire_v2.models.ablations.wst_mtunet_v2_lite import (
    BoundedTerrainFiLMBlock,
    DEFAULT_FILM_ALPHA,
    DEFAULT_WS_GATE_INIT_LOGIT,
    ResidualGatedWatershedFusion,
    WSTMTUNetV2,
)
from wildfire_v2.models.common import assert_no_shared_parameters, count_parameters
from wildfire_v2.models.siamese_unet import SiameseUNet
from wildfire_v2.models.wst_mtunet import WSTMTUNet
from wildfire_v2.preprocessing.cabuar_io import CaBuArDataset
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


class TestV29AblationA5Lite(unittest.TestCase):
    def test_01_model_construction_and_output_dimensions(self):
        m = WSTMTUNetV2()
        cfg = m.get_config()
        self.assertEqual(cfg["architecture"], "WSTMTUNetV2")
        self.assertEqual(cfg["terrain_base_filters"], 16)
        self.assertEqual(cfg["base_filters"], 32)
        self.assertEqual(cfg["watershed_pools_tensor"], "f_temp")
        self.assertFalse(cfg["hybas_id_normalized"])
        self.assertFalse(cfg["extra_prediction_heads"])
        self.assertFalse(hasattr(m, "tri_fusions"))
        self.assertFalse(hasattr(m, "scar_age_head"))
        self.assertEqual(tuple(m.terrain_encoder.stage_channels), (16, 32, 64, 128))
        self.assertEqual(m.terrain_encoder.bottleneck_channels, 256)
        self.assertEqual(tuple(m.temporal_encoder.stage_channels), (32, 64, 128, 256))
        self.assertEqual(m.temporal_encoder.bottleneck_channels, 512)

        xp = torch.randn(2, 9, 65, 63)  # odd spatial dims
        xq = torch.randn(2, 9, 65, 63)
        xt = torch.randn(2, 5, 65, 63)
        wi, wv = _make_ws(2, 65, 63)
        out = m(xp, xq, xt, wi, wv, return_diagnostics=True)
        self.assertEqual(tuple(out["burn_logits"].shape), (2, 1, 65, 63))
        self.assertEqual(tuple(out["burn_probs"].shape), (2, 1, 65, 63))
        self.assertEqual(tuple(out["ws_gates"].shape), (5,))
        self.assertTrue(torch.all((out["burn_probs"] >= 0.0) & (out["burn_probs"] <= 1.0)))

    def test_02_cpu_and_mps_forward_backward_finite_grads(self):
        for dev in _devices():
            m = WSTMTUNetV2().to(dev)
            xp = torch.randn(2, 9, 64, 64, device=dev)
            xq = torch.randn(2, 9, 64, 64, device=dev)
            xt = torch.randn(2, 5, 64, 64, device=dev)
            wi, wv = _make_ws(2, 64, 64, device=dev)

            # Step 0: FiLM identity-init means terrain_encoder receives grads starting on step 1
            opt = torch.optim.AdamW(m.parameters(), lr=1e-3)
            for step in range(2):
                opt.zero_grad(set_to_none=True)
                out = m(xp, xq, xt, wi, wv)
                self.assertTrue(torch.all(torch.isfinite(out["burn_logits"])))
                self.assertTrue(torch.all(torch.isfinite(out["burn_probs"])))
                loss = out["burn_logits"].pow(2).mean()
                loss.backward()
                for name, p in m.named_parameters():
                    if p.grad is not None:
                        self.assertTrue(torch.all(torch.isfinite(p.grad)), f"Non-finite grad for {name} on {dev} step {step}")
                if step == 0:
                    # Watershed gate & ws_proj MUST already receive nonzero grads on step 0!
                    for l_idx, wf in enumerate(m.ws_fusions):
                        self.assertGreater(float(wf.ws_gate_logit.grad.abs().item()), 0.0, f"Zero gate grad L{l_idx} on {dev}")
                        self.assertGreater(float(wf.ws_proj[0].weight.grad.abs().max().item()), 0.0, f"Zero ws_proj grad L{l_idx} on {dev}")
                else:
                    # By step 1, ALL parameters (including compact terrain encoder) must have nonzero grads
                    tot = sum(1 for _ in m.parameters())
                    nz = sum(1 for p in m.parameters() if p.grad is not None and float(p.grad.abs().max().item()) > 0.0)
                    self.assertEqual(nz, tot, f"Expected all {tot} params nonzero grads on {dev} step 1, got {nz}")
                opt.step()

    def test_03_bounded_film_gamma_and_beta_strictly_clamped(self):
        block = BoundedTerrainFiLMBlock(temp_channels=32, terrain_channels=16, alpha=DEFAULT_FILM_ALPHA)
        with torch.no_grad():
            # Force extreme weights to try pushing tanh to saturation
            block.film_proj.weight.fill_(100.0)
            block.film_proj.bias.copy_(torch.cat([torch.full((32,), 1000.0), torch.full((32,), -1000.0)]))
        f_temp = torch.randn(2, 32, 16, 16)
        f_ter = torch.randn(2, 16, 16, 16)
        _, gamma, beta = block(f_temp, f_ter)
        self.assertGreaterEqual(float(gamma.min().item()), 0.5 - 1e-6)
        self.assertLessEqual(float(gamma.max().item()), 1.5 + 1e-6)
        self.assertGreaterEqual(float(beta.min().item()), -0.5 - 1e-6)
        self.assertLessEqual(float(beta.max().item()), 0.5 + 1e-6)

    def test_04_film_identity_initialization_exact(self):
        block = BoundedTerrainFiLMBlock(temp_channels=32, terrain_channels=16, alpha=0.5)
        f_temp = torch.randn(2, 32, 16, 16)
        f_ter = torch.randn(2, 16, 16, 16) * 5.0
        f_film, gamma, beta = block(f_temp, f_ter)
        self.assertTrue(torch.equal(gamma, torch.ones_like(gamma)))
        self.assertTrue(torch.equal(beta, torch.zeros_like(beta)))
        self.assertTrue(torch.equal(f_film, f_temp))

    def test_05_watershed_pools_f_temp_not_f_film(self):
        m = WSTMTUNetV2()
        m.eval()
        # Perturb FiLM weights heavily so f_film != f_temp
        with torch.no_grad():
            for fb in m.film_blocks:
                fb.film_proj.weight.normal_(0.0, 2.0)
                fb.film_proj.bias.normal_(0.0, 1.0)
        captured_temp, captured_ws_in = [], []
        h1 = m.temp_fusions[0].register_forward_hook(lambda _mod, _inp, out: captured_temp.append(out.detach()))
        h2 = m.watershed_pool.register_forward_hook(lambda _mod, inp, _out: captured_ws_in.append(inp[0].detach()))
        xp = torch.randn(1, 9, 32, 32)
        xq = torch.randn(1, 9, 32, 32)
        xt = torch.randn(1, 5, 32, 32)
        wi, wv = _make_ws(1, 32, 32)
        with torch.no_grad():
            m(xp, xq, xt, wi, wv)
        h1.remove(); h2.remove()
        self.assertEqual(len(captured_temp), 1)
        self.assertEqual(len(captured_ws_in), 5)
        self.assertTrue(torch.equal(captured_temp[0], captured_ws_in[0]))

    def test_06_watershed_integer_id_validation(self):
        m = WSTMTUNetV2()
        xp = torch.randn(1, 9, 32, 32)
        xq = torch.randn(1, 9, 32, 32)
        xt = torch.randn(1, 5, 32, 32)
        wi, wv = _make_ws(1, 32, 32)
        with self.assertRaises(ValueError):
            m(xp, xq, xt, wi.float(), wv)
        with self.assertRaises(ValueError):
            m(xp, xq, xt, wi.double(), wv)

    def test_07_empty_watershed_and_invalid_mask_handling(self):
        m = WSTMTUNetV2()
        m.eval()
        # Zero-context maps strictly to zero inside ResidualGatedWatershedFusion
        rg = ResidualGatedWatershedFusion(channels=32, norm="group", gate_init_logit=DEFAULT_WS_GATE_INIT_LOGIT)
        rg.eval()
        ff = torch.randn(2, 32, 16, 16)
        fused, g = rg(ff, torch.zeros_like(ff))
        self.assertAlmostEqual(float(g.item()), float(torch.sigmoid(torch.tensor(DEFAULT_WS_GATE_INIT_LOGIT)).item()), places=6)
        self.assertTrue(torch.allclose(fused, ff, atol=1e-7))

        xp = torch.randn(2, 9, 32, 32)
        xq = torch.randn(2, 9, 32, 32)
        xt = torch.randn(2, 5, 32, 32)
        out = m(xp, xq, xt, torch.zeros((2, 32, 32), dtype=torch.int64), torch.zeros((2, 32, 32), dtype=torch.uint8))
        self.assertTrue(torch.all(torch.isfinite(out["burn_logits"])))
        out["burn_logits"].mean().backward()
        self.assertTrue(all(torch.all(torch.isfinite(p.grad)) for p in m.parameters() if p.grad is not None))

    def test_08_watershed_gate_init_and_sensitivity(self):
        m = WSTMTUNetV2()
        expected_g = float(torch.sigmoid(torch.tensor(DEFAULT_WS_GATE_INIT_LOGIT)).item())
        self.assertAlmostEqual(expected_g, 0.09975049, places=5)
        for wf in m.ws_fusions:
            self.assertAlmostEqual(float(wf.gate_value.item()), expected_g, places=6)

        m.eval()
        xp = torch.randn(1, 9, 32, 32)
        xq = torch.randn(1, 9, 32, 32)
        xt = torch.randn(1, 5, 32, 32)
        wi1, wv1 = _make_ws(1, 32, 32)
        wi2 = torch.full((1, 32, 32), 7120546040, dtype=torch.int64)
        wv2 = torch.ones((1, 32, 32), dtype=torch.uint8)
        with torch.no_grad():
            d = float((m(xp, xq, xt, wi1, wv1)["burn_probs"] - m(xp, xq, xt, wi2, wv2)["burn_probs"]).abs().max().item())
        self.assertGreater(d, 0.0)

    def test_09_dimension_mismatch_guards(self):
        m = WSTMTUNetV2()
        xp = torch.randn(2, 9, 32, 32)
        xq = torch.randn(2, 9, 32, 32)
        xt = torch.randn(2, 5, 32, 32)
        wi, wv = _make_ws(2, 32, 32)
        with self.assertRaises(ValueError):
            m(xp, xq[:, :, :16, :], xt, wi, wv)
        with self.assertRaises(ValueError):
            m(xp, xq, xt[:, :4, :, :], wi, wv)
        with self.assertRaises(ValueError):
            m(xp, xq, xt[:, :, :16, :], wi, wv)

    def test_10_parameter_count_reduced_vs_a5(self):
        a5_lite = WSTMTUNetV2()
        a5 = WSTMTUNet(base_filters=32)
        c_lite = count_parameters(a5_lite)
        c_a5 = count_parameters(a5)
        self.assertEqual(c_lite["total_params"], c_lite["trainable_params"])
        self.assertLess(c_lite["trainable_params"], c_a5["trainable_params"])
        # Confirm compact terrain encoder saved > 3M params alone
        t_lite = count_parameters(a5_lite.terrain_encoder)["trainable_params"]
        t_a5 = count_parameters(a5.terrain_encoder)["trainable_params"]
        self.assertGreater(t_a5 - t_lite, 3_500_000)

    def test_11_cabuar_val_adapter_and_d4_compatibility(self):
        proc = V2_ROOT / "data" / "processed" / "cabuar_harmonized_v1"
        split_csv = proc / "metadata" / "cabuar_split_manifest.csv"
        spec_norm = V2_ROOT / "configs" / "cabuar_harmonized_v1_norm_stats.json"
        ter_norm = V2_ROOT / "configs" / "cabuar_terrain_norm_stats.json"
        ds_va = CaBuArDataset(proc, split_csv, "val", "wst_mtunet", spec_norm, ter_norm, require_terrain=True, scale_aspect_trig=False)
        self.assertEqual(len(ds_va), 63)
        s = ds_va[0]
        self.assertEqual(s["watershed_ids"].dtype, torch.int64)
        self.assertEqual(s["watershed_valid_mask"].dtype, torch.uint8)
        m = WSTMTUNetV2()
        m.eval()
        with torch.no_grad():
            out = m(
                s["x_pre"][None], s["x_post"][None], s["x_terrain"][None],
                s["watershed_ids"][None], s["watershed_valid_mask"][None],
                return_diagnostics=True,
            )
        self.assertEqual(tuple(out["burn_probs"].shape), (1, 1, 512, 512))
        self.assertTrue(torch.all(torch.isfinite(out["burn_probs"])))

        # Train-only D4 preserves int64 watershed_ids and refuses val
        aug = apply_d4_sample(s, D4_BY_NAME["R90"], split="train")
        self.assertEqual(aug["watershed_ids"].dtype, torch.int64)
        with self.assertRaises(ValueError):
            apply_d4_sample(s, D4_BY_NAME["R90"], split="val")

    def test_12_checkpoint_reload_parity_no_test_access_and_independence(self):
        m = WSTMTUNetV2()
        m.eval()
        xp = torch.randn(1, 9, 32, 32)
        xq = torch.randn(1, 9, 32, 32)
        xt = torch.randn(1, 5, 32, 32)
        wi, wv = _make_ws(1, 32, 32)
        with torch.no_grad():
            ref = m(xp, xq, xt, wi, wv)["burn_probs"]
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "a5_lite.pt"
            torch.save({"model_config": m.get_config(), "model_state_dict": m.state_dict()}, p)
            ck = torch.load(p, map_location="cpu", weights_only=False)
            cfg = ck["model_config"]
            m2 = WSTMTUNetV2(
                in_channels_per_branch=int(cfg["in_channels_per_branch"]),
                terrain_channels=int(cfg["terrain_channels"]),
                base_filters=int(cfg["base_filters"]),
                terrain_base_filters=int(cfg["terrain_base_filters"]),
                norm=str(cfg["norm"]),
                bottleneck_dropout=float(cfg["bottleneck_dropout"]),
                film_alpha=float(cfg["film_alpha"]),
                ws_gate_init_logit=float(cfg["ws_gate_init_logit"]),
            )
            m2.load_state_dict(ck["model_state_dict"])
            m2.eval()
            with torch.no_grad():
                self.assertEqual(float((ref - m2(xp, xq, xt, wi, wv)["burn_probs"]).abs().max().item()), 0.0)

        import wildfire_v2.training.v29_ablation_a5_lite_runner as runner
        src = inspect.getsource(runner)
        self.assertNotIn('"test"', src)
        self.assertNotIn("'test'", src)

        assert_no_shared_parameters(
            SiameseUNet(base_filters=16),
            SiameseTerrainConcatUNet(base_filters=16),
            SiameseTerrainFiLMUNet(base_filters=16),
            SiameseWatershedContextUNet(base_filters=16),
            WSTMTUNet(base_filters=16),
            SiameseCapacityMatchedUNet(stage_channels=(16, 32, 64, 128, 256)),
            WSTMTUNetV2(base_filters=16, terrain_base_filters=16),
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
