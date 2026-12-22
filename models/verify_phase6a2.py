"""Phase 6A.2 comprehensive non-training verification suite.

Tests EVERY Phase 6A.2 scientific correction on synthetic tensors AND real
Phase 5B DataLoader samples (NO model training, NO optimizer.step(), NO dataset edits).
Saves results/phase6a2_verification.json.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

PROJ = Path("/Users/pragya/Downloads/Papers major/wildfire_project")
sys.path.insert(0, str(PROJ / "models"))

from multi_task_unet import (  # noqa: E402
    MaskedMultiTaskLoss,
    MultiTaskUNet,
    UNSUPPORTED_TASKS,
    build_from_config,
)
from wildfire_datasets import (  # noqa: E402
    BURN2SCAR_IGNORED_CODES,
    EXPECTED_S2_9,
    IGNORE_INDEX,
    NORM_KEY_BURN2SCAR,
    NORM_KEY_FLOGA,
    Burn2ScarDataset,
    FlogaS2Dataset,
    compute_burn2scar_train_weights,
    compute_floga_train_weights,
    load_and_validate_norm_stats,
    map_burn2scar_targets,
    map_floga_targets,
    normalize_and_mask,
    stack_floga_pre_post,
    validate_input_contract,
)


def main() -> None:
    torch.manual_seed(42)
    data_root = PROJ / "datasets" / "phase5_patches"
    norm_path = data_root / "norm_stats.json"
    cfg = json.loads((PROJ / "models" / "multi_task_unet_config.json").read_text())

    checks = {}
    details = {}

    # 1. Exact scar-age mapping + water/cloud/shadow/unused/nodata exclusion
    raw_test = np.array([[0, 1, 2], [3, 4, 5], [6, 7, 255]], dtype=np.uint8)
    vm_test = np.ones((3, 3), dtype=bool)
    burn, age, eff_vm = map_burn2scar_targets(raw_test, vm_test)
    expected_age = np.array([[0, -100, 1], [2, -100, -100], [-100, 3, -100]], dtype=np.int64)
    expected_burn = np.array([[[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]], dtype=np.float32)
    expected_eff = np.array([[True, False, True], [True, False, False], [False, True, False]], dtype=bool)
    checks["scar_age_mapping_exact"] = bool(
        np.array_equal(age, expected_age)
        and np.array_equal(burn, expected_burn)
        and np.array_equal(eff_vm, expected_eff)
    )

    # Reject unknown raw code (e.g. 99)
    try:
        map_burn2scar_targets(np.array([[99]], dtype=np.uint8), np.ones((1, 1), dtype=bool))
        checks["scar_age_rejects_unknown_raw_code"] = False
    except ValueError:
        checks["scar_age_rejects_unknown_raw_code"] = True

    # Reject raw unmapped code (e.g. 7) passed directly into scar_age_loss
    crit_raw = MaskedMultiTaskLoss()
    try:
        crit_raw.scar_age_loss(
            torch.randn(1, 4, 2, 2),
            torch.full((1, 2, 2), 7, dtype=torch.long),
            torch.ones(1, 2, 2, dtype=torch.bool),
        )
        checks["loss_rejects_unmapped_raw_mask_7"] = False
    except ValueError:
        checks["loss_rejects_unmapped_raw_mask_7"] = True

    # Verify water(6) incl. 5,162 age>0 pixels are ALL excluded across full 597 burn2scar tiles
    water_leak_px = 0
    bad_code_leak_px = 0
    age_out_of_range_px = 0
    b2s_split_counts = {}
    for sp in ("train", "val", "test"):
        ds = Burn2ScarDataset(data_root, sp, norm_path)
        b2s_split_counts[sp] = len(ds)
        for f in ds.files:
            with np.load(f, allow_pickle=False) as z:
                rm, rv = z["mask"], z["valid_mask"]
            b, sa, ev = map_burn2scar_targets(rm, rv)
            water_leak_px += int(((rm == 6) & ev).sum())
            bad_code_leak_px += int((np.isin(rm, BURN2SCAR_IGNORED_CODES) & ev).sum())
            if np.any(ev):
                vals = sa[ev]
                age_out_of_range_px += int(((vals < 0) | (vals > 3)).sum())
            # Also verify ignored pixels hold IGNORE_INDEX=-100
            if np.any(sa[~ev] != IGNORE_INDEX):
                age_out_of_range_px += int((sa[~ev] != IGNORE_INDEX).sum())
    checks["burn2scar_all597_ignored_codes_excluded"] = bool(
        water_leak_px == 0 and bad_code_leak_px == 0 and age_out_of_range_px == 0
    )
    details["burn2scar_full_scan"] = {
        "split_tile_counts": b2s_split_counts,
        "water_code6_leaked_px": water_leak_px,
        "any_ignored_code_leaked_px": bad_code_leak_px,
        "age_out_of_range_or_unmasked_px": age_out_of_range_px,
    }

    # 2. Enforce 9-ch burn2scar & 18-ch FLOGA ordering + norm_stats separation
    b_mean, b_std, b_meta = load_and_validate_norm_stats(norm_path, NORM_KEY_BURN2SCAR, EXPECTED_S2_9)
    f_mean, f_std, f_meta = load_and_validate_norm_stats(norm_path, NORM_KEY_FLOGA, EXPECTED_S2_9)
    checks["norm_stats_train_only_and_separate"] = bool(
        b_meta["computed_from_split"] == "train_only"
        and f_meta["computed_from_split"] == "train_only"
        and not np.allclose(b_mean, f_mean)
    )

    # Check FLOGA stacking puts pre in [0..8] and post in [9..17]
    pre_syn = np.arange(9, dtype=np.float32)[:, None, None] * np.ones((9, 4, 4), dtype=np.float32)
    post_syn = (np.arange(9, dtype=np.float32) + 100.0)[:, None, None] * np.ones((9, 4, 4), dtype=np.float32)
    stacked = stack_floga_pre_post(pre_syn, post_syn, EXPECTED_S2_9, EXPECTED_S2_9)
    checks["floga_18ch_pre_before_post_exact"] = bool(
        stacked.shape == (18, 4, 4)
        and np.allclose(stacked[:9], pre_syn)
        and np.allclose(stacked[9:], post_syn)
    )

    # Negative tests: swapped bands, wrong norm key, wrong channel count
    neg_contract = []
    swapped = list(EXPECTED_S2_9); swapped[0], swapped[1] = swapped[1], swapped[0]
    for label, fn in [
        ("burn2scar_wrong_norm_key", lambda: validate_input_contract(torch.zeros(1, 9, 4, 4), "burn2scar", EXPECTED_S2_9, NORM_KEY_FLOGA)),
        ("floga_wrong_norm_key", lambda: validate_input_contract(torch.zeros(1, 18, 4, 4), "floga", EXPECTED_S2_9, NORM_KEY_BURN2SCAR, EXPECTED_S2_9)),
        ("floga_swapped_post_bands", lambda: stack_floga_pre_post(pre_syn, post_syn, EXPECTED_S2_9, swapped)),
        ("burn2scar_wrong_channels", lambda: validate_input_contract(torch.zeros(1, 18, 4, 4), "burn2scar", EXPECTED_S2_9, NORM_KEY_BURN2SCAR)),
        ("floga_wrong_channels", lambda: validate_input_contract(torch.zeros(1, 9, 4, 4), "floga", EXPECTED_S2_9, NORM_KEY_FLOGA, EXPECTED_S2_9)),
    ]:
        try:
            fn()
            neg_contract.append((label, False))
        except ValueError:
            neg_contract.append((label, True))
    checks["input_contract_negative_guards"] = all(ok for _, ok in neg_contract)
    details["input_contract_negative_guards"] = dict(neg_contract)

    # 3. Train-only weights computation & refusal on val/test
    b_tr = Burn2ScarDataset(data_root, "train", norm_path)
    b_va = Burn2ScarDataset(data_root, "val", norm_path)
    f_tr = FlogaS2Dataset(data_root, "train", norm_path, drop_empty_valid=True)
    f_va = FlogaS2Dataset(data_root, "val", norm_path, drop_empty_valid=True)
    f_te = FlogaS2Dataset(data_root, "test", norm_path, drop_empty_valid=True)

    b_weights = compute_burn2scar_train_weights(b_tr)
    f_weights = compute_floga_train_weights(f_tr)
    details["burn2scar_train_weights"] = b_weights
    details["floga_train_weights"] = f_weights
    details["floga_eval_patch_counts"] = {
        "val_valid_gt0": len(f_va), "val_dropped_empty": f_va.dropped_empty_valid,
        "test_valid_gt0": len(f_te), "test_dropped_empty": f_te.dropped_empty_valid,
    }

    # Verify config matches computed weights
    checks["config_matches_computed_train_weights"] = bool(
        cfg["dataset_specs"]["burn2scar"]["train_only_weights"]["burn_pos_weight_raw"] == b_weights["burn_pos_weight_raw"]
        and cfg["dataset_specs"]["burn2scar"]["train_only_weights"]["scar_age_weights_inv_freq"] == b_weights["scar_age_weights_inv_freq"]
        and cfg["dataset_specs"]["floga"]["train_only_weights"]["burn_pos_weight_raw"] == f_weights["burn_pos_weight_raw"]
    )
    refused_val = []
    for name, fn in [
        ("burn2scar_val", lambda: compute_burn2scar_train_weights(b_va)),
        ("floga_val", lambda: compute_floga_train_weights(f_va)),
        ("floga_test", lambda: compute_floga_train_weights(f_te)),
    ]:
        try:
            fn()
            refused_val.append((name, False))
        except ValueError:
            refused_val.append((name, True))
    checks["weights_refuse_val_and_test"] = all(ok for _, ok in refused_val)

    # 4. DataLoader sample checks: invalid/padded pixels == 0.0 AFTER z-scoring
    b_sample = b_tr[0]
    f_sample = f_tr[0]
    # Find a ceil-padded FLOGA val patch (y0/x0 near edge -> guaranteed padding/invalid pixels)
    padded_idx = None
    for i in range(len(f_va)):
        s = f_va[i]
        if not bool(s["valid_mask"].all()):
            padded_idx = i
            break
    f_pad_sample = f_va[padded_idx]
    b_inv_max = float(b_sample["image"][:, ~b_sample["valid_mask"]].abs().max()) if not bool(b_sample["valid_mask"].all()) else 0.0
    f_inv_max = float(f_pad_sample["image"][:, ~f_pad_sample["valid_mask"]].abs().max())
    checks["invalid_and_padded_zeroed_after_norm"] = bool(
        b_inv_max == 0.0
        and f_inv_max == 0.0
        and bool(torch.isfinite(b_sample["image"]).all())
        and bool(torch.isfinite(f_pad_sample["image"]).all())
    )
    # Synthetic NaN in invalid pixel during normalize_and_mask
    syn_img = np.ones((9, 4, 4), dtype=np.float32) * 0.2
    syn_img[:, 0, 0] = np.nan
    syn_vm = np.ones((4, 4), dtype=bool); syn_vm[0, 0] = False
    syn_norm = normalize_and_mask(syn_img, b_mean, b_std, syn_vm)
    checks["normalize_and_mask_handles_nan_invalid"] = bool(
        np.all(syn_norm[:, 0, 0] == 0.0) and np.all(np.isfinite(syn_norm))
    )
    details["dataloader_spot_check"] = {
        "burn2scar_sample_patch": b_sample["patch_id"],
        "burn2scar_image_shape": list(b_sample["image"].shape),
        "burn2scar_burn_shape": list(b_sample["burn"].shape),
        "burn2scar_scar_age_shape": list(b_sample["scar_age"].shape),
        "burn2scar_scar_age_unique": sorted(int(x) for x in torch.unique(b_sample["scar_age"]).tolist()),
        "burn2scar_invalid_max_abs_after_norm": b_inv_max,
        "floga_padded_val_patch": f_pad_sample["patch_id"],
        "floga_image_shape": list(f_pad_sample["image"].shape),
        "floga_invalid_max_abs_after_norm": f_inv_max,
    }

    # 5. Loss numerical stability checks
    crit_b2s = MaskedMultiTaskLoss(
        lambda_burn=1.0,
        lambda_scar_age=0.5,
        burn_pos_weight=b_weights["burn_pos_weight_raw"],
        dice_weight=0.5,
        scar_age_class_weights=b_weights["scar_age_weights_inv_freq"],
        ignore_index=IGNORE_INDEX,
    )
    crit_floga = MaskedMultiTaskLoss(
        lambda_burn=1.0,
        burn_pos_weight=f_weights["burn_pos_weight_sqrt"],
        dice_weight=0.5,
    )

    # 5a. Zero-positive burn batch skips Soft Dice (loss_burn == exact BCE!)
    zero_pos_results = {}
    for logit_val in (0.0, -10.0, -20.0):
        bl = torch.full((2, 1, 8, 8), logit_val, requires_grad=True)
        bt = torch.zeros(2, 1, 8, 8)
        vm = torch.ones(2, 8, 8, dtype=torch.bool)
        loss_got = crit_floga.burn_loss(bl, bt, vm)
        pw = torch.tensor(f_weights["burn_pos_weight_sqrt"])
        loss_bce = F.binary_cross_entropy_with_logits(bl.detach(), bt, pos_weight=pw)
        loss_got.backward()
        zero_pos_results[str(logit_val)] = {
            "loss_burn": round(float(loss_got.detach()), 8),
            "expected_bce_only": round(float(loss_bce), 8),
            "exact_match": bool(torch.allclose(loss_got.detach(), loss_bce, atol=1e-6)),
            "grad_finite": bool(torch.isfinite(bl.grad).all()),
        }
    checks["zero_positive_burn_skips_dice"] = all(v["exact_match"] and v["grad_finite"] for v in zero_pos_results.values())
    details["zero_positive_burn_tests"] = zero_pos_results

    # 5b. Empty-valid batches with BOTH finite AND NaN/Inf logits
    empty_res = {}
    for label, fill in [("finite", 0.5), ("nan", float("nan")), ("inf", float("inf"))]:
        bl = torch.full((2, 1, 8, 8), fill, requires_grad=True)
        al = torch.full((2, 4, 8, 8), fill, requires_grad=True)
        vm = torch.zeros(2, 8, 8, dtype=torch.bool)
        out = crit_b2s(
            {"burn_logits": bl, "scar_age_logits": al},
            {"burn": torch.zeros(2, 1, 8, 8), "scar_age": torch.full((2, 8, 8), IGNORE_INDEX, dtype=torch.long)},
            vm,
        )
        out["loss_total"].backward()
        empty_res[label] = {
            "loss_burn": float(out["loss_burn"].detach()),
            "loss_scar_age": float(out["loss_scar_age"].detach()),
            "loss_total": float(out["loss_total"].detach()),
            "burn_grad_finite_zero": bool(torch.isfinite(bl.grad).all() and bl.grad.abs().max() == 0.0),
            "age_grad_finite_zero": bool(torch.isfinite(al.grad).all() and al.grad.abs().max() == 0.0),
        }
    checks["empty_valid_safe_even_with_nan_inf_logits"] = all(
        v["loss_total"] == 0.0 and v["burn_grad_finite_zero"] and v["age_grad_finite_zero"]
        for v in empty_res.values()
    )
    details["empty_valid_tests"] = empty_res

    # 5c. NaN at invalid pixels of burn_logits, scar_age_logits, and burn_target
    bl = torch.randn(2, 1, 8, 8)
    al = torch.randn(2, 4, 8, 8)
    bt = (torch.rand(2, 1, 8, 8) > 0.7).float()
    at = torch.randint(0, 4, (2, 8, 8))
    vm = torch.ones(2, 8, 8, dtype=torch.bool)
    vm[0, 0, 0] = False
    vm[1, 3, 5] = False
    bl[0, 0, 0, 0] = float("nan")
    al[0, :, 0, 0] = float("nan")
    bt[1, 0, 3, 5] = float("nan")
    at[1, 3, 5] = IGNORE_INDEX
    bl_r = bl.clone().requires_grad_(True)
    al_r = al.clone().requires_grad_(True)
    out_n = crit_b2s({"burn_logits": bl_r, "scar_age_logits": al_r}, {"burn": bt, "scar_age": at}, vm)
    out_n["loss_total"].backward()
    checks["nan_at_invalid_pixels_zero_grad_no_leak"] = bool(
        all(bool(torch.isfinite(v)) for v in out_n.values())
        and bool(torch.isfinite(bl_r.grad).all())
        and bool(torch.isfinite(al_r.grad).all())
        and float(bl_r.grad[0, 0, 0, 0]) == 0.0
        and float(bl_r.grad[1, 0, 3, 5]) == 0.0
        and float(al_r.grad[0, :, 0, 0].abs().max()) == 0.0
        and float(al_r.grad[1, :, 3, 5].abs().max()) == 0.0
    )
    details["nan_invalid_pixel_test"] = {
        "losses": {k: round(float(v.detach()), 6) for k, v in out_n.items()},
        "burn_grad_at_nan": float(bl_r.grad[0, 0, 0, 0]),
        "age_grad_at_nan": al_r.grad[0, :, 0, 0].tolist(),
    }

    # 5d. Direct shape normalization & empty-task dict guard
    lb_3d = crit_b2s.burn_loss(torch.randn(1, 1, 4, 4), torch.zeros(1, 1, 4, 4), torch.ones(1, 4, 4, dtype=torch.bool))
    la_4d = crit_b2s.scar_age_loss(torch.randn(1, 4, 4, 4), torch.zeros(1, 4, 4, dtype=torch.long), torch.ones(1, 1, 4, 4, dtype=torch.bool))
    try:
        crit_b2s({}, {}, torch.ones(1, 4, 4, dtype=torch.bool))
        empty_dict_rejected = False
    except ValueError:
        empty_dict_rejected = True
    checks["direct_loss_shape_and_empty_dict_guards"] = bool(
        torch.isfinite(lb_3d) and torch.isfinite(la_4d) and empty_dict_rejected
    )

    # 6. Architecture preservation + REAL batch forward/backward check (NO optimizer!)
    arch_runs = []
    devices = ["cpu"] + (["mps"] if torch.backends.mps.is_available() else [])
    for dev in devices:
        # burn2scar real batch B=2
        m_b = build_from_config(cfg, mode="burn2scar").to(dev)
        m_b.train()
        s0, s1 = b_tr[0], b_tr[1]
        xb = torch.stack([s0["image"], s1["image"]]).to(dev)
        yb = torch.stack([s0["burn"], s1["burn"]]).to(dev)
        ya = torch.stack([s0["scar_age"], s1["scar_age"]]).to(dev)
        vmb = torch.stack([s0["valid_mask"], s1["valid_mask"]]).to(dev)
        out_b = m_b(xb)
        lb = crit_b2s(out_b, {"burn": yb, "scar_age": ya}, vmb)
        m_b.zero_grad(set_to_none=True)
        lb["loss_total"].backward()
        b_grad_ok = all(p.grad is not None and bool(torch.isfinite(p.grad).all()) for p in m_b.parameters())
        arch_runs.append({
            "mode": "burn2scar_2task_real_batch",
            "device": dev,
            "total_params": sum(p.numel() for p in m_b.parameters()),
            "input_shape": list(xb.shape),
            "losses": {k: round(float(v.detach().cpu()), 6) for k, v in lb.items()},
            "all_grads_finite": b_grad_ok,
        })

        # FLOGA real batch B=2 (1 pos + 1 neg or first two)
        m_f = build_from_config(cfg, mode="floga").to(dev)
        m_f.train()
        g0, g1 = f_tr[0], f_tr[1]
        xf = torch.stack([g0["image"], g1["image"]]).to(dev)
        yf = torch.stack([g0["burn"], g1["burn"]]).to(dev)
        vmf = torch.stack([g0["valid_mask"], g1["valid_mask"]]).to(dev)
        out_f = m_f(xf)
        lf = crit_floga(out_f, {"burn": yf}, vmf)
        m_f.zero_grad(set_to_none=True)
        lf["loss_total"].backward()
        f_grad_ok = all(p.grad is not None and bool(torch.isfinite(p.grad).all()) for p in m_f.parameters())
        arch_runs.append({
            "mode": "floga_1task_real_batch",
            "device": dev,
            "total_params": sum(p.numel() for p in m_f.parameters()),
            "input_shape": list(xf.shape),
            "losses": {k: round(float(v.detach().cpu()), 6) for k, v in lf.items()},
            "all_grads_finite": f_grad_ok,
        })

    checks["architecture_preserved_and_real_batch_fwd_bwd_ok"] = all(
        r["all_grads_finite"]
        and (
            (r["mode"].startswith("burn2scar") and r["total_params"] == 10813701)
            or (r["mode"].startswith("floga") and r["total_params"] == 7767361)
        )
        for r in arch_runs
    )
    details["real_batch_runs"] = arch_runs

    # Unsupported task guards preserved
    ut_ok = {}
    for bad in UNSUPPORTED_TASKS:
        try:
            MultiTaskUNet(in_channels=9, active_tasks=("burn", bad))
            ut_ok[bad] = False
        except ValueError:
            ut_ok[bad] = True
    checks["unsupported_task_guards_preserved"] = all(ut_ok.values())

    all_passed = all(checks.values())
    report = {
        "phase": "6A.2_verification_no_training",
        "torch_version": torch.__version__,
        "mps_available": bool(torch.backends.mps.is_available()),
        "trained": False,
        "all_checks_passed": all_passed,
        "checks": checks,
        "details": details,
    }
    out_p = PROJ / "results" / "phase6a2_verification.json"
    out_p.write_text(json.dumps(report, indent=2))
    print(json.dumps({"all_checks_passed": all_passed, "mps_available": report["mps_available"], "checks": checks}, indent=2))


if __name__ == "__main__":
    main()
