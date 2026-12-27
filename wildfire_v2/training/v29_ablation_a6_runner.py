"""PyroTerra V2.9 — Ablation A6 Runner: Capacity-Matched Siamese U-Net (~14.52M params).

Strict scientific protocol (identical to A1–A5):
  - Uses `cabuar_harmonized_v1` (293 train / 63 val; LOCKED 66-SAMPLE TEST SPLIT NEVER INSTANTIATED OR READ!).
  - Uses `SiameseCapacityMatchedUNet` with `stage_channels=(40, 80, 160, 328, 656)` (14,518,513 params,
    exact `GroupNorm(8)` at every stage, strictly shared encoder, `concat_diff` fusion, NO terrain/FiLM/watershed).
  - Exact frozen Stage 3 optimization (`AdamW(lr=1e-4, wd=1e-4)`, `batch=2`, `max_epochs=50`,
    `ReduceLROnPlateau(mode='max', factor=0.5, patience=6, min_lr=1e-6)`, early stopping warmup/patience/delta
    from `frozen_experiment_config.json`) and Stage 4 train-only interpolation-free D4 augmentation.
  - Trains seeds [42, 123, 2024] sequentially on Apple Silicon MPS (explicit CPU fallback only if unavailable).
  - Monitors train/val loss gap, LR history, grad norms, peak MPS memory, NaN/exploding loss guards.
  - Performs validation-only checkpoint selection (3-ep rolling composite) & threshold calibration.
  - Verifies A1, A2, A3, A4, and A5 immutable reference manifest hashes + protected V2.1-V2.7 hashes.
  - Creates separate `reference_manifest_A6.json` post-flight.
  - Does NOT evaluate locked test, does NOT push to GitHub.
"""

from __future__ import annotations

import copy
import hashlib
import json
import platform
import random
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import rasterio
import torch
from torch.utils.data import DataLoader, Dataset

V2_ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = V2_ROOT.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from wildfire_v2.evaluation.validation_reporting import (
    EventEvalInput,
    compute_average_precision,
    compute_binary_confusion_metrics,
    evaluate_two_tier_validation,
)
from wildfire_v2.models.ablations.siamese_capacity_matched import (
    DEFAULT_A6_STAGE_CHANNELS,
    SiameseCapacityMatchedUNet,
)
from wildfire_v2.preprocessing.cabuar_io import (
    CABUAR_ALL_12_BANDS,
    CABUAR_TO_CANONICAL_9_INDICES,
    CaBuArDataset,
)
from wildfire_v2.preprocessing.floga_io import CANONICAL_S2_9
from wildfire_v2.preprocessing.vector_d4_augmentation import apply_d4_sample, random_d4_op
from wildfire_v2.training.checkpoint_selector import RollingCompositeCheckpointSelector
from wildfire_v2.training.v29_ablation_a4_runner import verify_all_references_a1_a2_a3_a5
from wildfire_v2.training.v29_mtu_net_runner import (
    MIN_DNBR_COHEN_D,
    MIN_VALID_POS_PX,
    REMOVED_BANDS,
    SEEDS,
    THRESHOLD_GRID,
    compute_event_dnbr_cohen_d,
    seed_everything,
    select_device,
    verify_protected_hashes,
)
from wildfire_v2.training.v29_stage2_mtunet_smoke_test import masked_bce_soft_dice

# Paths
PROC_ROOT = V2_ROOT / "data" / "processed" / "cabuar_harmonized_v1"
SPLIT_CSV = PROC_ROOT / "metadata" / "cabuar_split_manifest.csv"
SPEC_NORM = V2_ROOT / "configs" / "cabuar_harmonized_v1_norm_stats.json"
FROZEN_CFG_PATH = V2_ROOT / "results" / "v29_stage3_experiment_design" / "frozen_experiment_config.json"

ABL_ROOT = V2_ROOT / "results" / "v29_model_training" / "ablations"
REF_A4_PATH = ABL_ROOT / "reference_manifest_A4.json"
REF_A6_PATH = ABL_ROOT / "reference_manifest_A6.json"

OUT_ROOT = ABL_ROOT / "A6_siamese_capacity_matched"
CKPT_DIR = OUT_ROOT / "checkpoints"
HIST_DIR = OUT_ROOT / "histories"
VAL_DIR = OUT_ROOT / "validation"
FIG_DIR = OUT_ROOT / "figures"
REP_DIR = OUT_ROOT / "reports"
CFG_DIR = OUT_ROOT / "configs"

A1_VAL_JSON = V2_ROOT / "results" / "v29_model_training" / "siamese_unet_harmonized_v1" / "validation" / "validation_metrics.json"
A2_VAL_JSON = ABL_ROOT / "A2_siamese_terrain_concat" / "validation" / "validation_metrics.json"
A3_VAL_JSON = ABL_ROOT / "A3_siamese_terrain_film" / "validation" / "validation_metrics.json"
A4_VAL_JSON = ABL_ROOT / "A4_siamese_watershed_context" / "validation" / "validation_metrics.json"
A5_VAL_JSON = V2_ROOT / "results" / "v29_model_training" / "wst_mtunet_harmonized_v1" / "validation" / "validation_metrics.json"


def _sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def ensure_dirs() -> None:
    for d in [
        CKPT_DIR, HIST_DIR, VAL_DIR, REP_DIR, CFG_DIR,
        *(FIG_DIR / sub for sub in ("training", "validation")),
    ]:
        d.mkdir(parents=True, exist_ok=True)


def build_a6_model() -> SiameseCapacityMatchedUNet:
    return SiameseCapacityMatchedUNet(
        in_channels_per_branch=9,
        stage_channels=DEFAULT_A6_STAGE_CHANNELS,
        base_filters=None,
        norm="group",
        bottleneck_dropout=0.2,
        fusion_mode="concat_diff",
    )


def reload_a6_from_checkpoint(ckpt: Dict, device: torch.device) -> SiameseCapacityMatchedUNet:
    cfg = ckpt["model_config"]
    model = SiameseCapacityMatchedUNet(
        in_channels_per_branch=int(cfg["in_channels_per_branch"]),
        stage_channels=cfg["stage_channels"],
        base_filters=None,
        norm=str(cfg["norm"]),
        bottleneck_dropout=float(cfg["bottleneck_dropout"]),
        fusion_mode=str(cfg["fusion_mode"]),
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    return model


class TrainOnlyA6D4Wrapper(Dataset):
    """Applies identical interpolation-free D4 transform to x_pre, x_post, mask, valid_mask.

    Explicitly excludes terrain and watershed tensors. Refuses non-train splits.
    """

    def __init__(self, base_ds: CaBuArDataset, seed: int) -> None:
        if base_ds.split != "train":
            raise ValueError(f"TrainOnlyA6D4Wrapper refuses split={base_ds.split!r}. Train only!")
        self.base_ds = base_ds
        self.seed = int(seed)
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __len__(self) -> int:
        return len(self.base_ds)

    def __getitem__(self, idx: int) -> Dict:
        sample = self.base_ds[idx]
        slim = {
            "sample_id": sample["sample_id"],
            "event_id": sample["event_id"],
            "x_pre": sample["x_pre"],
            "x_post": sample["x_post"],
            "mask": sample["mask"],
            "valid_mask": sample["valid_mask"],
        }
        rng = random.Random(self.seed * 1_000_003 + self.epoch * 10_007 + idx)
        op = random_d4_op(rng)
        aug = apply_d4_sample(slim, op, split="train")
        aug["d4_op"] = op.name
        return aug


class ValA6SiameseView(Dataset):
    """Read-only validation view keeping ONLY spectral tensors and masks (NO augmentation!)."""

    def __init__(self, base_ds: CaBuArDataset) -> None:
        if base_ds.split != "val":
            raise ValueError(f"ValA6SiameseView expects split='val', got {base_ds.split!r}.")
        self.base_ds = base_ds

    def __len__(self) -> int:
        return len(self.base_ds)

    def __getitem__(self, idx: int) -> Dict:
        s = self.base_ds[idx]
        return {
            "sample_id": s["sample_id"],
            "event_id": s["event_id"],
            "x_pre": s["x_pre"],
            "x_post": s["x_post"],
            "mask": s["mask"],
            "valid_mask": s["valid_mask"],
        }


def verify_all_references_a1_to_a5() -> Dict[str, str]:
    status = verify_all_references_a1_a2_a3_a5()
    m4 = json.loads(REF_A4_PATH.read_text())
    bad = [
        r for r, meta in m4["files"].items()
        if not (PROJECT_ROOT / r).exists() or _sha256_file(PROJECT_ROOT / r) != meta["sha256"]
    ]
    s4 = f"{m4['file_count']-len(bad)}/{m4['file_count']} files verified unchanged" if not bad else f"FAIL: {bad[:5]}"
    status["A4_siamese_watershed_context"] = s4
    print(f"[REF HASH] A4_siamese_watershed_context: {s4}", flush=True)
    if bad:
        raise RuntimeError(f"IMMUTABLE REFERENCE MODIFIED (A4): {bad[:5]}")

    ok_h, tot_h = verify_protected_hashes()
    status["Protected_V21_V27"] = f"{ok_h}/{tot_h} unchanged"
    print(f"[REF HASH] Protected V2.1-V2.7: {ok_h}/{tot_h} unchanged", flush=True)
    if ok_h != tot_h:
        raise RuntimeError(f"Protected V2.1-V2.7 hash mismatch: {ok_h}/{tot_h}")
    return status


def save_a6_reference_manifest() -> str:
    extra = [
        PROJECT_ROOT / "wildfire_v2/models/ablations/siamese_capacity_matched.py",
        PROJECT_ROOT / "wildfire_v2/tests/test_v29_ablation_a6.py",
        PROJECT_ROOT / "wildfire_v2/training/v29_ablation_a6_runner.py",
        SPEC_NORM,
    ]
    files = {
        str(p.relative_to(PROJECT_ROOT)): {"bytes": p.stat().st_size, "sha256": _sha256_file(p)}
        for p in sorted(extra + [x for x in OUT_ROOT.rglob("*") if x.is_file()])
    }
    m6 = {
        "manifest_version": "pyroterra_v29_ablation_reference_A6_v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "policy": "IMMUTABLE REFERENCE — A6 directory preserved in-place without modification or duplication.",
        "experiment_dir": str(OUT_ROOT.relative_to(PROJECT_ROOT)),
        "file_count": len(files),
        "total_hashed_bytes": sum(v["bytes"] for v in files.values()),
        "files": files,
    }
    REF_A6_PATH.write_text(json.dumps(m6, indent=2))
    h = _sha256_file(REF_A6_PATH)
    print(f"[SAVED] A6 reference manifest: {len(files)} files -> {REF_A6_PATH} (sha256={h})", flush=True)
    return h


def save_a6_checkpoint(
    path: Path,
    model: SiameseCapacityMatchedUNet,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.ReduceLROnPlateau,
    seed: int,
    epoch: int,
    val_metrics: Dict,
    frozen_cfg: Dict,
    split_ids: Dict,
    selected_threshold: Optional[float] = None,
    criterion: str = "rolling3_composite",
    save_inference_copy: bool = False,
) -> None:
    payload = {
        "architecture": "SiameseCapacityMatchedUNet",
        "ablation_id": "A6",
        "model_config": model.get_config(),
        "model_state_dict": copy.deepcopy({k: v.detach().cpu() for k, v in model.state_dict().items()}),
        "optimizer_state_dict": copy.deepcopy(optimizer.state_dict()),
        "scheduler_state_dict": copy.deepcopy(scheduler.state_dict()),
        "seed": int(seed),
        "best_epoch": int(epoch),
        "criterion": criterion,
        "val_score": val_metrics.get("rolling_composite"),
        "val_raw_composite": val_metrics.get("raw_composite"),
        "val_pooled_pr_auc": val_metrics.get("pooled_pr_auc"),
        "val_macro_observable_pr_auc": val_metrics.get("macro_observable_pr_auc"),
        "val_macro_all_pr_auc": val_metrics.get("macro_all_pr_auc"),
        "val_loss": val_metrics.get("val_loss"),
        "selected_threshold": selected_threshold,
        "input_band_order": {
            "x_pre_channels_0_to_8": list(CANONICAL_S2_9),
            "x_post_channels_0_to_8": list(CANONICAL_S2_9),
            "terrain_inputs_used": False,
            "watershed_inputs_used": False,
            "source_12_bands": list(CABUAR_ALL_12_BANDS),
            "retained_0based_indices": list(CABUAR_TO_CANONICAL_9_INDICES),
            "removed_bands": list(REMOVED_BANDS),
        },
        "normalization_config_ref": {
            "spectral_path": str(SPEC_NORM.relative_to(PROJECT_ROOT)),
            "spectral_key": "cabuar_s2_l2a_9band",
            "computed_from_split": "train_only",
            "dataset_version": "cabuar_harmonized_v1",
        },
        "dataset_split_identifiers": split_ids,
        "training_config": frozen_cfg["training_protocol"],
        "saved_utc": datetime.now(timezone.utc).isoformat(),
    }
    tmp = path.with_suffix(".pt.tmp")
    torch.save(payload, tmp)
    tmp.replace(path)

    if save_inference_copy:
        inf_path = path.with_name(path.stem + "_inference.pt")
        inf_payload = {
            k: payload[k]
            for k in (
                "architecture", "ablation_id", "model_config", "model_state_dict", "seed",
                "best_epoch", "criterion", "val_score", "selected_threshold",
                "input_band_order", "normalization_config_ref", "saved_utc",
            )
        }
        tmp_i = inf_path.with_suffix(".pt.tmp")
        torch.save(inf_payload, tmp_i)
        tmp_i.replace(inf_path)


def collect_a6_predictions(
    model: SiameseCapacityMatchedUNet,
    loader: DataLoader,
    device: torch.device,
    compute_loss: bool = True,
) -> Tuple[Dict[str, Dict[str, np.ndarray]], Dict[str, float]]:
    model.eval()
    loss_sum, bce_sum, dice_sum, n_batches = 0.0, 0.0, 0.0, 0
    ev_probs: Dict[str, List[np.ndarray]] = {}
    ev_tgts: Dict[str, List[np.ndarray]] = {}
    ev_vms: Dict[str, List[np.ndarray]] = {}

    with torch.no_grad():
        for batch in loader:
            xp = batch["x_pre"].to(device)
            xq = batch["x_post"].to(device)
            y = batch["mask"].to(device)
            vm = batch["valid_mask"].to(device)
            out = model(xp, xq)

            if compute_loss:
                l_tot, l_bce, l_dice = masked_bce_soft_dice(out["burn_logits"], y, vm, pos_weight=1.0, smooth=1.0)
                loss_sum += float(l_tot.item())
                bce_sum += l_bce
                dice_sum += l_dice
            n_batches += 1

            p_np = out["burn_probs"].detach().cpu().numpy()[:, 0]
            y_np = y.detach().cpu().numpy()[:, 0].astype(np.uint8)
            v_np = vm.detach().cpu().numpy().astype(bool)
            for b_i, eid in enumerate(batch["event_id"]):
                ev_probs.setdefault(eid, []).append(p_np[b_i])
                ev_tgts.setdefault(eid, []).append(y_np[b_i])
                ev_vms.setdefault(eid, []).append(v_np[b_i])

    per_event = {
        eid: {
            "probs": np.concatenate([a[None] for a in ev_probs[eid]], axis=0),
            "targets": np.concatenate([a[None] for a in ev_tgts[eid]], axis=0),
            "valid_mask": np.concatenate([a[None] for a in ev_vms[eid]], axis=0),
        }
        for eid in sorted(ev_probs.keys())
    }
    stats = {
        "loss": loss_sum / max(n_batches, 1),
        "bce": bce_sum / max(n_batches, 1),
        "dice_loss": dice_sum / max(n_batches, 1),
    }
    return per_event, stats


def train_one_seed(
    seed: int,
    device: torch.device,
    frozen_cfg: Dict,
    ds_tr_base: CaBuArDataset,
    ds_va_view: ValA6SiameseView,
    val_cohen_d: Dict[str, Optional[float]],
    split_ids: Dict,
    n_params_expected: int,
) -> Dict:
    hist_path = HIST_DIR / f"seed_{seed}_history.csv"
    best_path = CKPT_DIR / f"a6_seed_{seed}_best.pt"
    best_pool_path = CKPT_DIR / f"a6_seed_{seed}_best_pooled.pt"
    last_path = CKPT_DIR / f"a6_seed_{seed}_last.pt"

    if best_path.exists() and hist_path.exists() and last_path.exists():
        ck = torch.load(best_path, map_location="cpu", weights_only=False)
        print(f"[SKIP] A6 Seed {seed} already completed (best_epoch={ck['best_epoch']}, val_score={ck['val_score']:.6f}).", flush=True)
        df = pd.read_csv(hist_path)
        return {
            "seed": seed,
            "skipped_existing": True,
            "epochs_completed": len(df),
            "stopped_early_epoch": int(df["epoch"].iloc[-1]) if bool(df["early_stop"].iloc[-1]) else None,
            "best_epoch": int(ck["best_epoch"]),
            "best_val_score": float(ck["val_score"]),
            "total_duration_sec": round(float(df["epoch_sec"].sum()), 2),
            "total_duration_min": round(float(df["epoch_sec"].sum()) / 60.0, 2),
            "device": str(device),
        }

    tp = frozen_cfg["training_protocol"]
    max_epochs = int(tp["max_epochs"])
    batch_size = int(tp["batch_size"])
    lr = float(tp["learning_rate"])
    weight_decay = float(tp["weight_decay"])
    es_cfg = tp["early_stopping"]
    patience = int(es_cfg["patience"])
    min_delta = float(es_cfg["min_delta"])
    warmup_epochs = int(es_cfg["warmup_epochs"])

    print(f"\n{'='*76}\nSTARTING ABLATION A6 (Capacity-Matched Siamese U-Net) — SEED {seed} ({device})\n{'='*76}", flush=True)
    seed_everything(seed)

    tr_wrap = TrainOnlyA6D4Wrapper(ds_tr_base, seed=seed)
    g = torch.Generator()
    g.manual_seed(seed)
    tr_loader = DataLoader(tr_wrap, batch_size=batch_size, shuffle=True, generator=g, num_workers=0, drop_last=False)
    va_loader = DataLoader(ds_va_view, batch_size=batch_size, shuffle=False, num_workers=0)

    model = build_a6_model().to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    assert n_params == n_params_expected

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5, patience=6, min_lr=1e-6
    )

    selector = RollingCompositeCheckpointSelector(
        save_dir=CKPT_DIR / f"_selector_meta_seed_{seed}",
        rolling_window=3,
        pooled_weight=0.5,
        macro_observable_weight=0.5,
        warmup_epochs=warmup_epochs,
        early_stopping_patience=patience,
        early_stopping_min_delta=min_delta,
        split="val",
    )

    history_rows: List[Dict] = []
    t_seed_start = time.time()
    stopped_early_epoch: Optional[int] = None
    peak_mem_mb = 0.0

    for epoch in range(1, max_epochs + 1):
        t_ep = time.time()
        tr_wrap.set_epoch(epoch)
        model.train()
        tr_loss_sum, tr_bce_sum, tr_dice_sum, grad_norm_sum, n_tr = 0.0, 0.0, 0.0, 0.0, 0
        max_gn = 0.0
        cur_lr = float(optimizer.param_groups[0]["lr"])

        for step, batch in enumerate(tr_loader):
            assert "x_terrain" not in batch and "watershed_ids" not in batch, "Terrain/watershed must NOT enter A6!"
            xp = batch["x_pre"].to(device)
            xq = batch["x_post"].to(device)
            y = batch["mask"].to(device)
            vm = batch["valid_mask"].to(device)

            if epoch == 1 and step == 0:
                assert xp.shape == (batch_size, 9, 512, 512)
                assert xq.shape == (batch_size, 9, 512, 512)
                assert y.shape == (batch_size, 1, 512, 512)

            optimizer.zero_grad(set_to_none=True)
            out = model(xp, xq)
            loss, bce_v, dice_v = masked_bce_soft_dice(out["burn_logits"], y, vm, pos_weight=1.0, smooth=1.0)
            lv = float(loss.item())
            if not np.isfinite(lv) or lv > 50.0:
                raise FloatingPointError(f"Unstable/non-finite train loss A6 seed={seed} ep={epoch} step={step}: {lv}")
            loss.backward()

            total_gn = float(torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=float("inf")).item())
            if not np.isfinite(total_gn):
                raise FloatingPointError(f"Non-finite grad norm A6 seed={seed} ep={epoch} step={step}")
            max_gn = max(max_gn, total_gn)
            optimizer.step()

            if device.type == "mps":
                torch.mps.synchronize()
                mem = torch.mps.driver_allocated_memory() / (1024 ** 2)
                if mem > peak_mem_mb:
                    peak_mem_mb = float(mem)

            tr_loss_sum += lv
            tr_bce_sum += bce_v
            tr_dice_sum += dice_v
            grad_norm_sum += total_gn
            n_tr += 1

        ev_preds, va_stats = collect_a6_predictions(model, va_loader, device, compute_loss=True)
        ev_inputs = [
            EventEvalInput(
                event_id=eid,
                probs=d["probs"],
                targets=d["targets"],
                valid_mask=d["valid_mask"],
                dnbr_cohen_d=val_cohen_d.get(eid),
                split="val",
            )
            for eid, d in ev_preds.items()
        ]
        eval_report = evaluate_two_tier_validation(
            ev_inputs,
            threshold=0.50,
            min_valid_pos_px=MIN_VALID_POS_PX,
            min_dnbr_cohen_d=MIN_DNBR_COHEN_D,
            forbid_test_split=True,
        )
        sel = selector.step(epoch=epoch, eval_report=eval_report, model_state=None)

        pooled_ap = eval_report["all_event_tier"]["pooled_pr_auc"]
        macro_all_ap = eval_report["all_event_tier"]["macro_pr_auc"]
        macro_obs_ap = eval_report["observable_event_tier"]["macro_pr_auc"]
        pcm = eval_report["all_event_tier"]["pooled_confusion"]
        rolling_comp = sel["rolling_composite"]

        if rolling_comp is not None:
            scheduler.step(float(rolling_comp))
        next_lr = float(optimizer.param_groups[0]["lr"])

        tr_mean = tr_loss_sum / n_tr
        va_mean = va_stats["loss"]
        ep_sec = round(time.time() - t_ep, 2)
        row = {
            "seed": seed,
            "epoch": epoch,
            "lr": cur_lr,
            "next_lr": next_lr,
            "train_loss": round(tr_mean, 6),
            "train_bce": round(tr_bce_sum / n_tr, 6),
            "train_dice_loss": round(tr_dice_sum / n_tr, 6),
            "mean_grad_norm": round(grad_norm_sum / n_tr, 6),
            "max_grad_norm": round(max_gn, 6),
            "val_loss": round(va_mean, 6),
            "val_bce": round(va_stats["bce"], 6),
            "val_dice_loss": round(va_stats["dice_loss"], 6),
            "loss_gap_val_minus_train": round(va_mean - tr_mean, 6),
            "val_pooled_pr_auc": pooled_ap,
            "val_macro_all_pr_auc": macro_all_ap,
            "val_macro_observable_pr_auc": macro_obs_ap,
            "val_raw_composite": sel["raw_composite"],
            "val_rolling_composite": rolling_comp,
            "val_dice_at_050": pcm["dice"],
            "val_iou_at_050": pcm["iou"],
            "val_precision_at_050": pcm["precision"],
            "val_recall_at_050": pcm["recall"],
            "warmup_complete": epoch >= warmup_epochs,
            "saved_flags": ",".join(sel["saved"]),
            "epochs_since_improve": selector.epochs_since_composite_improve,
            "early_stop": sel["early_stop"],
            "epoch_sec": ep_sec,
        }
        history_rows.append(row)

        tmp_h = hist_path.with_suffix(".csv.tmp")
        pd.DataFrame(history_rows).to_csv(tmp_h, index=False)
        tmp_h.replace(hist_path)

        val_snap = {
            "rolling_composite": rolling_comp,
            "raw_composite": sel["raw_composite"],
            "pooled_pr_auc": pooled_ap,
            "macro_observable_pr_auc": macro_obs_ap,
            "macro_all_pr_auc": macro_all_ap,
            "val_loss": round(va_mean, 6),
        }
        if "best_composite" in sel["saved"]:
            save_a6_checkpoint(
                best_path, model, optimizer, scheduler, seed, epoch, val_snap,
                frozen_cfg, split_ids, criterion="rolling3_composite", save_inference_copy=True,
            )
        if "best_pooled" in sel["saved"]:
            save_a6_checkpoint(
                best_pool_path, model, optimizer, scheduler, seed, epoch, val_snap,
                frozen_cfg, split_ids, criterion="pooled_val_pr_auc", save_inference_copy=False,
            )

        flag_str = f" [{','.join(sel['saved'])}]" if sel["saved"] else ""
        print(
            f"[A6 S{seed}] ep {epoch:02d}/{max_epochs} | lr={cur_lr:.2e} | tr={row['train_loss']:.4f} "
            f"| va={row['val_loss']:.4f} (gap={row['loss_gap_val_minus_train']:+.3f}) "
            f"| pAP={pooled_ap:.4f} | mObs={macro_obs_ap:.4f} | rComp={rolling_comp:.4f} "
            f"| d@0.5={pcm['dice']:.4f} | {ep_sec:.1f}s{flag_str}",
            flush=True,
        )

        if sel["early_stop"]:
            stopped_early_epoch = epoch
            print(f"[A6 S{seed}] Early stopping triggered at epoch {epoch}.", flush=True)
            break

    last_row = history_rows[-1]
    save_a6_checkpoint(
        last_path, model, optimizer, scheduler, seed, last_row["epoch"],
        {
            "rolling_composite": last_row["val_rolling_composite"],
            "raw_composite": last_row["val_raw_composite"],
            "pooled_pr_auc": last_row["val_pooled_pr_auc"],
            "macro_observable_pr_auc": last_row["val_macro_observable_pr_auc"],
            "macro_all_pr_auc": last_row["val_macro_all_pr_auc"],
            "val_loss": last_row["val_loss"],
        },
        frozen_cfg, split_ids, criterion="last_epoch", save_inference_copy=False,
    )
    selector.export_artifacts()
    total_sec = round(time.time() - t_seed_start, 2)

    # Bit-exact state_dict + CPU deterministic reload parity
    cf = torch.load(best_path, map_location="cpu", weights_only=False)
    ci = torch.load(CKPT_DIR / f"a6_seed_{seed}_best_inference.pt", map_location="cpu", weights_only=False)
    sd_max = max(float((cf["model_state_dict"][k] - ci["model_state_dict"][k]).abs().max().item()) for k in cf["model_state_dict"])
    m1c = reload_a6_from_checkpoint(cf, torch.device("cpu")); m1c.eval()
    m2c = reload_a6_from_checkpoint(ci, torch.device("cpu")); m2c.eval()
    sv0 = ds_va_view[0]
    with torch.no_grad():
        dc = float((
            m1c(sv0["x_pre"][None], sv0["x_post"][None])["burn_probs"]
            - m2c(sv0["x_pre"][None], sv0["x_post"][None])["burn_probs"]
        ).abs().max().item())
    assert sd_max == 0.0 and dc == 0.0
    print(f"[A6 S{seed}] Saved & reload-verified best_epoch={cf['best_epoch']} | sd_diff={sd_max} | cpu_diff={dc} | duration={total_sec/60:.2f} min | peak_mps={peak_mem_mb:.1f} MiB", flush=True)

    return {
        "seed": seed,
        "skipped_existing": False,
        "epochs_completed": len(history_rows),
        "stopped_early_epoch": stopped_early_epoch,
        "best_epoch": selector.best_composite["epoch"],
        "best_val_score": None if selector.best_composite["epoch"] is None else round(selector.best_composite["score"], 6),
        "best_pooled_epoch": selector.best_pooled["epoch"],
        "best_pooled_pr_auc": None if selector.best_pooled["epoch"] is None else round(selector.best_pooled["score"], 6),
        "best_macro_obs_epoch": selector.best_macro_obs["epoch"],
        "best_macro_obs_pr_auc": None if selector.best_macro_obs["epoch"] is None else round(selector.best_macro_obs["score"], 6),
        "state_dict_reload_diff": sd_max,
        "cpu_reload_diff": dc,
        "total_duration_sec": total_sec,
        "total_duration_min": round(total_sec / 60.0, 2),
        "peak_mps_driver_mem_mb": round(peak_mem_mb, 1) if device.type == "mps" else None,
        "device": str(device),
    }


def calibrate_val_only(
    device: torch.device,
    ds_va_view: ValA6SiameseView,
    val_cohen_d: Dict[str, Optional[float]],
    run_summaries: List[Dict],
) -> Dict:
    print(f"\n{'='*76}\nSTAGE 2: A6 VALIDATION-ONLY THRESHOLD CALIBRATION (LOCKED TEST UNTOUCHED)\n{'='*76}", flush=True)
    va_loader = DataLoader(ds_va_view, batch_size=2, shuffle=False, num_workers=0)
    results: Dict[str, Dict] = {}

    for seed in SEEDS:
        best_path = CKPT_DIR / f"a6_seed_{seed}_best.pt"
        ck = torch.load(best_path, map_location="cpu", weights_only=False)
        model = reload_a6_from_checkpoint(ck, device)

        ev_preds, va_stats = collect_a6_predictions(model, va_loader, device, compute_loss=True)
        pooled_y = np.concatenate([d["targets"][d["valid_mask"]].ravel() for d in ev_preds.values()])
        pooled_p = np.concatenate([d["probs"][d["valid_mask"]].ravel() for d in ev_preds.values()])
        pooled_ap = compute_average_precision(pooled_y, pooled_p)

        grid_rows = []
        best_thr, best_dice = 0.50, -1.0
        for thr in THRESHOLD_GRID:
            cm = compute_binary_confusion_metrics(pooled_y, pooled_p, threshold=thr)
            grid_rows.append(cm)
            if cm["dice"] is not None and cm["dice"] > best_dice:
                best_dice = cm["dice"]
                best_thr = thr

        ev_inputs = [
            EventEvalInput(
                event_id=eid,
                probs=d["probs"],
                targets=d["targets"],
                valid_mask=d["valid_mask"],
                dnbr_cohen_d=val_cohen_d.get(eid),
                split="val",
            )
            for eid, d in ev_preds.items()
        ]
        two_tier = evaluate_two_tier_validation(
            ev_inputs,
            threshold=best_thr,
            min_valid_pos_px=MIN_VALID_POS_PX,
            min_dnbr_cohen_d=MIN_DNBR_COHEN_D,
            forbid_test_split=True,
        )

        ck["selected_threshold"] = float(best_thr)
        ck["val_dice_at_selected_threshold"] = float(best_dice)
        tmp = best_path.with_suffix(".pt.tmp")
        torch.save(ck, tmp); tmp.replace(best_path)

        inf_path = CKPT_DIR / f"a6_seed_{seed}_best_inference.pt"
        if inf_path.exists():
            ick = torch.load(inf_path, map_location="cpu", weights_only=False)
            ick["selected_threshold"] = float(best_thr)
            tmp_i = inf_path.with_suffix(".pt.tmp")
            torch.save(ick, tmp_i); tmp_i.replace(inf_path)

        cm_star = next(r for r in grid_rows if r["threshold"] == best_thr)
        results[str(seed)] = {
            "seed": seed,
            "best_epoch": int(ck["best_epoch"]),
            "criterion": ck["criterion"],
            "val_rolling_composite": ck["val_score"],
            "val_pooled_pr_auc": None if pooled_ap is None else round(float(pooled_ap), 6),
            "val_macro_all_pr_auc": two_tier["all_event_tier"]["macro_pr_auc"],
            "val_macro_observable_pr_auc": two_tier["observable_event_tier"]["macro_pr_auc"],
            "val_loss": round(va_stats["loss"], 6),
            "selected_threshold": float(best_thr),
            "selection_criterion": "maximize pooled valid-pixel Dice/F1 on validation split only",
            "metrics_at_selected_threshold": cm_star,
            "threshold_grid": grid_rows,
            "observable_event_count": two_tier["observable_event_tier"]["num_events"],
            "non_observable_event_ids": two_tier["non_observable_event_ids"],
        }
        print(
            f"[A6 VAL CAL S{seed}] best_ep={ck['best_epoch']} | rComp={ck['val_score']:.4f} "
            f"| pAP={pooled_ap:.4f} | mObs={two_tier['observable_event_tier']['macro_pr_auc']:.4f} "
            f"| tau*={best_thr:.2f} | Dice={cm_star['dice']:.4f} | IoU={cm_star['iou']:.4f}",
            flush=True,
        )

    payload = {
        "phase": "V2.9_Ablation_A6_Validation_Calibration",
        "split": "val_only",
        "test_set_accessed": False,
        "num_val_samples": len(ds_va_view),
        "num_val_events": int(ds_va_view.base_ds.manifest["event_id"].nunique()),
        "threshold_grid": THRESHOLD_GRID,
        "run_summaries": run_summaries,
        "per_seed": results,
    }
    (VAL_DIR / "validation_metrics.json").write_text(json.dumps(payload, indent=2))
    return payload


def generate_figures_and_report(
    run_summaries: List[Dict],
    val_payload: Dict,
    n_params: int,
    env_info: Dict,
    total_wall_min: float,
    ref_hash_status: Dict[str, str],
) -> None:
    colors = {42: "#2563eb", 123: "#16a34a", 2024: "#dc2626"}

    # 1. Three-seed training curves + train-val loss gap panel
    fig, axes = plt.subplots(1, 4, figsize=(21.5, 4.5))
    for s in SEEDS:
        df = pd.read_csv(HIST_DIR / f"seed_{s}_history.csv")
        c = colors[s]
        axes[0].plot(df["epoch"], df["train_loss"], color=c, ls="-", alpha=0.85, label=f"Seed {s} train")
        axes[0].plot(df["epoch"], df["val_loss"], color=c, ls="--", alpha=0.75, label=f"Seed {s} val")
        axes[1].plot(df["epoch"], df["loss_gap_val_minus_train"], color=c, lw=1.8, label=f"Seed {s} gap")
        axes[2].plot(df["epoch"], df["val_pooled_pr_auc"], color=c, label=f"Seed {s} pooled AP")
        axes[3].plot(df["epoch"], df["val_rolling_composite"], color=c, lw=2, label=f"Seed {s} rolling comp")
    axes[0].set_title("Train vs. Val Loss (A6 Capacity-Matched Siamese)"); axes[0].set_xlabel("Epoch"); axes[0].set_ylabel("Loss"); axes[0].grid(alpha=0.3); axes[0].legend(fontsize=7)
    axes[1].set_title("Overfitting Gap (val − train)"); axes[1].set_xlabel("Epoch"); axes[1].set_ylabel("Δ Loss"); axes[1].axhline(0, color="#64748b", ls=":", lw=1); axes[1].grid(alpha=0.3); axes[1].legend(fontsize=8)
    axes[2].set_title("Pooled Validation PR-AUC"); axes[2].set_xlabel("Epoch"); axes[2].set_ylabel("PR-AUC"); axes[2].grid(alpha=0.3); axes[2].legend(fontsize=8)
    axes[3].set_title("3-Epoch Rolling Composite Score"); axes[3].set_xlabel("Epoch"); axes[3].set_ylabel("Score"); axes[3].grid(alpha=0.3); axes[3].legend(fontsize=8)
    plt.tight_layout()
    fig.savefig(FIG_DIR / "training" / "a6_three_seed_training_curves.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    # 2. Val threshold sweep
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.3))
    for idx, s in enumerate(SEEDS):
        entry = val_payload["per_seed"][str(s)]
        grid = pd.DataFrame(entry["threshold_grid"])
        axes[idx].plot(grid["threshold"], grid["dice"], lw=2.2, label="Dice / F1")
        axes[idx].plot(grid["threshold"], grid["iou"], lw=1.8, label="IoU")
        axes[idx].plot(grid["threshold"], grid["precision"], ls="--", label="Precision")
        axes[idx].plot(grid["threshold"], grid["recall"], ls="--", label="Recall")
        axes[idx].axvline(entry["selected_threshold"], color="red", ls=":", lw=1.8, label=f"τ*={entry['selected_threshold']:.2f}")
        axes[idx].set_title(f"A6 Seed {s} Val Threshold Sweep")
        axes[idx].set_xlabel("Threshold τ"); axes[idx].set_ylabel("Score"); axes[idx].set_ylim(0, 1.0); axes[idx].grid(alpha=0.3); axes[idx].legend(fontsize=8)
    plt.tight_layout()
    fig.savefig(FIG_DIR / "validation" / "a6_val_threshold_curves.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    # Read-only validation comparison across A1–A6
    def val_stats(vp: Dict, name: str, params: int) -> Dict:
        rc = [float(vp["per_seed"][str(s)]["val_rolling_composite"]) for s in SEEDS]
        pa = [float(vp["per_seed"][str(s)]["val_pooled_pr_auc"]) for s in SEEDS]
        mo = [float(vp["per_seed"][str(s)]["val_macro_observable_pr_auc"]) for s in SEEDS]
        dc = [float(vp["per_seed"][str(s)]["metrics_at_selected_threshold"]["dice"]) for s in SEEDS]
        io = [float(vp["per_seed"][str(s)]["metrics_at_selected_threshold"]["iou"]) for s in SEEDS]
        ts = [float(vp["per_seed"][str(s)]["selected_threshold"]) for s in SEEDS]
        tm = round(sum(float(r.get("total_duration_min", 0.0)) for r in vp["run_summaries"]), 2)
        return {
            "model": name, "params": params, "train_min": tm, "taus": ts,
            "rComp_m": float(np.mean(rc)), "rComp_s": float(np.std(rc, ddof=1)),
            "pAP_m": float(np.mean(pa)), "pAP_s": float(np.std(pa, ddof=1)),
            "mObs_m": float(np.mean(mo)), "mObs_s": float(np.std(mo, ddof=1)),
            "dice_m": float(np.mean(dc)), "dice_s": float(np.std(dc, ddof=1)),
            "iou_m": float(np.mean(io)), "iou_s": float(np.std(io, ddof=1)),
        }

    cmp_rows = [
        val_stats(json.loads(A1_VAL_JSON.read_text()), "A1: Siamese U-Net", 8_900_865),
        val_stats(json.loads(A2_VAL_JSON.read_text()), "A2: Siamese + Terrain Concat", 9_256_993),
        val_stats(json.loads(A3_VAL_JSON.read_text()), "A3: Siamese + Terrain FiLM", 14_316_001),
        val_stats(json.loads(A4_VAL_JSON.read_text()), "A4: Siamese + Watershed Only", 9_601_217),
        val_stats(json.loads(A5_VAL_JSON.read_text()), "A5: Full WST-MTUNet", 15_365_537),
        val_stats(val_payload, "A6: Capacity-Matched Siamese", n_params),
    ]
    by_id = {r["model"].split(":")[0]: r for r in cmp_rows}

    gap_lines, lr_lines, plat_lines = [], [], []
    for s in SEEDS:
        h = pd.read_csv(HIST_DIR / f"seed_{s}_history.csv")
        ve = val_payload["per_seed"][str(s)]
        be = int(ve["best_epoch"])
        br = h[h["epoch"] == be].iloc[0]
        ls = h.iloc[-1]
        g_best = float(br["val_loss"] - br["train_loss"])
        g_last = float(ls["val_loss"] - ls["train_loss"])
        best_pap_ep = int(h.loc[h["val_pooled_pr_auc"].idxmax(), "epoch"])
        best_pap = float(h["val_pooled_pr_auc"].max())
        lr_drops = int((h["next_lr"] < h["lr"]).sum())
        gap_lines.append(
            f"| `{s}` | `{len(h)}` | `{be}` | `{best_pap_ep}` (`{best_pap:.4f}`) | `{br['train_loss']:.4f}→{ls['train_loss']:.4f}` | `{br['val_loss']:.4f}→{ls['val_loss']:.4f}` | `{g_best:+.4f}→{g_last:+.4f}` |"
        )
        lr_lines.append(f"| `{s}` | `{lr_drops}` | `{h['lr'].iloc[0]:.2e}` | `{h['lr'].iloc[-1]:.2e}` | `{h['max_grad_norm'].max():.2f}` |")

        grid = {round(r["threshold"], 2): r["dice"] for r in ve["threshold_grid"]}
        ts = float(ve["selected_threshold"])
        ds = grid[round(ts, 2)]
        d50 = grid[0.50]
        flat = [t for t, d in grid.items() if ds - d <= 0.01]
        plat_lines.append(
            f"| `{s}` | `{ts:.2f}` | `{ds:.4f}` | `{d50:.4f}` (`{ds-d50:+.4f}`) | `[{min(flat):.2f}..{max(flat):.2f}]` (`{len(flat)}`) |"
        )

    def delta_line(label: str, lhs: str, rhs: str) -> str:
        a, b = by_id[lhs], by_id[rhs]
        return (
            f"| **{label}** | `{a['params']-b['params']:+,}` | `{a['rComp_m']-b['rComp_m']:+.4f}` "
            f"| `{a['pAP_m']-b['pAP_m']:+.4f}` | `{a['mObs_m']-b['mObs_m']:+.4f}` "
            f"| `{a['dice_m']-b['dice_m']:+.4f}` | `{a['iou_m']-b['iou_m']:+.4f}` |"
        )

    tot_min = round(sum(float(r.get("total_duration_min", 0.0)) for r in run_summaries), 2)
    lines = [
        "# PyroTerra V2.9 — Ablation A6 Report: Capacity-Matched Siamese U-Net",
        "",
        "> **Strict Isolation:** Locked 66-sample test set (`20` events) was **NOT instantiated, read, or evaluated**. Validation metrics only below.",
        "> **Causal Caution:** Capacity matching alone controls for parameter count, not all inductive-bias or optimization differences; descriptive validation deltas below do **not** prove causal architectural contributions.",
        "",
        "## 1. Implementation Verification",
        "- **Model:** `SiameseCapacityMatchedUNet` (`wildfire_v2/models/ablations/siamese_capacity_matched.py`).",
        f"- **Stage channels:** `{list(DEFAULT_A6_STAGE_CHANNELS)}` with exact `GroupNorm(num_groups=8)` at every stage (matching A1's normalization structure).",
        f"- **Trainable parameters:** **`{n_params:,}`** (vs. A1 `8,900,865`, A3 `14,316,001`, A5 `15,365,537`).",
        "- **Design:** Single strictly shared-weight Siamese encoder (`9+9`), `concat_diff` temporal fusion at all 5 scales, bilinear decoder, 1-ch binary burn head. **NO terrain, NO FiLM, NO watershed context, NO extra heads.**",
        "- **Dataset:** `cabuar_harmonized_v1` (`293 train / 63 val`), train-only spectral normalization, train-only D4 augmentation.",
        f"- **Device & Runtime:** `{env_info['device_selected']}` ({env_info['device_note']}), PyTorch `{env_info['torch']}`, total training **`{tot_min:.2f} min`**, end-to-end wall **`{total_wall_min:.2f} min`**.",
        "",
        "## 2. Per-Seed Training & Validation-Only Results",
        "",
        "| Seed | Epochs | Best Ep | Val `rComp` | Val Pooled PR-AUC | Val Macro Obs PR-AUC | Locked `τ*` | Val P / R / Dice / IoU `@τ*` | Duration (min) | Peak MPS (MiB) |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for rs in run_summaries:
        s = rs["seed"]
        ve = val_payload["per_seed"][str(s)]
        cm = ve["metrics_at_selected_threshold"]
        lines.append(
            f"| `{s}` | `{rs['epochs_completed']}` | `{ve['best_epoch']}` | `{ve['val_rolling_composite']:.6f}` "
            f"| `{ve['val_pooled_pr_auc']:.4f}` | `{ve['val_macro_observable_pr_auc']:.4f}` | `{ve['selected_threshold']:.2f}` "
            f"| `{cm['precision']:.4f}` / `{cm['recall']:.4f}` / `{cm['dice']:.4f}` / `{cm['iou']:.4f}` | `{rs['total_duration_min']:.2f}` | `{rs.get('peak_mps_driver_mem_mb')}` |"
        )

    lines.extend([
        "",
        "## 3. Overfitting, LR Schedule & Threshold Plateau Analysis",
        "",
        "| Seed | Epochs | Best `rComp` Ep | Peak `pAP` Ep (`pAP`) | Train Loss (`best→last`) | Val Loss (`best→last`) | Gap `val−train` (`best→last`) |",
        "|---:|---:|---:|---|---|---|---|",
        *gap_lines,
        "",
        "| Seed | LR Drops | Initial LR | Final LR | Max Grad Norm |",
        "|---:|---:|---:|---:|---:|",
        *lr_lines,
        "",
        "| Seed | `τ*` | Val Dice `@τ*` | Val Dice `@0.50` (`Δ`) | Plateau within `0.01` (count) |",
        "|---:|---:|---:|---|---|",
        *plat_lines,
        "",
        "## 4. Complete Validation-Only Ablation Matrix (A1–A6, NO Test Data)",
        "",
        "| Experiment | Params | Train (min) | Val `rComp` | Val Pooled PR-AUC | Val Macro Obs PR-AUC | Val Dice `@τ*` | Val IoU `@τ*` | Val `τ*` (42/123/2024) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---|",
    ])
    for r in cmp_rows:
        ts = ", ".join(f"{t:.2f}" for t in r["taus"])
        lines.append(
            f"| **{r['model']}** | `{r['params']:,}` | `{r['train_min']:.2f}` "
            f"| `{r['rComp_m']:.4f} ± {r['rComp_s']:.4f}` "
            f"| `{r['pAP_m']:.4f} ± {r['pAP_s']:.4f}` "
            f"| `{r['mObs_m']:.4f} ± {r['mObs_s']:.4f}` "
            f"| `{r['dice_m']:.4f} ± {r['dice_s']:.4f}` "
            f"| `{r['iou_m']:.4f} ± {r['iou_s']:.4f}` | `{ts}` |"
        )

    lines.extend([
        "",
        "## 5. Planned Capacity-Matched Contrasts (Validation-Only Mean Deltas)",
        "",
        "| Contrast | Δ Params | Δ `rComp` | Δ Pooled PR-AUC | Δ Macro Obs PR-AUC | Δ Val Dice `@τ*` | Δ Val IoU `@τ*` |",
        "|---|---:|---:|---:|---:|---:|---:|",
        delta_line("A6 − A1 (Capacity effect)", "A6", "A1"),
        delta_line("A3 − A1 (Terrain FiLM + capacity)", "A3", "A1"),
        delta_line("A3 − A6 (FiLM vs. capacity-matched Siamese)", "A3", "A6"),
        delta_line("A5 − A6 (Full WST vs. capacity-matched Siamese)", "A5", "A6"),
        "",
        "## 6. Reference Integrity & Stop Condition",
        *[f"- `{k}`: `{v}`" for k, v in ref_hash_status.items()],
        "- Locked 66-sample test set untouched (`test_set_accessed: false`).",
        "- All 3 A6 checkpoints verified bit-exact on `state_dict` and CPU deterministic forward (`0.0`).",
        "- **STOPPED** after A6 — awaiting user review before statistical analysis, locked-test evaluation, or GitHub push.",
    ])
    (REP_DIR / "a6_siamese_capacity_matched_report.md").write_text("\n".join(lines) + "\n")


def main() -> None:
    t_all = time.time()
    ensure_dirs()
    frozen_cfg = json.loads(FROZEN_CFG_PATH.read_text())
    device, dev_note = select_device()
    print(f"[A6 INIT] Device: {device} ({dev_note}) | PyTorch {torch.__version__}", flush=True)

    print("[PRE-FLIGHT] Verifying A1–A5 + protected V2.1-V2.7 reference hashes...", flush=True)
    verify_all_references_a1_to_a5()

    probe = build_a6_model()
    n_params = sum(p.numel() for p in probe.parameters() if p.requires_grad)
    model_cfg = probe.get_config()
    del probe
    print(f"[A6 INIT] Stage channels: {list(DEFAULT_A6_STAGE_CHANNELS)} | Trainable params: {n_params:,}", flush=True)

    env_info = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "python": sys.version,
        "torch": torch.__version__,
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "rasterio": rasterio.__version__,
        "mps_available": bool(torch.backends.mps.is_available()),
        "device_selected": str(device),
        "device_note": dev_note,
    }
    (CFG_DIR / "environment_info.json").write_text(json.dumps(env_info, indent=2))

    # Load TRAIN and VAL ONLY (locked test NEVER loaded!)
    ds_tr = CaBuArDataset(
        PROC_ROOT, SPLIT_CSV, "train", "siamese", SPEC_NORM,
        terrain_norm_json=None, require_terrain=True,
    )
    ds_va = CaBuArDataset(
        PROC_ROOT, SPLIT_CSV, "val", "siamese", SPEC_NORM,
        terrain_norm_json=None, require_terrain=True,
    )
    assert len(ds_tr) == 293 and len(ds_va) == 63
    tr_evs = set(ds_tr.manifest["event_id"].astype(str))
    va_evs = set(ds_va.manifest["event_id"].astype(str))
    assert len(tr_evs) == 165 and len(va_evs) == 35 and len(tr_evs & va_evs) == 0
    ds_va_view = ValA6SiameseView(ds_va)

    split_ids = {
        "dataset_version": "cabuar_harmonized_v1",
        "cohort": "CaBuAr_harmonized_v1_common_terrain_ready",
        "train_samples": len(ds_tr), "train_events": len(tr_evs),
        "val_samples": len(ds_va), "val_events": len(va_evs),
        "test_samples_locked": 66, "test_events_locked": 20,
        "test_accessed": False,
        "split_manifest_sha256": _sha256_file(SPLIT_CSV),
        "spectral_norm_sha256": _sha256_file(SPEC_NORM),
    }

    (CFG_DIR / "a6_experiment_config.json").write_text(json.dumps({
        "experiment_id": "PyroTerra_V29_Ablation_A6_SiameseCapacityMatched",
        "dataset_version": "cabuar_harmonized_v1",
        "dataset_root": str(PROC_ROOT.relative_to(PROJECT_ROOT)),
        "spectral_norm_json": str(SPEC_NORM.relative_to(PROJECT_ROOT)),
        "terrain_inputs_used": False,
        "watershed_inputs_used": False,
        "model": {**model_cfg, "trainable_params": n_params},
        "training_protocol": frozen_cfg["training_protocol"],
        "seeds": list(SEEDS),
        "split_ids": split_ids,
    }, indent=2))

    val_cohen_d = compute_event_dnbr_cohen_d(ds_va)
    run_summaries = [
        train_one_seed(seed, device, frozen_cfg, ds_tr, ds_va_view, val_cohen_d, split_ids, n_params)
        for seed in SEEDS
    ]
    (VAL_DIR / "training_run_summaries.json").write_text(json.dumps(run_summaries, indent=2))

    val_payload = calibrate_val_only(device, ds_va_view, val_cohen_d, run_summaries)
    total_wall_min = round((time.time() - t_all) / 60.0, 2)

    print("[POST-FLIGHT] Re-verifying A1–A5 + protected V2.1-V2.7 reference hashes...", flush=True)
    ref_status = verify_all_references_a1_to_a5()
    generate_figures_and_report(run_summaries, val_payload, n_params, env_info, total_wall_min, ref_status)
    save_a6_reference_manifest()
    print(f"\n[DONE] Ablation A6 complete (val-only, test untouched) in {total_wall_min:.2f} min.", flush=True)


if __name__ == "__main__":
    main()
