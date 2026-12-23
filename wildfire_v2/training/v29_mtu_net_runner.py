"""PyroTerra V2.9 — Full Three-Seed MTU-Net Training, Val Calibration & Locked-Test Runner.

Implements the exact frozen configuration from:
  wildfire_v2/results/v29_stage3_experiment_design/frozen_experiment_config.json
(with Stage 4 vector-aware D4 augmentation & 512x512 native resolution finalized).

Strict scientific separation:
  - Stage 1 (train_all_seeds)       : Trains seeds [42, 123, 2024] sequentially on
                                      CaBuAr common cohort (293 train / 63 val).
                                      Test split is NEVER instantiated or read.
  - Stage 2 (calibrate_thresholds)  : Grid [0.10, 0.90] step 0.05 on VAL ONLY to
                                      maximize pooled valid-pixel Dice/F1 per seed.
                                      Saves validation_metrics.json and embeds locked
                                      tau* into each seed's best checkpoint metadata.
  - Stage 3 (evaluate_locked_test)  : Runs ONLY after all 3 seeds & all 3 val
                                      thresholds are finalized and saved. Evaluates
                                      each best checkpoint ONCE on the locked
                                      66-sample (20-event) common test cohort.

Does NOT modify any architecture, dataset, split, or normalization config.
Does NOT run Siamese U-Net or WST-MTUNet.
"""

from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import json
import os
import platform
import random
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import rasterio
from rasterio.transform import from_origin
import torch
import torch.nn.functional as F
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
from wildfire_v2.models.mtu_net import MTUNet
from wildfire_v2.preprocessing.cabuar_io import (
    CABUAR_ALL_12_BANDS,
    CABUAR_TO_CANONICAL_9_INDICES,
    CaBuArDataset,
)
from wildfire_v2.preprocessing.floga_io import CANONICAL_S2_9
from wildfire_v2.preprocessing.vector_d4_augmentation import (
    apply_d4_sample,
    random_d4_op,
)
from wildfire_v2.training.checkpoint_selector import RollingCompositeCheckpointSelector
from wildfire_v2.training.v29_stage2_mtunet_smoke_test import masked_bce_soft_dice

# Paths
PROC_ROOT = V2_ROOT / "data" / "processed" / "cabuar"
SPLIT_CSV = PROC_ROOT / "metadata" / "cabuar_split_manifest.csv"
SPEC_NORM = V2_ROOT / "configs" / "cabuar_train_norm_stats.json"
FROZEN_CFG_PATH = V2_ROOT / "results" / "v29_stage3_experiment_design" / "frozen_experiment_config.json"

OUT_ROOT = V2_ROOT / "results" / "v29_model_training" / "mtu_net"
CKPT_DIR = OUT_ROOT / "checkpoints"
HIST_DIR = OUT_ROOT / "histories"
MET_DIR = OUT_ROOT / "metrics"
PRED_DIR = OUT_ROOT / "predictions"
FIG_DIR = OUT_ROOT / "figures"
CFG_DIR = OUT_ROOT / "configurations"

REMOVED_BANDS = ("B01", "B08", "B09")
REMOVED_BAND_INDICES = (0, 7, 9)
SEEDS = (42, 123, 2024)
THRESHOLD_GRID = [round(0.10 + 0.05 * i, 2) for i in range(17)]  # 0.10 .. 0.90

# Pre-registered observable-event qualification rule (model-independent, V2.1 default)
MIN_VALID_POS_PX = 25
MIN_DNBR_COHEN_D = 0.50


def ensure_dirs() -> None:
    for d in [
        CKPT_DIR,
        HIST_DIR,
        MET_DIR,
        CFG_DIR,
        *(PRED_DIR / f"seed_{s}" for s in SEEDS),
        *(FIG_DIR / sub for sub in (
            "architecture",
            "training",
            "validation",
            "testing",
            "satellite_visualizations",
            "geospatial_maps",
        )),
    ]:
        d.mkdir(parents=True, exist_ok=True)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.backends.mps.is_available():
        torch.mps.manual_seed(seed)


def select_device() -> Tuple[torch.device, str]:
    if torch.backends.mps.is_available():
        try:
            dev = torch.device("mps")
            t = torch.ones((2, 2), device=dev)
            _ = float((t * 2).sum().item())
            return dev, "Apple Silicon MPS verified"
        except Exception as exc:
            return torch.device("cpu"), f"MPS unavailable after probe ({exc}); explicit CPU fallback"
    return torch.device("cpu"), "MPS not available; explicit CPU fallback"


class TrainOnlyD4Wrapper(Dataset):
    """Wraps a CaBuAr train split to apply interpolation-free D4 augmentation on-the-fly.

    Strictly forbids non-train splits and NEVER attaches terrain/watershed inputs.
    """

    def __init__(self, base_ds: CaBuArDataset, seed: int) -> None:
        if base_ds.split != "train":
            raise ValueError(f"TrainOnlyD4Wrapper refuses split={base_ds.split!r}. Train only!")
        self.base_ds = base_ds
        self.seed = int(seed)
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __len__(self) -> int:
        return len(self.base_ds)

    def __getitem__(self, idx: int) -> Dict:
        sample = self.base_ds[idx]
        # Pure spectral+mask dict (MTU-Net is strictly terrain-free)
        slim = {
            "sample_id": sample["sample_id"],
            "event_id": sample["event_id"],
            "x": sample["x"],
            "mask": sample["mask"],
            "valid_mask": sample["valid_mask"],
        }
        rng = random.Random(self.seed * 1_000_003 + self.epoch * 10_007 + idx)
        op = random_d4_op(rng)
        aug = apply_d4_sample(slim, op, split="train")
        aug["d4_op"] = op.name
        return aug


def compute_event_dnbr_cohen_d(ds: CaBuArDataset) -> Dict[str, Optional[float]]:
    """Compute model-independent dNBR Cohen's d per event on a given split.

    Uses raw canonical B8A (idx 6) and B12 (idx 8) reflectance and ground truth mask.
    """
    if ds.split == "test":
        raise PermissionError("Refusing to compute observable-event filter on locked test split.")
    buckets: Dict[str, Dict[str, List[np.ndarray]]] = {}
    for i in range(len(ds)):
        row = ds.manifest.iloc[i]
        eid = str(row["event_id"])
        pre, pre_v = ds._read_s2_npz(str(row["pre_rel_path"]))
        post, post_v = ds._read_s2_npz(str(row["post_rel_path"]))
        with np.load(ds.processed_root / str(row["mask_rel_path"])) as mz:
            tgt = mz["mask"].astype(np.uint8)
            mv = mz["valid_mask"].astype(bool)
        vm = pre_v & post_v & mv
        nbr_pre = (pre[6] - pre[8]) / np.maximum(pre[6] + pre[8], 1e-6)
        nbr_post = (post[6] - post[8]) / np.maximum(post[6] + post[8], 1e-6)
        dnbr = nbr_pre - nbr_post
        b = buckets.setdefault(eid, {"burned": [], "unburned": []})
        if np.any(vm & (tgt == 1)):
            b["burned"].append(dnbr[vm & (tgt == 1)].astype(np.float32))
        if np.any(vm & (tgt == 0)):
            b["unburned"].append(dnbr[vm & (tgt == 0)].astype(np.float32))

    out: Dict[str, Optional[float]] = {}
    for eid, b in sorted(buckets.items()):
        bv = np.concatenate(b["burned"]) if b["burned"] else np.empty(0, dtype=np.float32)
        uv = np.concatenate(b["unburned"]) if b["unburned"] else np.empty(0, dtype=np.float32)
        if bv.size >= 2 and uv.size >= 2:
            denom = np.sqrt(
                ((bv.size - 1) * np.var(bv, ddof=1) + (uv.size - 1) * np.var(uv, ddof=1))
                / max(bv.size + uv.size - 2, 1)
            )
            out[eid] = float((np.mean(bv) - np.mean(uv)) / denom) if denom > 1e-8 else 0.0
        else:
            out[eid] = None
    return out


def build_model() -> MTUNet:
    return MTUNet(
        dataset_mode="floga",  # 18-ch temporal input (9 pre + 9 post), burned-area head ONLY
        base_filters=32,
        norm="group",
        bottleneck_dropout=0.2,
        enable_scar_age=False,
        decoder_mode="shared",
    )


def save_checkpoint(
    path: Path,
    model: MTUNet,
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
        "architecture": "MTUNet",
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
            "pre_fire_channels_0_to_8": list(CANONICAL_S2_9),
            "post_fire_channels_9_to_17": list(CANONICAL_S2_9),
            "source_12_bands": list(CABUAR_ALL_12_BANDS),
            "retained_0based_indices": list(CABUAR_TO_CANONICAL_9_INDICES),
            "removed_bands": list(REMOVED_BANDS),
            "removed_0based_indices": list(REMOVED_BAND_INDICES),
        },
        "normalization_config_ref": {
            "path": "wildfire_v2/configs/cabuar_train_norm_stats.json",
            "key": "cabuar_s2_l2a_9band",
            "computed_from_split": "train_only",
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
                "architecture", "model_config", "model_state_dict", "seed",
                "best_epoch", "criterion", "val_score", "selected_threshold",
                "input_band_order", "normalization_config_ref", "saved_utc",
            )
        }
        tmp_i = inf_path.with_suffix(".pt.tmp")
        torch.save(inf_payload, tmp_i)
        tmp_i.replace(inf_path)


def collect_split_predictions(
    model: MTUNet,
    loader: DataLoader,
    device: torch.device,
    compute_loss: bool = True,
) -> Tuple[Dict[str, Dict[str, np.ndarray]], Dict[str, float]]:
    """Run eval inference returning per-event concatenated valid arrays and patch-level dicts."""
    model.eval()
    loss_sum, bce_sum, dice_sum, n_batches = 0.0, 0.0, 0.0, 0
    ev_probs: Dict[str, List[np.ndarray]] = {}
    ev_tgts: Dict[str, List[np.ndarray]] = {}
    ev_vms: Dict[str, List[np.ndarray]] = {}

    with torch.no_grad():
        for batch in loader:
            x = batch["x"].to(device)
            y = batch["mask"].to(device)
            vm = batch["valid_mask"].to(device)
            out = model(x)
            logits = out["burn_logits"]
            probs = out["burn_probs"]

            if compute_loss:
                l_tot, l_bce, l_dice = masked_bce_soft_dice(logits, y, vm, pos_weight=1.0, smooth=1.0)
                loss_sum += float(l_tot.item())
                bce_sum += l_bce
                dice_sum += l_dice
                n_batches += 1

            p_np = probs.detach().cpu().numpy()[:, 0]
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
    losses = {
        "loss": loss_sum / max(n_batches, 1),
        "bce": bce_sum / max(n_batches, 1),
        "dice_loss": dice_sum / max(n_batches, 1),
    }
    return per_event, losses


def train_one_seed(
    seed: int,
    device: torch.device,
    frozen_cfg: Dict,
    ds_tr_base: CaBuArDataset,
    ds_va: CaBuArDataset,
    val_cohen_d: Dict[str, Optional[float]],
    split_ids: Dict,
) -> Dict:
    hist_path = HIST_DIR / f"seed_{seed}_history.csv"
    best_path = CKPT_DIR / f"mtu_net_seed_{seed}_best.pt"
    best_pool_path = CKPT_DIR / f"mtu_net_seed_{seed}_best_pooled.pt"
    last_path = CKPT_DIR / f"mtu_net_seed_{seed}_last.pt"

    if best_path.exists() and hist_path.exists():
        ck = torch.load(best_path, map_location="cpu", weights_only=False)
        print(f"[SKIP] Seed {seed} already completed (best_epoch={ck['best_epoch']}, val_score={ck['val_score']:.6f}).", flush=True)
        return {
            "seed": seed,
            "skipped_existing": True,
            "best_epoch": ck["best_epoch"],
            "best_val_score": ck["val_score"],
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

    print(f"\n{'='*72}\nSTARTING MTU-Net FULL TRAINING — SEED {seed} (device={device})\n{'='*72}", flush=True)
    seed_everything(seed)

    tr_wrap = TrainOnlyD4Wrapper(ds_tr_base, seed=seed)
    g = torch.Generator()
    g.manual_seed(seed)
    tr_loader = DataLoader(tr_wrap, batch_size=batch_size, shuffle=True, generator=g, num_workers=0, drop_last=False)
    va_loader = DataLoader(ds_va, batch_size=batch_size, shuffle=False, num_workers=0)

    model = build_model().to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    assert n_params == 7_853_921, f"Unexpected parameter count: {n_params}"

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
        tr_loss_sum, tr_bce_sum, tr_dice_sum, n_tr = 0.0, 0.0, 0.0, 0
        grad_norm_sum = 0.0
        cur_lr = float(optimizer.param_groups[0]["lr"])

        for step, batch in enumerate(tr_loader):
            x = batch["x"].to(device)
            y = batch["mask"].to(device)
            vm = batch["valid_mask"].to(device)

            if epoch == 1 and step == 0:
                assert x.shape == (batch_size, 18, 512, 512), f"Unexpected x shape {x.shape}"
                assert y.shape == (batch_size, 1, 512, 512), f"Unexpected y shape {y.shape}"
                assert torch.all(torch.isfinite(x)), "Non-finite input x!"

            optimizer.zero_grad(set_to_none=True)
            out = model(x)
            loss, bce_v, dice_v = masked_bce_soft_dice(out["burn_logits"], y, vm, pos_weight=1.0, smooth=1.0)
            if not bool(torch.isfinite(loss).item()):
                raise FloatingPointError(f"Non-finite train loss seed={seed} ep={epoch} step={step}: {loss.item()}")
            loss.backward()

            total_gn = float(torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=float("inf")).item())
            if not np.isfinite(total_gn):
                raise FloatingPointError(f"Non-finite grad norm seed={seed} ep={epoch} step={step}")
            optimizer.step()

            if device.type == "mps":
                torch.mps.synchronize()
                mem = torch.mps.driver_allocated_memory() / (1024 ** 2)
                if mem > peak_mem_mb:
                    peak_mem_mb = float(mem)

            tr_loss_sum += float(loss.item())
            tr_bce_sum += bce_v
            tr_dice_sum += dice_v
            grad_norm_sum += total_gn
            n_tr += 1

        # Validation pass (strictly VAL ONLY; never touches test!)
        ev_preds, va_losses = collect_split_predictions(model, va_loader, device, compute_loss=True)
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

        # Step LR scheduler on the frozen rolling composite validation score
        if rolling_comp is not None:
            scheduler.step(float(rolling_comp))
        next_lr = float(optimizer.param_groups[0]["lr"])

        ep_sec = round(time.time() - t_ep, 2)
        row = {
            "seed": seed,
            "epoch": epoch,
            "lr": cur_lr,
            "next_lr": next_lr,
            "train_loss": round(tr_loss_sum / n_tr, 6),
            "train_bce": round(tr_bce_sum / n_tr, 6),
            "train_dice_loss": round(tr_dice_sum / n_tr, 6),
            "mean_grad_norm": round(grad_norm_sum / n_tr, 6),
            "val_loss": round(va_losses["loss"], 6),
            "val_bce": round(va_losses["bce"], 6),
            "val_dice_loss": round(va_losses["dice_loss"], 6),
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

        # Save history atomically every epoch for crash safety / live monitoring
        tmp_h = hist_path.with_suffix(".csv.tmp")
        pd.DataFrame(history_rows).to_csv(tmp_h, index=False)
        tmp_h.replace(hist_path)

        val_snap = {
            "rolling_composite": rolling_comp,
            "raw_composite": sel["raw_composite"],
            "pooled_pr_auc": pooled_ap,
            "macro_observable_pr_auc": macro_obs_ap,
            "macro_all_pr_auc": macro_all_ap,
            "val_loss": round(va_losses["loss"], 6),
        }
        if "best_composite" in sel["saved"]:
            save_checkpoint(
                best_path, model, optimizer, scheduler, seed, epoch, val_snap,
                frozen_cfg, split_ids, criterion="rolling3_composite", save_inference_copy=True,
            )
        if "best_pooled" in sel["saved"]:
            save_checkpoint(
                best_pool_path, model, optimizer, scheduler, seed, epoch, val_snap,
                frozen_cfg, split_ids, criterion="pooled_val_pr_auc", save_inference_copy=False,
            )

        flag_str = f" [{','.join(sel['saved'])}]" if sel["saved"] else ""
        print(
            f"[S{seed}] ep {epoch:02d}/{max_epochs} | lr={cur_lr:.2e} | tr={row['train_loss']:.4f} "
            f"| va={row['val_loss']:.4f} | pAP={pooled_ap:.4f} | mObs={macro_obs_ap:.4f} "
            f"| rComp={rolling_comp:.4f} | d@0.5={pcm['dice']:.4f} | {ep_sec:.1f}s{flag_str}",
            flush=True,
        )

        if sel["early_stop"]:
            stopped_early_epoch = epoch
            print(f"[S{seed}] Early stopping triggered at epoch {epoch} (no improvement >= {min_delta} for {patience} epochs).", flush=True)
            break

    # Save final epoch checkpoint
    last_row = history_rows[-1]
    save_checkpoint(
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
        "total_duration_sec": total_sec,
        "total_duration_min": round(total_sec / 60.0, 2),
        "peak_mps_driver_mem_mb": round(peak_mem_mb, 1) if device.type == "mps" else None,
        "device": str(device),
    }


def calibrate_thresholds_val_only(
    device: torch.device,
    ds_va: CaBuArDataset,
    val_cohen_d: Dict[str, Optional[float]],
    run_summaries: List[Dict],
) -> Dict:
    """Select tau* in [0.10, 0.90] step 0.05 on VAL ONLY maximizing pooled valid-pixel Dice."""
    print(f"\n{'='*72}\nSTAGE 2: VALIDATION-ONLY THRESHOLD CALIBRATION (test untouched)\n{'='*72}", flush=True)
    va_loader = DataLoader(ds_va, batch_size=2, shuffle=False, num_workers=0)
    results: Dict[str, Dict] = {}

    for seed in SEEDS:
        best_path = CKPT_DIR / f"mtu_net_seed_{seed}_best.pt"
        ck = torch.load(best_path, map_location="cpu", weights_only=False)
        model = build_model().to(device)
        model.load_state_dict(ck["model_state_dict"])

        ev_preds, va_losses = collect_split_predictions(model, va_loader, device, compute_loss=True)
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

        # Full two-tier val metrics at locked tau*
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

        # Embed selected threshold into best checkpoint & inference checkpoint metadata
        ck["selected_threshold"] = float(best_thr)
        ck["val_dice_at_selected_threshold"] = float(best_dice)
        tmp = best_path.with_suffix(".pt.tmp")
        torch.save(ck, tmp)
        tmp.replace(best_path)

        inf_path = CKPT_DIR / f"mtu_net_seed_{seed}_best_inference.pt"
        if inf_path.exists():
            ick = torch.load(inf_path, map_location="cpu", weights_only=False)
            ick["selected_threshold"] = float(best_thr)
            tmp_i = inf_path.with_suffix(".pt.tmp")
            torch.save(ick, tmp_i)
            tmp_i.replace(inf_path)

        cm_star = next(r for r in grid_rows if r["threshold"] == best_thr)
        results[str(seed)] = {
            "seed": seed,
            "best_epoch": int(ck["best_epoch"]),
            "criterion": ck["criterion"],
            "val_rolling_composite": ck["val_score"],
            "val_pooled_pr_auc": None if pooled_ap is None else round(float(pooled_ap), 6),
            "val_macro_all_pr_auc": two_tier["all_event_tier"]["macro_pr_auc"],
            "val_macro_observable_pr_auc": two_tier["observable_event_tier"]["macro_pr_auc"],
            "val_loss": round(va_losses["loss"], 6),
            "selected_threshold": float(best_thr),
            "selection_criterion": "maximize pooled valid-pixel Dice/F1 on validation split only",
            "metrics_at_selected_threshold": cm_star,
            "threshold_grid": grid_rows,
            "observable_event_count": two_tier["observable_event_tier"]["num_events"],
            "non_observable_event_ids": two_tier["non_observable_event_ids"],
        }
        print(
            f"[VAL CAL S{seed}] best_ep={ck['best_epoch']} | rComp={ck['val_score']:.4f} "
            f"| pAP={pooled_ap:.4f} | tau*={best_thr:.2f} | Dice={cm_star['dice']:.4f} "
            f"| IoU={cm_star['iou']:.4f} | P={cm_star['precision']:.4f} | R={cm_star['recall']:.4f}",
            flush=True,
        )

    payload = {
        "phase": "V2.9_MTUNet_Validation_Calibration",
        "split": "val_only",
        "test_set_accessed": False,
        "num_val_samples": len(ds_va),
        "num_val_events": int(ds_va.manifest["event_id"].nunique()),
        "threshold_grid": THRESHOLD_GRID,
        "run_summaries": run_summaries,
        "per_seed": results,
    }
    (MET_DIR / "validation_metrics.json").write_text(json.dumps(payload, indent=2))
    return payload


def bootstrap_event_ci(
    event_df: pd.DataFrame,
    n_boot: int = 2000,
    seed: int = 2026,
) -> Dict[str, Dict[str, float]]:
    """Pure-NumPy event-level bootstrap 95% CIs across the 20 locked test events."""
    rng = np.random.default_rng(seed)
    n_ev = len(event_df)
    metrics_cols = ["precision", "recall", "dice", "iou", "pr_auc"]
    out: Dict[str, Dict[str, float]] = {}
    for col in metrics_cols:
        vals = event_df[col].dropna().to_numpy(dtype=np.float64)
        if vals.size == 0:
            continue
        boots = np.empty(n_boot, dtype=np.float64)
        for b in range(n_boot):
            idx = rng.integers(0, vals.size, size=vals.size)
            boots[b] = np.mean(vals[idx])
        lo, hi = np.percentile(boots, [2.5, 97.5])
        out[col] = {
            "macro_mean": round(float(np.mean(vals)), 6),
            "ci95_low": round(float(lo), 6),
            "ci95_high": round(float(hi), 6),
            "n_events": int(vals.size),
            "n_boot": int(n_boot),
        }
    return out


def save_geotiff_prediction(
    out_path: Path,
    prob_hw: np.ndarray,
    pred_hw: np.ndarray,
    gt_hw: np.ndarray,
    valid_hw: np.ndarray,
    row: pd.Series,
) -> bool:
    """Save 4-band georeferenced GeoTIFF (prob, pred_bin, gt_bin, valid_mask) preserving CRS & transform."""
    if not bool(row.get("geo_available", False)) or pd.isna(row.get("crs")):
        return False
    crs = str(row["crs"])
    transform = from_origin(float(row["ulx"]), float(row["uly"]), abs(float(row["dx"])), abs(float(row["dy"])))
    stack = np.stack([
        prob_hw.astype(np.float32),
        pred_hw.astype(np.float32),
        gt_hw.astype(np.float32),
        valid_hw.astype(np.float32),
    ], axis=0)
    with rasterio.open(
        out_path,
        "w",
        driver="GTiff",
        height=prob_hw.shape[0],
        width=prob_hw.shape[1],
        count=4,
        dtype="float32",
        crs=crs,
        transform=transform,
        compress="lzw",
    ) as dst:
        dst.write(stack)
        dst.set_band_description(1, "burn_probability")
        dst.set_band_description(2, "pred_binary_at_val_tau_star")
        dst.set_band_description(3, "ground_truth_binary")
        dst.set_band_description(4, "valid_pixel_mask")
    return True


def evaluate_locked_test(
    device: torch.device,
    val_payload: Dict,
) -> Dict:
    """ONE-TIME locked test evaluation AFTER all 3 seeds & val thresholds are frozen."""
    print(f"\n{'='*72}\nSTAGE 3: ONE-TIME LOCKED TEST EVALUATION (66 samples / 20 events)\n{'='*72}", flush=True)
    # Guard: all 3 seeds must have locked thresholds from validation first!
    for seed in SEEDS:
        assert str(seed) in val_payload["per_seed"], f"Missing val calibration for seed {seed}!"
        assert val_payload["per_seed"][str(seed)]["selected_threshold"] is not None

    ds_te = CaBuArDataset(
        PROC_ROOT, SPLIT_CSV, "test", "mtu_temporal", SPEC_NORM, require_terrain=True
    )
    assert len(ds_te) == 66, f"Expected locked common test cohort of 66 samples, got {len(ds_te)}"
    assert int(ds_te.manifest["event_id"].nunique()) == 20, "Expected 20 locked test events"

    te_loader = DataLoader(ds_te, batch_size=2, shuffle=False, num_workers=0)
    per_seed_test: Dict[str, Dict] = {}
    per_event_rows: List[Dict] = []

    for seed in SEEDS:
        tau_star = float(val_payload["per_seed"][str(seed)]["selected_threshold"])
        best_path = CKPT_DIR / f"mtu_net_seed_{seed}_best.pt"
        ck = torch.load(best_path, map_location="cpu", weights_only=False)
        model = build_model().to(device)
        model.load_state_dict(ck["model_state_dict"])
        model.eval()

        s_pred_dir = PRED_DIR / f"seed_{seed}"
        s_pred_dir.mkdir(parents=True, exist_ok=True)
        tif_dir = s_pred_dir / "geotiffs"
        tif_dir.mkdir(parents=True, exist_ok=True)

        ev_probs: Dict[str, List[np.ndarray]] = {}
        ev_tgts: Dict[str, List[np.ndarray]] = {}
        ev_vms: Dict[str, List[np.ndarray]] = {}
        sample_ids: List[str] = []
        event_ids: List[str] = []
        probs_all: List[np.ndarray] = []
        tgts_all: List[np.ndarray] = []
        vms_all: List[np.ndarray] = []
        geotiffs_written = 0

        # Track patch stats to pick top representative test patches for GeoTIFFs
        patch_meta_list = []
        with torch.no_grad():
            idx_ptr = 0
            for batch in te_loader:
                x = batch["x"].to(device)
                y = batch["mask"].numpy()[:, 0].astype(np.uint8)
                vm = batch["valid_mask"].numpy().astype(bool)
                pr = model(x)["burn_probs"].detach().cpu().numpy()[:, 0].astype(np.float32)

                for b_i in range(pr.shape[0]):
                    sid = str(batch["sample_id"][b_i])
                    eid = str(batch["event_id"][b_i])
                    row = ds_te.manifest.iloc[idx_ptr]
                    idx_ptr += 1

                    ev_probs.setdefault(eid, []).append(pr[b_i])
                    ev_tgts.setdefault(eid, []).append(y[b_i])
                    ev_vms.setdefault(eid, []).append(vm[b_i])

                    sample_ids.append(sid)
                    event_ids.append(eid)
                    probs_all.append(pr[b_i])
                    tgts_all.append(y[b_i])
                    vms_all.append(vm[b_i])

                    pred_bin = (pr[b_i] >= tau_star).astype(np.uint8)
                    ok_tif = save_geotiff_prediction(
                        tif_dir / f"{sid}_pred.tif", pr[b_i], pred_bin, y[b_i], vm[b_i], row
                    )
                    if ok_tif:
                        geotiffs_written += 1
                    patch_meta_list.append({"sample_id": sid, "event_id": eid, "burned_px": int(y[b_i][vm[b_i]].sum())})

        # Save compact compressed prediction archive for this seed
        np.savez_compressed(
            s_pred_dir / f"mtu_net_seed_{seed}_test_predictions.npz",
            sample_ids=np.asarray(sample_ids),
            event_ids=np.asarray(event_ids),
            probs=np.stack(probs_all, axis=0).astype(np.float16),  # float16 keeps repo artifacts compact; metrics computed in float64!
            targets=np.stack(tgts_all, axis=0).astype(np.uint8),
            valid_masks=np.stack(vms_all, axis=0).astype(bool),
            threshold=np.asarray([tau_star], dtype=np.float32),
        )

        # Pooled metrics in float64 over exact valid pixels
        pooled_y = np.concatenate([t[v].ravel() for t, v in zip(tgts_all, vms_all)])
        pooled_p = np.concatenate([p[v].ravel() for p, v in zip(probs_all, vms_all)])
        pooled_ap = compute_average_precision(pooled_y, pooled_p)
        pooled_cm = compute_binary_confusion_metrics(pooled_y, pooled_p, threshold=tau_star)
        pooled_cm["f1"] = pooled_cm["dice"]

        # Per-event metrics (20 locked test events)
        seed_ev_rows = []
        for eid in sorted(ev_probs.keys()):
            py = np.concatenate([t[v].ravel() for t, v in zip(ev_tgts[eid], ev_vms[eid])])
            pp = np.concatenate([p[v].ravel() for p, v in zip(ev_probs[eid], ev_vms[eid])])
            ap_e = compute_average_precision(py, pp)
            cm_e = compute_binary_confusion_metrics(py, pp, threshold=tau_star)
            erow = {
                "seed": seed,
                "event_id": eid,
                "n_patches": len(ev_probs[eid]),
                "threshold": tau_star,
                "valid_px": cm_e["valid_px"],
                "valid_pos_px": cm_e["valid_pos_px"],
                "valid_neg_px": cm_e["valid_neg_px"],
                "tp": cm_e["tp"],
                "fp": cm_e["fp"],
                "tn": cm_e["tn"],
                "fn": cm_e["fn"],
                "precision": cm_e["precision"],
                "recall": cm_e["recall"],
                "f1": cm_e["dice"],
                "dice": cm_e["dice"],
                "iou": cm_e["iou"],
                "fp_rate": cm_e["fp_rate"],
                "pr_auc": None if ap_e is None else round(float(ap_e), 6),
            }
            seed_ev_rows.append(erow)
            per_event_rows.append(erow)

        ev_df = pd.DataFrame(seed_ev_rows)
        macro_summary = {
            m: round(float(ev_df[m].dropna().mean()), 6)
            for m in ("precision", "recall", "f1", "dice", "iou", "fp_rate", "pr_auc")
            if ev_df[m].notna().any()
        }
        boot_ci = bootstrap_event_ci(ev_df, n_boot=2000, seed=2026 + seed)

        per_seed_test[str(seed)] = {
            "seed": seed,
            "best_epoch": int(ck["best_epoch"]),
            "locked_val_threshold": tau_star,
            "num_test_samples": len(sample_ids),
            "num_test_events": len(seed_ev_rows),
            "geotiffs_written": geotiffs_written,
            "pooled": {
                **pooled_cm,
                "pr_auc": None if pooled_ap is None else round(float(pooled_ap), 6),
            },
            "macro_event_level": macro_summary,
            "event_bootstrap_95ci": boot_ci,
        }
        print(
            f"[TEST S{seed}] tau*={tau_star:.2f} | POOLED: P={pooled_cm['precision']:.4f} "
            f"R={pooled_cm['recall']:.4f} F1/Dice={pooled_cm['dice']:.4f} IoU={pooled_cm['iou']:.4f} "
            f"PR-AUC={pooled_ap:.4f} FPR={pooled_cm['fp_rate']:.5f} | "
            f"MACRO(20ev): Dice={macro_summary['dice']:.4f} PR-AUC={macro_summary['pr_auc']:.4f} | "
            f"GeoTIFFs={geotiffs_written}",
            flush=True,
        )

    per_ev_df = pd.DataFrame(per_event_rows)
    per_ev_df.to_csv(MET_DIR / "per_event_metrics.csv", index=False)

    (MET_DIR / "test_metrics_per_seed.json").write_text(json.dumps({
        "phase": "V2.9_MTUNet_Locked_Test_Evaluation",
        "cohort": "CaBuAr_common_terrain_ready_test_66_samples_20_events",
        "excluded_no_terrain_test_samples": [
            "ee31cbad-6974-4bbc-be80-1fddfe4abdf0_1",
            "ee31cbad-6974-4bbc-be80-1fddfe4abdf0_13",
        ],
        "evaluated_once_after_training_and_val_selection": True,
        "per_seed": per_seed_test,
    }, indent=2))

    # Mean +/- std across the 3 seeds (pooled and macro)
    def agg_across(section: str, keys: Sequence[str]) -> Dict[str, Dict[str, float]]:
        res = {}
        for k in keys:
            vals = [per_seed_test[str(s)][section][k] for s in SEEDS if per_seed_test[str(s)][section].get(k) is not None]
            if vals:
                res[k] = {
                    "mean": round(float(np.mean(vals)), 6),
                    "std": round(float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0, 6),
                    "min": round(float(np.min(vals)), 6),
                    "max": round(float(np.max(vals)), 6),
                    "per_seed": {str(s): per_seed_test[str(s)][section][k] for s in SEEDS},
                }
        return res

    # Event-level bootstrap over mean-per-event across 3 seeds
    ev_mean_df = per_ev_df.groupby("event_id", as_index=False)[["precision", "recall", "dice", "iou", "pr_auc"]].mean()
    summary_payload = {
        "phase": "V2.9_MTUNet_Locked_Test_Summary",
        "model": "MTUNet",
        "seeds": list(SEEDS),
        "cohort": "CaBuAr common terrain-ready locked test (66 samples, 20 events)",
        "pooled_across_3_seeds": agg_across("pooled", ("precision", "recall", "f1", "dice", "iou", "fp_rate", "pr_auc")),
        "macro_event_across_3_seeds": agg_across("macro_event_level", ("precision", "recall", "f1", "dice", "iou", "fp_rate", "pr_auc")),
        "event_bootstrap_95ci_seed_averaged": bootstrap_event_ci(ev_mean_df, n_boot=2000, seed=2026),
        "note": "CaBuAr is a California Sentinel-2 benchmark. Results do NOT claim global or Indian geographic generalization; cross-region transfer is evaluated separately.",
        "prohibited_metrics_omitted": ["mae", "rmse", "pixel_accuracy_as_primary"],
    }
    (MET_DIR / "test_metrics_summary.json").write_text(json.dumps(summary_payload, indent=2))
    return summary_payload


def verify_protected_hashes() -> Tuple[int, int]:
    ref = Path("/Users/pragya/.gemini/antigravity/brain/72d5f0f5-318f-4151-996a-ab989d7cbb54/scratch/v27_firesr/protected_hashes_v27_baseline.json")
    if not ref.exists():
        return 0, 0
    ph = json.loads(ref.read_text())
    mism = [k for k, h in ph.items() if hashlib.sha256((PROJECT_ROOT / k).read_bytes()).hexdigest() != h]
    return len(ph) - len(mism), len(ph)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=("all", "train", "calibrate", "test"), default="all")
    args = parser.parse_args()

    ensure_dirs()
    frozen_cfg = json.loads(FROZEN_CFG_PATH.read_text())
    device, dev_note = select_device()
    print(f"[INIT] Device: {device} ({dev_note}) | PyTorch {torch.__version__} | Stage: {args.stage}", flush=True)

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
        "mps_nondeterminism_note": "PyTorch Apple Silicon MPS has minor floating-point reduction nondeterminism across runs; mitigated by fixed seeding and 3-seed mean +/- std aggregation.",
    }
    (CFG_DIR / "environment_info.json").write_text(json.dumps(env_info, indent=2))

    # Build train & val datasets ONLY during training/calibration
    ds_tr = CaBuArDataset(PROC_ROOT, SPLIT_CSV, "train", "mtu_temporal", SPEC_NORM, require_terrain=True)
    ds_va = CaBuArDataset(PROC_ROOT, SPLIT_CSV, "val", "mtu_temporal", SPEC_NORM, require_terrain=True)
    assert len(ds_tr) == 293 and len(ds_va) == 63, f"Bad cohort: {len(ds_tr)}, {len(ds_va)}"
    tr_evs = set(ds_tr.manifest["event_id"].astype(str))
    va_evs = set(ds_va.manifest["event_id"].astype(str))
    assert len(tr_evs) == 165 and len(va_evs) == 35 and len(tr_evs & va_evs) == 0

    split_ids = {
        "cohort": "CaBuAr_common_terrain_ready",
        "train_samples": len(ds_tr),
        "train_events": len(tr_evs),
        "val_samples": len(ds_va),
        "val_events": len(va_evs),
        "test_samples_locked": 66,
        "test_events_locked": 20,
        "split_manifest_sha256": hashlib.sha256(SPLIT_CSV.read_bytes()).hexdigest(),
        "spectral_norm_sha256": hashlib.sha256(SPEC_NORM.read_bytes()).hexdigest(),
    }

    exp_cfg = {
        "frozen_config_source": str(FROZEN_CFG_PATH.relative_to(PROJECT_ROOT)),
        "model": frozen_cfg["models"]["mtu_net"],
        "dataset": frozen_cfg["dataset"],
        "training_protocol": frozen_cfg["training_protocol"],
        "seeds": list(SEEDS),
        "observable_event_rule": {
            "min_valid_pos_px": MIN_VALID_POS_PX,
            "min_dnbr_cohen_d": MIN_DNBR_COHEN_D,
        },
        "band_selection": {
            "source_12_bands": list(CABUAR_ALL_12_BANDS),
            "retained_9_bands": list(CANONICAL_S2_9),
            "retained_0based_indices": list(CABUAR_TO_CANONICAL_9_INDICES),
            "removed_3_bands": list(REMOVED_BANDS),
            "removed_0based_indices": list(REMOVED_BAND_INDICES),
        },
        "split_ids": split_ids,
    }
    (CFG_DIR / "mtu_net_experiment_config.json").write_text(json.dumps(exp_cfg, indent=2))

    run_summaries: List[Dict] = []
    val_cohen_d = compute_event_dnbr_cohen_d(ds_va)
    n_obs = sum(
        1 for eid, cd in val_cohen_d.items()
        if cd is not None and cd >= MIN_DNBR_COHEN_D
        and int(ds_va.manifest.loc[ds_va.manifest["event_id"] == eid, "burned_px"].sum()) >= MIN_VALID_POS_PX
    )
    print(f"[VAL INFO] {len(val_cohen_d)} val events ({n_obs} observable, {len(val_cohen_d)-n_obs} non-observable).", flush=True)

    if args.stage in ("all", "train"):
        for seed in SEEDS:
            rs = train_one_seed(seed, device, frozen_cfg, ds_tr, ds_va, val_cohen_d, split_ids)
            run_summaries.append(rs)
        (MET_DIR / "training_run_summaries.json").write_text(json.dumps(run_summaries, indent=2))

    if args.stage in ("all", "calibrate"):
        if not run_summaries and (MET_DIR / "training_run_summaries.json").exists():
            run_summaries = json.loads((MET_DIR / "training_run_summaries.json").read_text())
        val_payload = calibrate_thresholds_val_only(device, ds_va, val_cohen_d, run_summaries)
    elif (MET_DIR / "validation_metrics.json").exists():
        val_payload = json.loads((MET_DIR / "validation_metrics.json").read_text())
    else:
        val_payload = None

    if args.stage in ("all", "test"):
        assert val_payload is not None, "Cannot run locked test before validation calibration!"
        evaluate_locked_test(device, val_payload)

    ok_h, tot_h = verify_protected_hashes()
    print(f"\n[DONE] Protected baseline hashes: {ok_h}/{tot_h} verified.", flush=True)


if __name__ == "__main__":
    main()
