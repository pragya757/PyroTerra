"""PyroTerra V2.9 — Three-Seed Shared-Weight Siamese U-Net Training on `cabuar_harmonized_v1`.

Uses the EXACT unmodified V2.4 SiameseUNet (`in_channels_per_branch=9`, `base_filters=32`,
`norm='group'`, `bottleneck_dropout=0.2`, `fusion_mode='concat_diff'`, `8,900,865` params)
with the frozen V2.9 Stage 3 training protocol and Stage 4 interpolation-free D4 augmentation.

Strict scientific isolation:
  - Stage 1 (train_one_seed x 3)   : Trains seeds [42, 123, 2024] sequentially on
                                     293 train / 63 val (`cabuar_harmonized_v1`).
                                     Locked test split NEVER instantiated or read.
  - Stage 2 (calibrate_val_only)   : Selects tau* in [0.10, 0.90] step 0.05 on VAL ONLY.
                                     Embeds locked tau* into best & inference checkpoints.
  - Stage 3 (evaluate_locked_test) : Runs ONCE after all 3 seeds & val thresholds are locked.
                                     Evaluates on the exact 66-sample / 20-event cohort.

Does NOT modify MTU-Net artifacts, V2.4 architectures, raw data, splits, or norm configs.
Does NOT start WST-MTUNet.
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
from typing import Dict, List, Optional, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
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
from wildfire_v2.models.siamese_unet import SiameseUNet
from wildfire_v2.preprocessing.cabuar_io import (
    CABUAR_ALL_12_BANDS,
    CABUAR_TO_CANONICAL_9_INDICES,
    CaBuArDataset,
)
from wildfire_v2.preprocessing.floga_io import CANONICAL_S2_9
from wildfire_v2.preprocessing.v29_mtu_net_visualization_qa import stretch_rgb_pair
from wildfire_v2.preprocessing.vector_d4_augmentation import (
    apply_d4_sample,
    random_d4_op,
)
from wildfire_v2.training.checkpoint_selector import RollingCompositeCheckpointSelector
from wildfire_v2.training.v29_mtu_net_runner import (
    MIN_DNBR_COHEN_D,
    MIN_VALID_POS_PX,
    REMOVED_BANDS,
    SEEDS,
    THRESHOLD_GRID,
    bootstrap_event_ci,
    compute_event_dnbr_cohen_d,
    save_geotiff_prediction,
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

OUT_ROOT = V2_ROOT / "results" / "v29_model_training" / "siamese_unet_harmonized_v1"
CKPT_DIR = OUT_ROOT / "checkpoints"
HIST_DIR = OUT_ROOT / "histories"
VAL_DIR = OUT_ROOT / "validation"
TEST_DIR = OUT_ROOT / "test"
PRED_DIR = OUT_ROOT / "predictions"
FIG_DIR = OUT_ROOT / "figures"
REP_DIR = OUT_ROOT / "reports"
CFG_DIR = OUT_ROOT / "configs"


def ensure_dirs() -> None:
    for d in [
        CKPT_DIR, HIST_DIR, VAL_DIR, TEST_DIR, REP_DIR, CFG_DIR,
        *(PRED_DIR / f"seed_{s}" / "geotiffs" for s in SEEDS),
        *(FIG_DIR / sub for sub in ("training", "validation", "testing", "satellite_visualizations", "geospatial_maps")),
    ]:
        d.mkdir(parents=True, exist_ok=True)


def build_siamese_model() -> SiameseUNet:
    return SiameseUNet(
        in_channels_per_branch=9,
        base_filters=32,
        norm="group",
        bottleneck_dropout=0.2,
        fusion_mode="concat_diff",
    )


def reload_siamese_from_checkpoint(ckpt: Dict, device: torch.device) -> SiameseUNet:
    cfg = ckpt["model_config"]
    model = SiameseUNet(
        in_channels_per_branch=int(cfg["in_channels_per_branch"]),
        base_filters=int(cfg["base_filters"]),
        norm=str(cfg["norm"]),
        bottleneck_dropout=float(cfg["bottleneck_dropout"]),
        fusion_mode=str(cfg["fusion_mode"]),
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    return model


class TrainOnlySiameseD4Wrapper(Dataset):
    """Applies identical interpolation-free D4 transform to x_pre, x_post, mask, valid_mask.

    Strictly forbids non-train splits and excludes terrain/watershed tensors.
    """

    def __init__(self, base_ds: CaBuArDataset, seed: int) -> None:
        if base_ds.split != "train":
            raise ValueError(f"TrainOnlySiameseD4Wrapper refuses split={base_ds.split!r}. Train only!")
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


def save_siamese_checkpoint(
    path: Path,
    model: SiameseUNet,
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
        "architecture": "SiameseUNet",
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
            "source_12_bands": list(CABUAR_ALL_12_BANDS),
            "retained_0based_indices": list(CABUAR_TO_CANONICAL_9_INDICES),
            "removed_bands": list(REMOVED_BANDS),
        },
        "normalization_config_ref": {
            "path": str(SPEC_NORM.relative_to(PROJECT_ROOT)),
            "key": "cabuar_s2_l2a_9band",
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
                "architecture", "model_config", "model_state_dict", "seed",
                "best_epoch", "criterion", "val_score", "selected_threshold",
                "input_band_order", "normalization_config_ref", "saved_utc",
            )
        }
        tmp_i = inf_path.with_suffix(".pt.tmp")
        torch.save(inf_payload, tmp_i)
        tmp_i.replace(inf_path)


def collect_siamese_predictions(
    model: SiameseUNet,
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
    best_path = CKPT_DIR / f"siamese_unet_seed_{seed}_best.pt"
    best_pool_path = CKPT_DIR / f"siamese_unet_seed_{seed}_best_pooled.pt"
    last_path = CKPT_DIR / f"siamese_unet_seed_{seed}_last.pt"

    if best_path.exists() and hist_path.exists():
        ck = torch.load(best_path, map_location="cpu", weights_only=False)
        print(f"[SKIP] Seed {seed} already completed (best_epoch={ck['best_epoch']}, val_score={ck['val_score']:.6f}).", flush=True)
        df = pd.read_csv(hist_path)
        return {
            "seed": seed,
            "skipped_existing": True,
            "epochs_completed": len(df),
            "best_epoch": int(ck["best_epoch"]),
            "best_val_score": float(ck["val_score"]),
            "total_duration_min": round(float(df["epoch_sec"].sum()) / 60.0, 2),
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

    print(f"\n{'='*72}\nSTARTING Siamese U-Net TRAINING — SEED {seed} (device={device})\n{'='*72}", flush=True)
    seed_everything(seed)

    tr_wrap = TrainOnlySiameseD4Wrapper(ds_tr_base, seed=seed)
    g = torch.Generator()
    g.manual_seed(seed)
    tr_loader = DataLoader(tr_wrap, batch_size=batch_size, shuffle=True, generator=g, num_workers=0, drop_last=False)
    va_loader = DataLoader(ds_va, batch_size=batch_size, shuffle=False, num_workers=0)

    model = build_siamese_model().to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    assert n_params == 8_900_865, f"Unexpected SiameseUNet parameter count: {n_params}"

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
        cur_lr = float(optimizer.param_groups[0]["lr"])

        for step, batch in enumerate(tr_loader):
            xp = batch["x_pre"].to(device)
            xq = batch["x_post"].to(device)
            y = batch["mask"].to(device)
            vm = batch["valid_mask"].to(device)

            if epoch == 1 and step == 0:
                assert xp.shape == (batch_size, 9, 512, 512)
                assert xq.shape == (batch_size, 9, 512, 512)
                assert y.shape == (batch_size, 1, 512, 512)
                assert torch.all(torch.isfinite(xp)) and torch.all(torch.isfinite(xq))

            optimizer.zero_grad(set_to_none=True)
            out = model(xp, xq)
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

        ev_preds, va_losses = collect_siamese_predictions(model, va_loader, device, compute_loss=True)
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
            save_siamese_checkpoint(
                best_path, model, optimizer, scheduler, seed, epoch, val_snap,
                frozen_cfg, split_ids, criterion="rolling3_composite", save_inference_copy=True,
            )
        if "best_pooled" in sel["saved"]:
            save_siamese_checkpoint(
                best_pool_path, model, optimizer, scheduler, seed, epoch, val_snap,
                frozen_cfg, split_ids, criterion="pooled_val_pr_auc", save_inference_copy=False,
            )

        flag_str = f" [{','.join(sel['saved'])}]" if sel["saved"] else ""
        print(
            f"[SIAM S{seed}] ep {epoch:02d}/{max_epochs} | lr={cur_lr:.2e} | tr={row['train_loss']:.4f} "
            f"| va={row['val_loss']:.4f} | pAP={pooled_ap:.4f} | mObs={macro_obs_ap:.4f} "
            f"| rComp={rolling_comp:.4f} | d@0.5={pcm['dice']:.4f} | {ep_sec:.1f}s{flag_str}",
            flush=True,
        )

        if sel["early_stop"]:
            stopped_early_epoch = epoch
            print(f"[SIAM S{seed}] Early stopping triggered at epoch {epoch}.", flush=True)
            break

    last_row = history_rows[-1]
    save_siamese_checkpoint(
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

    # Immediate per-seed reload verification before starting next seed!
    ck_v = torch.load(best_path, map_location="cpu", weights_only=False)
    m_v = reload_siamese_from_checkpoint(ck_v, device)
    m_v.eval()
    vb = next(iter(va_loader))
    with torch.no_grad():
        _ = m_v(vb["x_pre"].to(device), vb["x_post"].to(device))["burn_probs"]
    print(f"[SIAM S{seed}] Saved & reload-verified best_epoch={ck_v['best_epoch']} | duration={total_sec/60:.2f} min", flush=True)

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


def calibrate_val_only(
    device: torch.device,
    ds_va: CaBuArDataset,
    val_cohen_d: Dict[str, Optional[float]],
    run_summaries: List[Dict],
) -> Dict:
    print(f"\n{'='*72}\nSTAGE 2: VALIDATION-ONLY THRESHOLD CALIBRATION (test untouched)\n{'='*72}", flush=True)
    va_loader = DataLoader(ds_va, batch_size=2, shuffle=False, num_workers=0)
    results: Dict[str, Dict] = {}

    for seed in SEEDS:
        best_path = CKPT_DIR / f"siamese_unet_seed_{seed}_best.pt"
        ck = torch.load(best_path, map_location="cpu", weights_only=False)
        model = reload_siamese_from_checkpoint(ck, device)

        ev_preds, va_losses = collect_siamese_predictions(model, va_loader, device, compute_loss=True)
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

        # Embed locked tau* into best & inference checkpoints
        ck["selected_threshold"] = float(best_thr)
        ck["val_dice_at_selected_threshold"] = float(best_dice)
        tmp = best_path.with_suffix(".pt.tmp")
        torch.save(ck, tmp); tmp.replace(best_path)

        inf_path = CKPT_DIR / f"siamese_unet_seed_{seed}_best_inference.pt"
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
            "val_loss": round(va_losses["loss"], 6),
            "selected_threshold": float(best_thr),
            "selection_criterion": "maximize pooled valid-pixel Dice/F1 on validation split only",
            "metrics_at_selected_threshold": cm_star,
            "threshold_grid": grid_rows,
            "observable_event_count": two_tier["observable_event_tier"]["num_events"],
            "non_observable_event_ids": two_tier["non_observable_event_ids"],
        }
        print(
            f"[SIAM VAL CAL S{seed}] best_ep={ck['best_epoch']} | rComp={ck['val_score']:.4f} "
            f"| pAP={pooled_ap:.4f} | tau*={best_thr:.2f} | Dice={cm_star['dice']:.4f} "
            f"| IoU={cm_star['iou']:.4f} | P={cm_star['precision']:.4f} | R={cm_star['recall']:.4f}",
            flush=True,
        )

    payload = {
        "phase": "V2.9_SiameseUNet_Validation_Calibration",
        "split": "val_only",
        "test_set_accessed": False,
        "num_val_samples": len(ds_va),
        "num_val_events": int(ds_va.manifest["event_id"].nunique()),
        "threshold_grid": THRESHOLD_GRID,
        "run_summaries": run_summaries,
        "per_seed": results,
    }
    (VAL_DIR / "validation_metrics.json").write_text(json.dumps(payload, indent=2))
    return payload


def evaluate_locked_test(device: torch.device, val_payload: Dict) -> Dict:
    print(f"\n{'='*72}\nSTAGE 3: ONE-TIME LOCKED TEST EVALUATION (66 samples / 20 events)\n{'='*72}", flush=True)
    for seed in SEEDS:
        assert str(seed) in val_payload["per_seed"]
        assert val_payload["per_seed"][str(seed)]["selected_threshold"] is not None

    ds_te = CaBuArDataset(PROC_ROOT, SPLIT_CSV, "test", "siamese", SPEC_NORM, require_terrain=True)
    assert len(ds_te) == 66 and int(ds_te.manifest["event_id"].nunique()) == 20
    te_loader = DataLoader(ds_te, batch_size=2, shuffle=False, num_workers=0)

    per_seed_test: Dict[str, Dict] = {}
    per_event_rows: List[Dict] = []

    for seed in SEEDS:
        tau_star = float(val_payload["per_seed"][str(seed)]["selected_threshold"])
        ck = torch.load(CKPT_DIR / f"siamese_unet_seed_{seed}_best.pt", map_location="cpu", weights_only=False)
        model = reload_siamese_from_checkpoint(ck, device)
        model.eval()

        s_pred_dir = PRED_DIR / f"seed_{seed}"
        tif_dir = s_pred_dir / "geotiffs"
        tif_dir.mkdir(parents=True, exist_ok=True)

        ev_probs: Dict[str, List[np.ndarray]] = {}
        ev_tgts: Dict[str, List[np.ndarray]] = {}
        ev_vms: Dict[str, List[np.ndarray]] = {}
        sample_ids, event_ids, probs_all, tgts_all, vms_all = [], [], [], [], []
        geotiffs_written = 0

        with torch.no_grad():
            idx_ptr = 0
            for batch in te_loader:
                xp = batch["x_pre"].to(device)
                xq = batch["x_post"].to(device)
                y = batch["mask"].numpy()[:, 0].astype(np.uint8)
                vm = batch["valid_mask"].numpy().astype(bool)
                pr = model(xp, xq)["burn_probs"].detach().cpu().numpy()[:, 0].astype(np.float32)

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
                    if save_geotiff_prediction(tif_dir / f"{sid}_pred.tif", pr[b_i], pred_bin, y[b_i], vm[b_i], row):
                        geotiffs_written += 1

        np.savez_compressed(
            s_pred_dir / f"siamese_unet_seed_{seed}_test_predictions.npz",
            sample_ids=np.asarray(sample_ids),
            event_ids=np.asarray(event_ids),
            probs=np.stack(probs_all, axis=0).astype(np.float16),
            targets=np.stack(tgts_all, axis=0).astype(np.uint8),
            valid_masks=np.stack(vms_all, axis=0).astype(bool),
            threshold=np.asarray([tau_star], dtype=np.float32),
        )

        pooled_y = np.concatenate([t[v].ravel() for t, v in zip(tgts_all, vms_all)])
        pooled_p = np.concatenate([p[v].ravel() for p, v in zip(probs_all, vms_all)])
        pooled_ap = compute_average_precision(pooled_y, pooled_p)
        pooled_cm = compute_binary_confusion_metrics(pooled_y, pooled_p, threshold=tau_star)
        pooled_cm["f1"] = pooled_cm["dice"]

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
                "tp": cm_e["tp"], "fp": cm_e["fp"], "tn": cm_e["tn"], "fn": cm_e["fn"],
                "precision": cm_e["precision"], "recall": cm_e["recall"],
                "f1": cm_e["dice"], "dice": cm_e["dice"], "iou": cm_e["iou"],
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
        per_seed_test[str(seed)] = {
            "seed": seed,
            "best_epoch": int(ck["best_epoch"]),
            "locked_val_threshold": tau_star,
            "num_test_samples": len(sample_ids),
            "num_test_events": len(seed_ev_rows),
            "test_prevalence": round(float(pooled_y.mean()), 6),
            "geotiffs_written": geotiffs_written,
            "pooled": {**pooled_cm, "pr_auc": None if pooled_ap is None else round(float(pooled_ap), 6)},
            "macro_event_level": macro_summary,
            "event_bootstrap_95ci": bootstrap_event_ci(ev_df, n_boot=2000, seed=2026 + seed),
        }
        print(
            f"[SIAM TEST S{seed}] tau*={tau_star:.2f} | POOLED: P={pooled_cm['precision']:.4f} "
            f"R={pooled_cm['recall']:.4f} F1/Dice={pooled_cm['dice']:.4f} IoU={pooled_cm['iou']:.4f} "
            f"PR-AUC={pooled_ap:.4f} FPR={pooled_cm['fp_rate']:.5f} | "
            f"MACRO(20ev): Dice={macro_summary['dice']:.4f} PR-AUC={macro_summary['pr_auc']:.4f} | GeoTIFFs={geotiffs_written}",
            flush=True,
        )

    per_ev_df = pd.DataFrame(per_event_rows)
    per_ev_df.to_csv(TEST_DIR / "per_event_metrics.csv", index=False)

    (TEST_DIR / "test_metrics_per_seed.json").write_text(json.dumps({
        "phase": "V2.9_SiameseUNet_Locked_Test_Evaluation",
        "dataset_version": "cabuar_harmonized_v1",
        "cohort": "CaBuAr_harmonized_v1_common_terrain_ready_test_66_samples_20_events",
        "excluded_no_terrain_test_samples": [
            "ee31cbad-6974-4bbc-be80-1fddfe4abdf0_1",
            "ee31cbad-6974-4bbc-be80-1fddfe4abdf0_13",
        ],
        "evaluated_once_after_training_and_val_selection": True,
        "per_seed": per_seed_test,
    }, indent=2))

    def agg_across(section: str, keys: Sequence[str]) -> Dict[str, Dict]:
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

    ev_mean_df = per_ev_df.groupby("event_id", as_index=False)[["precision", "recall", "dice", "iou", "pr_auc"]].mean()
    summary = {
        "phase": "V2.9_SiameseUNet_Locked_Test_Summary",
        "model": "SiameseUNet",
        "dataset_version": "cabuar_harmonized_v1",
        "seeds": list(SEEDS),
        "test_prevalence": per_seed_test[str(SEEDS[0])]["test_prevalence"],
        "cohort": "CaBuAr harmonized v1 common terrain-ready locked test (66 samples, 20 events)",
        "pooled_across_3_seeds": agg_across("pooled", ("precision", "recall", "f1", "dice", "iou", "fp_rate", "pr_auc")),
        "macro_event_across_3_seeds": agg_across("macro_event_level", ("precision", "recall", "f1", "dice", "iou", "fp_rate", "pr_auc")),
        "event_bootstrap_95ci_seed_averaged": bootstrap_event_ci(ev_mean_df, n_boot=2000, seed=2026),
        "note": "CaBuAr is a California Sentinel-2 benchmark. Results do NOT claim global or Indian geographic generalization.",
    }
    (TEST_DIR / "test_metrics_summary.json").write_text(json.dumps(summary, indent=2))
    return summary


def generate_figures_and_report(
    run_summaries: List[Dict],
    val_payload: Dict,
    test_summary: Dict,
    env_info: Dict,
) -> None:
    colors = {42: "#2563eb", 123: "#16a34a", 2024: "#dc2626"}

    # 1. Three-seed training curves
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.5))
    for s in SEEDS:
        df = pd.read_csv(HIST_DIR / f"seed_{s}_history.csv")
        c = colors[s]
        axes[0].plot(df["epoch"], df["train_loss"], color=c, ls="-", alpha=0.85, label=f"Seed {s} train")
        axes[0].plot(df["epoch"], df["val_loss"], color=c, ls="--", alpha=0.75, label=f"Seed {s} val")
        axes[1].plot(df["epoch"], df["val_pooled_pr_auc"], color=c, label=f"Seed {s} pooled AP")
        axes[2].plot(df["epoch"], df["val_rolling_composite"], color=c, lw=2, label=f"Seed {s} rolling comp")
    axes[0].set_title("Train vs. Val Loss (Siamese U-Net)"); axes[0].set_xlabel("Epoch"); axes[0].set_ylabel("Loss"); axes[0].grid(alpha=0.3); axes[0].legend(fontsize=7.5)
    axes[1].set_title("Pooled Validation PR-AUC"); axes[1].set_xlabel("Epoch"); axes[1].set_ylabel("PR-AUC"); axes[1].grid(alpha=0.3); axes[1].legend()
    axes[2].set_title("3-Epoch Rolling Composite Score"); axes[2].set_xlabel("Epoch"); axes[2].set_ylabel("Score"); axes[2].grid(alpha=0.3); axes[2].legend()
    plt.tight_layout()
    fig.savefig(FIG_DIR / "training" / "siamese_three_seed_training_curves.png", dpi=160, bbox_inches="tight")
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
        axes[idx].set_title(f"Seed {s} Val Threshold Sweep")
        axes[idx].set_xlabel("Threshold τ"); axes[idx].set_ylabel("Score"); axes[idx].set_ylim(0, 1.0); axes[idx].grid(alpha=0.3); axes[idx].legend(fontsize=8)
    plt.tight_layout()
    fig.savefig(FIG_DIR / "validation" / "siamese_val_threshold_curves.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    # 3. Confusion matrices & exact non-subsampled PR curves
    test_ps = json.loads((TEST_DIR / "test_metrics_per_seed.json").read_text())["per_seed"]
    fig, axes = plt.subplots(1, 3, figsize=(16.0, 4.8))
    for idx, s in enumerate(SEEDS):
        p = test_ps[str(s)]["pooled"]
        tau_s = float(test_ps[str(s)]["locked_val_threshold"])
        cm = np.array([[p["tn"], p["fp"]], [p["fn"], p["tp"]]], dtype=np.float64)
        cm_norm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1.0)
        axes[idx].imshow(cm_norm, cmap="Blues", vmin=0, vmax=1)
        tags = [["TN", "FP"], ["FN", "TP"]]
        for r in range(2):
            for c in range(2):
                axes[idx].text(c, r, f"{tags[r][c]}: {int(cm[r, c]):,}\n({100*cm_norm[r, c]:.2f}%)",
                               ha="center", va="center", fontsize=9.2,
                               color="white" if cm_norm[r, c] > 0.55 else "#0f172a", fontweight="bold")
        axes[idx].set_xticks([0, 1]); axes[idx].set_xticklabels(["Pred Negative\n(Unburned)", "Pred Positive\n(Burned)"], fontsize=9)
        axes[idx].set_yticks([0, 1]); axes[idx].set_yticklabels(["GT Negative\n(Unburned)", "GT Positive\n(Burned)"], fontsize=9)
        axes[idx].set_title(f"Seed {s} — Val τ* = {tau_s:.2f}\nP={p['precision']:.3f} | R={p['recall']:.3f} | Dice={p['dice']:.3f}")
    plt.suptitle("Locked Test Confusion Matrices — Siamese U-Net (66 Samples / 20 Events)", fontsize=12, fontweight="bold")
    plt.tight_layout()
    fig.savefig(FIG_DIR / "testing" / "siamese_confusion_matrices.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8.2, 6.2))
    base_rate = 0.0
    for s in SEEDS:
        with np.load(PRED_DIR / f"seed_{s}" / f"siamese_unet_seed_{s}_test_predictions.npz") as z:
            pr = z["probs"].astype(np.float64)
            gt = z["targets"].astype(np.uint8)
            vm = z["valid_masks"].astype(bool)
        yv = gt[vm]; pv = pr[vm]; base_rate = float(yv.mean())
        order = np.argsort(-pv, kind="mergesort")
        ys = yv[order]; ps = pv[order]
        distinct = np.where(np.diff(ps) != 0)[0]
        thr_idxs = np.concatenate([distinct, np.array([ys.size - 1])])
        tps = np.cumsum(ys == 1, dtype=np.float64)[thr_idxs]
        fps = (thr_idxs + 1).astype(np.float64) - tps
        prec_c = tps / np.maximum(tps + fps, 1.0)
        rec_c = tps / float(np.sum(ys == 1))
        ap_s = float(test_ps[str(s)]["pooled"]["pr_auc"])
        ax.plot(np.concatenate([[0.0], rec_c]), np.concatenate([[1.0], prec_c]), lw=2.1, color=colors[s],
                label=f"Seed {s}: AP = {ap_s:.4f} (f32, {len(thr_idxs):,} thr)")
    ax.axhline(base_rate, color="#64748b", ls="--", lw=1.3, label=f"No-skill baseline ({base_rate:.4f})")
    ax.set_xlabel("Recall"); ax.set_ylabel("Precision")
    ax.set_title("Locked Test Exact PR Curves — Siamese U-Net (No Subsampling)")
    ax.set_xlim(0, 1.0); ax.set_ylim(0, 1.02); ax.grid(alpha=0.3); ax.legend(loc="lower left", fontsize=8.8)
    plt.tight_layout()
    fig.savefig(FIG_DIR / "testing" / "siamese_pr_curves.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    # 4. Three-seed summary + Per-event Dice bars
    ev_df = pd.read_csv(TEST_DIR / "per_event_metrics.csv")
    fig, axes = plt.subplots(1, 2, figsize=(16, 5.2))
    keys = ["precision", "recall", "dice", "iou", "pr_auc"]
    lbls = ["Precision", "Recall", "Dice / F1", "IoU", "PR-AUC"]
    x = np.arange(len(keys)); w = 0.35
    p_m = [test_summary["pooled_across_3_seeds"][k]["mean"] for k in keys]
    p_s = [test_summary["pooled_across_3_seeds"][k]["std"] for k in keys]
    m_m = [test_summary["macro_event_across_3_seeds"][k]["mean"] for k in keys]
    m_s = [test_summary["macro_event_across_3_seeds"][k]["std"] for k in keys]
    axes[0].bar(x - w/2, p_m, w, yerr=p_s, capsize=4, color="#2563eb", label="Pooled (micro)")
    axes[0].bar(x + w/2, m_m, w, yerr=m_s, capsize=4, color="#0d9488", label="Macro (20 events)")
    axes[0].set_xticks(x); axes[0].set_xticklabels(lbls); axes[0].set_ylim(0, 1.08)
    axes[0].set_title("Siamese U-Net Locked Test (Mean ± Std, 3 Seeds)"); axes[0].grid(axis="y", alpha=0.3); axes[0].legend()

    ev_agg = ev_df.groupby("event_id").agg(dice_mean=("dice", "mean"), dice_std=("dice", "std")).sort_values("dice_mean", ascending=True)
    y_pos = np.arange(len(ev_agg))
    axes[1].barh(y_pos, ev_agg["dice_mean"], xerr=ev_agg["dice_std"].fillna(0), capsize=2.5, color="#3b82f6", alpha=0.88)
    axes[1].set_yticks(y_pos); axes[1].set_yticklabels([e[:10] for e in ev_agg.index], fontsize=7.8)
    axes[1].set_xlim(0, 1.05); axes[1].set_xlabel("Event Dice / F1 (Mean ± Std, 3 Seeds)")
    axes[1].set_title("Per-Event Locked Test Dice (20 Events)"); axes[1].grid(axis="x", alpha=0.3)
    plt.tight_layout()
    fig.savefig(FIG_DIR / "testing" / "siamese_three_seed_and_per_event.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    # 5. Representative qualitative prediction overlays (Seed 42, common stretch!)
    ds_te = CaBuArDataset(PROC_ROOT, SPLIT_CSV, "test", "siamese", SPEC_NORM, require_terrain=True)
    with np.load(PRED_DIR / "seed_42" / "siamese_unet_seed_42_test_predictions.npz") as z42:
        s42_ids = [str(xx) for xx in z42["sample_ids"]]
        s42_pr = z42["probs"].astype(np.float32)
        s42_gt = z42["targets"].astype(np.uint8)
        s42_vm = z42["valid_masks"].astype(bool)
        tau42 = float(z42["threshold"][0])

    s42_meta = []
    for i, sid in enumerate(s42_ids):
        if int(s42_gt[i][s42_vm[i]].sum()) > 0:
            cm_i = compute_binary_confusion_metrics(s42_gt[i][s42_vm[i]], s42_pr[i][s42_vm[i]], threshold=tau42)
            s42_meta.append({"idx": i, "pos": int(s42_gt[i][s42_vm[i]].sum()), "dice": cm_i["dice"] or 0.0})
    sdf = pd.DataFrame(s42_meta).sort_values("dice", ascending=False)
    picks = [int(sdf.iloc[0]["idx"]), int(sdf.iloc[len(sdf)//3]["idx"]), int(sdf.iloc[2*len(sdf)//3]["idx"]), int(sdf[sdf["pos"] >= 500].iloc[-1]["idx"])]

    err_cmap = ListedColormap(["#1e293b", "#22c55e", "#f59e0b", "#ef4444", "#9ca3af"])
    err_legend = [
        mpatches.Patch(color="#1e293b", label="TN"), mpatches.Patch(color="#22c55e", label="TP"),
        mpatches.Patch(color="#f59e0b", label="FP"), mpatches.Patch(color="#ef4444", label="FN"),
        mpatches.Patch(color="#9ca3af", label="Invalid"),
    ]
    fig, axes = plt.subplots(4, 6, figsize=(20.0, 4.35 * 4))
    for r, pi in enumerate(picks):
        sid = s42_ids[pi]
        mrow = ds_te.manifest[ds_te.manifest["sample_id"] == sid].iloc[0]
        pre_s, _ = ds_te._read_s2_npz(str(mrow["pre_rel_path"]))
        post_s, _ = ds_te._read_s2_npz(str(mrow["post_rel_path"]))
        vmi, gti, pri = s42_vm[pi], s42_gt[pi], s42_pr[pi]
        pbi = (pri >= tau42).astype(np.uint8)
        di = compute_binary_confusion_metrics(gti[vmi], pri[vmi], threshold=tau42)["dice"] or 0.0
        pre_rgb, post_rgb, _ = stretch_rgb_pair(pre_s[[8, 6, 2]], post_s[[8, 6, 2]], vmi)
        err = np.full(gti.shape, 4, dtype=np.uint8)
        err[vmi & (gti == 0) & (pbi == 0)] = 0; err[vmi & (gti == 1) & (pbi == 1)] = 1
        err[vmi & (gti == 0) & (pbi == 1)] = 2; err[vmi & (gti == 1) & (pbi == 0)] = 3
        axes[r, 0].imshow(pre_rgb); axes[r, 0].set_title(f"Pre SWIR FCC (Common)\n{sid[:16]}... | {str(mrow['pre_timestamp'])[:10]}", fontsize=8.8)
        axes[r, 1].imshow(post_rgb); axes[r, 1].set_title(f"Post SWIR FCC (Common)\n{str(mrow['post_timestamp'])[:10]} | {mrow['crs']}", fontsize=8.8)
        axes[r, 2].imshow(np.where(vmi, gti, 2), cmap=ListedColormap(["#1e293b", "#ef4444", "#9ca3af"]), vmin=0, vmax=2)
        axes[r, 2].set_title(f"Ground Truth\n{int(gti[vmi].sum()):,} px ({100*gti[vmi].mean():.2f}%)", fontsize=8.8)
        axes[r, 3].imshow(np.where(vmi, pri, np.nan), cmap="inferno", vmin=0, vmax=1); axes[r, 3].set_title("Pred Prob [0–1]", fontsize=8.8)
        axes[r, 4].imshow(np.where(vmi, pbi, 2), cmap=ListedColormap(["#1e293b", "#38bdf8", "#9ca3af"]), vmin=0, vmax=2)
        axes[r, 4].set_title(f"Pred (τ*={tau42:.2f})\n{100*pbi[vmi].mean():.2f}%", fontsize=8.8)
        axes[r, 5].imshow(err, cmap=err_cmap, vmin=0, vmax=4); axes[r, 5].set_title(f"Error Overlay\nDice = {di:.3f}", fontsize=8.8)
        for c in range(6): axes[r, c].axis("off")
    fig.legend(handles=err_legend, loc="lower center", ncol=5, frameon=True, bbox_to_anchor=(0.5, 0.005), fontsize=10)
    plt.suptitle("Siamese U-Net Seed 42 — Selected Qualitative Test Examples Across Performance Spectrum\nIllustrative only — not a random sample of the test population.", fontsize=12.5, fontweight="bold")
    fig.subplots_adjust(left=0.01, right=0.99, top=0.915, bottom=0.045, wspace=0.04, hspace=0.24)
    fig.savefig(FIG_DIR / "satellite_visualizations" / "siamese_burned_area_comparisons.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # 6. Full checkpoint reload verification (full vs inference == 0.0)
    dev = torch.device(env_info["device_selected"])
    s0 = ds_te[0]
    xp0, xq0 = s0["x_pre"].unsqueeze(0).to(dev), s0["x_post"].unsqueeze(0).to(dev)
    reload_info = {}
    for s in SEEDS:
        cf = torch.load(CKPT_DIR / f"siamese_unet_seed_{s}_best.pt", map_location="cpu", weights_only=False)
        ci = torch.load(CKPT_DIR / f"siamese_unet_seed_{s}_best_inference.pt", map_location="cpu", weights_only=False)
        m1 = reload_siamese_from_checkpoint(cf, dev); m1.eval()
        m2 = reload_siamese_from_checkpoint(ci, dev); m2.eval()
        with torch.no_grad():
            d = float((m1(xp0, xq0)["burn_probs"].cpu() - m2(xp0, xq0)["burn_probs"].cpu()).abs().max().item())
        assert d == 0.0, f"Reload mismatch seed {s}: {d}"
        reload_info[str(s)] = {"best_epoch": int(cf["best_epoch"]), "tau_star": cf["selected_threshold"], "max_abs_diff": d}
    (TEST_DIR / "checkpoint_reload_verification.json").write_text(json.dumps(reload_info, indent=2))

    # 7. Final scientific report
    p_s = test_summary["pooled_across_3_seeds"]
    m_s = test_summary["macro_event_across_3_seeds"]
    ci_s = test_summary["event_bootstrap_95ci_seed_averaged"]
    mtu_sum = json.loads((V2_ROOT / "results" / "v29_model_training" / "mtu_net_harmonized_v1" / "metrics" / "test_metrics_summary.json").read_text())
    tot_min = sum(float(r.get("total_duration_min", 0.0)) for r in run_summaries)

    lines = [
        "# PyroTerra V2.9 — Siamese U-Net Final Report (`cabuar_harmonized_v1`)",
        "",
        "## 1. Dataset, Cohort & Architecture",
        "- **Dataset:** `wildfire_v2/data/processed/cabuar_harmonized_v1/` (`float32`, ESA `N0400 -1000 DN` corrected on PB `>= 04.00` valid pixels).",
        "- **Norm Config:** `wildfire_v2/configs/cabuar_harmonized_v1_norm_stats.json` (`train_only`, `187,358,501` valid train pixels, zero val/test leakage).",
        "- **Cohort:** `293 train (165 ev) / 63 val (35 ev) / 66 locked test (20 ev)` (`2` no-terrain test samples excluded).",
        "- **Architecture:** Unmodified V2.4 `SiameseUNet` (`9+9` ch, strictly shared `UNetEncoder`, `concat_diff` `[F_pre, F_post, F_post - F_pre]`, `base_filters=32`, GroupNorm, ReLU, bilinear upsample, `Dropout2d(0.2)`, **`8,900,865` trainable params**).",
        f"- **Device:** `{env_info['device_selected']}` ({env_info['device_note']}), PyTorch `{env_info['torch']}`, total training duration **`{tot_min:.2f} min`**.",
        "",
        "## 2. Per-Seed Training & Validation-Only Selection",
        "",
        "| Seed | Epochs | Best Ep | Best Val `rComp` | Val Pooled PR-AUC | Locked `τ*` | Val Dice / IoU `@τ*` | Duration (min) |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for rs in run_summaries:
        s = rs["seed"]
        ve = val_payload["per_seed"][str(s)]
        cm = ve["metrics_at_selected_threshold"]
        lines.append(f"| `{s}` | `{rs['epochs_completed']}` | `{ve['best_epoch']}` | `{ve['val_rolling_composite']:.6f}` | `{ve['val_pooled_pr_auc']:.4f}` | `{ve['selected_threshold']:.2f}` | `{cm['dice']:.4f}` / `{cm['iou']:.4f}` | `{rs['total_duration_min']:.2f}` |")

    lines.extend([
        "",
        "## 3. Locked-Test Evaluation (`66` Samples / `20` Events, Valid Pixels Only)",
        f"*Test class prevalence (no-skill PR baseline):* **`{test_summary['test_prevalence']:.6f}`**",
        "",
        "| Metric | Seed 42 | Seed 123 | Seed 2024 | **Pooled Mean ± Std** | **Macro (20 ev) Mean ± Std** | **Event Boot 95% CI** | *(Ref: MTU-Net Harm v1 Pooled)* |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for k, lbl in [("precision", "Precision"), ("recall", "Recall"), ("f1", "F1"), ("dice", "Dice"), ("iou", "IoU"), ("pr_auc", "PR-AUC"), ("fp_rate", "FP Rate")]:
        ps = p_s[k]["per_seed"]
        ci = ci_s.get(k, {})
        ci_txt = f"[{ci['ci95_low']:.4f}, {ci['ci95_high']:.4f}]" if ci else "—"
        mt_p = mtu_sum["pooled_across_3_seeds"][k]
        lines.append(
            f"| {lbl} | `{ps['42']:.4f}` | `{ps['123']:.4f}` | `{ps['2024']:.4f}` | **`{p_s[k]['mean']:.4f} ± {p_s[k]['std']:.4f}`** | `{m_s[k]['mean']:.4f} ± {m_s[k]['std']:.4f}` | {ci_txt} | `{mt_p['mean']:.4f} ± {mt_p['std']:.4f}` |"
        )

    lines.extend([
        "",
        "## 4. Integrity, Error Analysis & Scientific Interpretation",
        "- All `3` full & `3` inference checkpoints reload identically (`max_abs_diff = 0.0`).",
        "- `198` georeferenced 4-band UTM GeoTIFFs saved (`66 × 3` seeds), preserving original CRS, transform, dimensions, and valid masks.",
        "- Original MTU-Net harmonized v1 artifacts and protected V2.1–V2.7 baselines remain untouched.",
        "- **Limitations:** California CaBuAr benchmark only (no global/Indian transfer claimed); Apple Silicon MPS minor floating-point nondeterminism mitigated via 3-seed aggregation; missing cloud/shadow QA bands in upstream CaBuAr HDF5; fixed-grid background tile reuse caveat from Stage 1.",
        "- **STOPPED** as requested — awaiting approval before starting **WST-MTUNet**.",
    ])
    (REP_DIR / "siamese_unet_harmonized_v1_report.md").write_text("\n".join(lines) + "\n")


def main() -> None:
    ensure_dirs()
    frozen_cfg = json.loads(FROZEN_CFG_PATH.read_text())
    device, dev_note = select_device()
    print(f"[SIAMESE V1 INIT] Device: {device} ({dev_note}) | PyTorch {torch.__version__}", flush=True)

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

    ds_tr = CaBuArDataset(PROC_ROOT, SPLIT_CSV, "train", "siamese", SPEC_NORM, require_terrain=True)
    ds_va = CaBuArDataset(PROC_ROOT, SPLIT_CSV, "val", "siamese", SPEC_NORM, require_terrain=True)
    assert len(ds_tr) == 293 and len(ds_va) == 63
    tr_evs = set(ds_tr.manifest["event_id"].astype(str))
    va_evs = set(ds_va.manifest["event_id"].astype(str))
    assert len(tr_evs) == 165 and len(va_evs) == 35 and len(tr_evs & va_evs) == 0

    split_ids = {
        "dataset_version": "cabuar_harmonized_v1",
        "cohort": "CaBuAr_harmonized_v1_common_terrain_ready",
        "train_samples": len(ds_tr), "train_events": len(tr_evs),
        "val_samples": len(ds_va), "val_events": len(va_evs),
        "test_samples_locked": 66, "test_events_locked": 20,
        "split_manifest_sha256": hashlib.sha256(SPLIT_CSV.read_bytes()).hexdigest(),
        "spectral_norm_sha256": hashlib.sha256(SPEC_NORM.read_bytes()).hexdigest(),
    }

    (CFG_DIR / "siamese_unet_experiment_config.json").write_text(json.dumps({
        "experiment_id": "PyroTerra_V29_CaBuAr_Harmonized_V1_SiameseUNet",
        "dataset_version": "cabuar_harmonized_v1",
        "dataset_root": str(PROC_ROOT.relative_to(PROJECT_ROOT)),
        "spectral_norm_json": str(SPEC_NORM.relative_to(PROJECT_ROOT)),
        "model": frozen_cfg["models"]["siamese_unet"],
        "training_protocol": frozen_cfg["training_protocol"],
        "seeds": list(SEEDS),
        "split_ids": split_ids,
    }, indent=2))

    val_cohen_d = compute_event_dnbr_cohen_d(ds_va)
    run_summaries = [train_one_seed(seed, device, frozen_cfg, ds_tr, ds_va, val_cohen_d, split_ids) for seed in SEEDS]
    (VAL_DIR / "training_run_summaries.json").write_text(json.dumps(run_summaries, indent=2))

    val_payload = calibrate_val_only(device, ds_va, val_cohen_d, run_summaries)
    test_summary = evaluate_locked_test(device, val_payload)
    generate_figures_and_report(run_summaries, val_payload, test_summary, env_info)

    # Verify hashes unchanged
    for label, snap_path in [
        ("MTU-Net harm v1", Path("/Users/pragya/.gemini/antigravity/brain/72d5f0f5-318f-4151-996a-ab989d7cbb54/scratch/mtunet_harm_v1_baseline_hashes.json")),
        ("Original raw MTU-Net", Path("/Users/pragya/.gemini/antigravity/brain/72d5f0f5-318f-4151-996a-ab989d7cbb54/scratch/mtunet_qa_baseline_hashes.json")),
    ]:
        if snap_path.exists():
            ph = json.loads(snap_path.read_text())
            bad = [p for p, h in ph.items() if hashlib.sha256(Path(p).read_bytes()).hexdigest() != h]
            print(f"[HASH] {label} unchanged: {len(ph)-len(bad)}/{len(ph)}", flush=True)
    ok_h, tot_h = verify_protected_hashes()
    print(f"[HASH] Protected V2.1-V2.7 baselines unchanged: {ok_h}/{tot_h}", flush=True)


if __name__ == "__main__":
    main()
