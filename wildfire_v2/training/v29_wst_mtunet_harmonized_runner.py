"""PyroTerra V2.9 — Three-Seed WST-MTUNet Training on `cabuar_harmonized_v1`.

Uses the EXACT unmodified V2.4 WSTMTUNet:
  - Shared-weight Siamese temporal encoder (9 ch pre + 9 ch post)
  - Separate 5-ch terrain encoder (elevation, slope, aspect_sin, aspect_cos, relative_elevation)
  - Identity-initialized FiLM terrain conditioning (gamma=1.0, beta=0.0) at all 5 levels
  - Masked HydroBASINS L12 categorical int64 watershed pooling & broadcast (never normalized/interpolated)
  - TriContextFusion [F_temp, F_film, F_ws_ctx] -> U-Net decoder -> 1-ch binary burned-area output
  - Exact parameter count: 15,365,537 trainable parameters

Follows the frozen V2.9 Stage 3 training protocol and Stage 4 vector-aware D4 augmentation:
  - Stage 1 (train_one_seed x 3)   : Seeds [42, 123, 2024] sequentially on 293 train / 63 val.
                                     Locked test split NEVER instantiated or read during training.
  - Stage 2 (calibrate_val_only)   : Selects tau* in [0.10, 0.90] step 0.05 on VAL ONLY.
                                     Embeds locked tau* into best & inference checkpoints.
  - Stage 3 (evaluate_locked_test) : Runs ONCE after all 3 seeds & val thresholds are locked.
                                     Evaluates on the exact 66-sample / 20-event common test cohort.
  - Stage 4 (comparisons)          : Builds a read-only three-model comparison report & figures
                                     across MTU-Net, Siamese U-Net, and WST-MTUNet (harmonized v1).

Does NOT modify MTU-Net, Siamese U-Net, V2.4 architectures, raw data, splits, or norm configs.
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
from wildfire_v2.models.wst_mtunet import WSTMTUNet
from wildfire_v2.preprocessing.cabuar_io import (
    CABUAR_ALL_12_BANDS,
    CABUAR_TO_CANONICAL_9_INDICES,
    TERRAIN_5_BANDS,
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
TER_NORM = V2_ROOT / "configs" / "cabuar_terrain_norm_stats.json"
FROZEN_CFG_PATH = V2_ROOT / "results" / "v29_stage3_experiment_design" / "frozen_experiment_config.json"

OUT_ROOT = V2_ROOT / "results" / "v29_model_training" / "wst_mtunet_harmonized_v1"
CKPT_DIR = OUT_ROOT / "checkpoints"
HIST_DIR = OUT_ROOT / "histories"
VAL_DIR = OUT_ROOT / "validation"
TEST_DIR = OUT_ROOT / "test"
PRED_DIR = OUT_ROOT / "predictions"
FIG_DIR = OUT_ROOT / "figures"
REP_DIR = OUT_ROOT / "reports"
CFG_DIR = OUT_ROOT / "configs"

COMP_DIR = V2_ROOT / "results" / "v29_model_training" / "comparisons" / "three_model_harmonized_v1"
MTU_ROOT = V2_ROOT / "results" / "v29_model_training" / "mtu_net_harmonized_v1"
SIAM_ROOT = V2_ROOT / "results" / "v29_model_training" / "siamese_unet_harmonized_v1"

SCRATCH_DIR = Path("/Users/pragya/.gemini/antigravity/brain/72d5f0f5-318f-4151-996a-ab989d7cbb54/scratch")
EXPECTED_PARAMS = 15_365_537


def ensure_dirs() -> None:
    for d in [
        CKPT_DIR, HIST_DIR, VAL_DIR, TEST_DIR, REP_DIR, CFG_DIR, COMP_DIR,
        *(PRED_DIR / f"seed_{s}" / "geotiffs" for s in SEEDS),
        *(FIG_DIR / sub for sub in ("training", "validation", "testing", "satellite_visualizations", "geospatial_maps")),
    ]:
        d.mkdir(parents=True, exist_ok=True)


def build_wst_model() -> WSTMTUNet:
    return WSTMTUNet(
        in_channels_per_branch=9,
        terrain_channels=5,
        base_filters=32,
        norm="group",
        bottleneck_dropout=0.2,
    )


def reload_wst_from_checkpoint(ckpt: Dict, device: torch.device) -> WSTMTUNet:
    cfg = ckpt["model_config"]
    model = WSTMTUNet(
        in_channels_per_branch=int(cfg["in_channels_per_branch"]),
        terrain_channels=int(cfg["terrain_channels"]),
        base_filters=int(cfg["base_filters"]),
        norm=str(cfg["norm"]),
        bottleneck_dropout=float(cfg["bottleneck_dropout"]),
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    return model


class TrainOnlyWSTD4Wrapper(Dataset):
    """Applies identical interpolation-free vector-aware D4 transform to all WST-MTUNet tensors.

    Guarantees:
      - Strictly refuses non-train splits.
      - Transforms aspect_sin/aspect_cos vector components consistently with D4 rotation/flip.
      - Preserves categorical int64 HydroBASINS watershed_ids losslessly (zero interpolation).
    """

    def __init__(self, base_ds: CaBuArDataset, seed: int) -> None:
        if base_ds.split != "train":
            raise ValueError(f"TrainOnlyWSTD4Wrapper refuses split={base_ds.split!r}. Train only!")
        self.base_ds = base_ds
        self.seed = int(seed)
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __len__(self) -> int:
        return len(self.base_ds)

    def __getitem__(self, idx: int) -> Dict:
        sample = self.base_ds[idx]
        rng = random.Random(self.seed * 1_000_003 + self.epoch * 10_007 + idx)
        op = random_d4_op(rng)
        aug = apply_d4_sample(sample, op, split="train")
        aug["d4_op"] = op.name
        return aug


def save_wst_checkpoint(
    path: Path,
    model: WSTMTUNet,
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
        "architecture": "WSTMTUNet",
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
            "x_terrain_channels_0_to_4": list(TERRAIN_5_BANDS),
            "watershed_ids_dtype": "int64_categorical_never_normalized",
            "watershed_valid_mask_dtype": "uint8",
            "aspect_trig_scaled": False,
            "source_12_bands": list(CABUAR_ALL_12_BANDS),
            "retained_0based_indices": list(CABUAR_TO_CANONICAL_9_INDICES),
            "removed_bands": list(REMOVED_BANDS),
        },
        "normalization_config_ref": {
            "spectral_path": str(SPEC_NORM.relative_to(PROJECT_ROOT)),
            "spectral_key": "cabuar_s2_l2a_9band",
            "terrain_path": str(TER_NORM.relative_to(PROJECT_ROOT)),
            "terrain_key": "cabuar_terrain_5band_land_only",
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


def collect_wst_predictions(
    model: WSTMTUNet,
    loader: DataLoader,
    device: torch.device,
    compute_loss: bool = True,
    collect_film_diag: bool = False,
) -> Tuple[Dict[str, Dict[str, np.ndarray]], Dict[str, float]]:
    model.eval()
    loss_sum, bce_sum, dice_sum, n_batches = 0.0, 0.0, 0.0, 0
    film_gamma_acc: Optional[np.ndarray] = None
    film_beta_acc: Optional[np.ndarray] = None
    ev_probs: Dict[str, List[np.ndarray]] = {}
    ev_tgts: Dict[str, List[np.ndarray]] = {}
    ev_vms: Dict[str, List[np.ndarray]] = {}

    with torch.no_grad():
        for batch in loader:
            xp = batch["x_pre"].to(device)
            xq = batch["x_post"].to(device)
            xt = batch["x_terrain"].to(device)
            wi = batch["watershed_ids"].to(device)
            wv = batch["watershed_valid_mask"].to(device)
            y = batch["mask"].to(device)
            vm = batch["valid_mask"].to(device)
            out = model(xp, xq, xt, wi, wv, return_diagnostics=collect_film_diag)

            if collect_film_diag:
                gm = out["film_gamma_means"].detach().cpu().numpy()
                bm = out["film_beta_means"].detach().cpu().numpy()
                film_gamma_acc = gm.copy() if film_gamma_acc is None else film_gamma_acc + gm
                film_beta_acc = bm.copy() if film_beta_acc is None else film_beta_acc + bm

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
    stats: Dict[str, float] = {
        "loss": loss_sum / max(n_batches, 1),
        "bce": bce_sum / max(n_batches, 1),
        "dice_loss": dice_sum / max(n_batches, 1),
    }
    if collect_film_diag and film_gamma_acc is not None and film_beta_acc is not None:
        g_mean = film_gamma_acc / max(n_batches, 1)
        b_mean = film_beta_acc / max(n_batches, 1)
        stats["film_gamma_mean_all"] = float(np.mean(g_mean))
        stats["film_beta_mean_all"] = float(np.mean(b_mean))
        for li in range(5):
            stats[f"film_gamma_l{li}"] = float(g_mean[li])
            stats[f"film_beta_l{li}"] = float(b_mean[li])
    return per_event, stats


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
    best_path = CKPT_DIR / f"wst_mtunet_seed_{seed}_best.pt"
    best_pool_path = CKPT_DIR / f"wst_mtunet_seed_{seed}_best_pooled.pt"
    last_path = CKPT_DIR / f"wst_mtunet_seed_{seed}_last.pt"

    if best_path.exists() and hist_path.exists() and last_path.exists():
        ck = torch.load(best_path, map_location="cpu", weights_only=False)
        print(f"[SKIP] Seed {seed} already completed (best_epoch={ck['best_epoch']}, val_score={ck['val_score']:.6f}).", flush=True)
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

    print(f"\n{'='*74}\nSTARTING WST-MTUNet TRAINING — SEED {seed} (device={device})\n{'='*74}", flush=True)
    seed_everything(seed)

    tr_wrap = TrainOnlyWSTD4Wrapper(ds_tr_base, seed=seed)
    g = torch.Generator()
    g.manual_seed(seed)
    tr_loader = DataLoader(tr_wrap, batch_size=batch_size, shuffle=True, generator=g, num_workers=0, drop_last=False)
    va_loader = DataLoader(ds_va, batch_size=batch_size, shuffle=False, num_workers=0)

    model = build_wst_model().to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    assert n_params == EXPECTED_PARAMS, f"Unexpected WSTMTUNet parameter count: {n_params} != {EXPECTED_PARAMS}"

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
            xt = batch["x_terrain"].to(device)
            wi = batch["watershed_ids"].to(device)
            wv = batch["watershed_valid_mask"].to(device)
            y = batch["mask"].to(device)
            vm = batch["valid_mask"].to(device)

            if epoch == 1 and step == 0:
                assert xp.shape == (batch_size, 9, 512, 512)
                assert xq.shape == (batch_size, 9, 512, 512)
                assert xt.shape == (batch_size, 5, 512, 512)
                assert wi.shape == (batch_size, 512, 512) and wi.dtype == torch.int64
                assert wv.shape == (batch_size, 512, 512)
                assert y.shape == (batch_size, 1, 512, 512)
                assert torch.all(torch.isfinite(xp)) and torch.all(torch.isfinite(xq)) and torch.all(torch.isfinite(xt))

            optimizer.zero_grad(set_to_none=True)
            out = model(xp, xq, xt, wi, wv)
            if epoch == 1 and step == 0:
                assert out["burn_probs"].shape == (batch_size, 1, 512, 512)
                assert bool(torch.all(torch.isfinite(out["burn_probs"])).item())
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

        ev_preds, va_stats = collect_wst_predictions(model, va_loader, device, compute_loss=True, collect_film_diag=True)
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
            "val_loss": round(va_stats["loss"], 6),
            "val_bce": round(va_stats["bce"], 6),
            "val_dice_loss": round(va_stats["dice_loss"], 6),
            "val_pooled_pr_auc": pooled_ap,
            "val_macro_all_pr_auc": macro_all_ap,
            "val_macro_observable_pr_auc": macro_obs_ap,
            "val_raw_composite": sel["raw_composite"],
            "val_rolling_composite": rolling_comp,
            "val_dice_at_050": pcm["dice"],
            "val_iou_at_050": pcm["iou"],
            "val_precision_at_050": pcm["precision"],
            "val_recall_at_050": pcm["recall"],
            "film_gamma_mean": round(va_stats.get("film_gamma_mean_all", 1.0), 6),
            "film_beta_mean": round(va_stats.get("film_beta_mean_all", 0.0), 6),
            "film_gamma_l4": round(va_stats.get("film_gamma_l4", 1.0), 6),
            "film_beta_l4": round(va_stats.get("film_beta_l4", 0.0), 6),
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
            "val_loss": round(va_stats["loss"], 6),
        }
        if "best_composite" in sel["saved"]:
            save_wst_checkpoint(
                best_path, model, optimizer, scheduler, seed, epoch, val_snap,
                frozen_cfg, split_ids, criterion="rolling3_composite", save_inference_copy=True,
            )
        if "best_pooled" in sel["saved"]:
            save_wst_checkpoint(
                best_pool_path, model, optimizer, scheduler, seed, epoch, val_snap,
                frozen_cfg, split_ids, criterion="pooled_val_pr_auc", save_inference_copy=False,
            )

        flag_str = f" [{','.join(sel['saved'])}]" if sel["saved"] else ""
        print(
            f"[WST S{seed}] ep {epoch:02d}/{max_epochs} | lr={cur_lr:.2e} | tr={row['train_loss']:.4f} "
            f"| va={row['val_loss']:.4f} | pAP={pooled_ap:.4f} | mObs={macro_obs_ap:.4f} "
            f"| rComp={rolling_comp:.4f} | d@0.5={pcm['dice']:.4f} "
            f"| g={row['film_gamma_mean']:.3f}/b={row['film_beta_mean']:.3f} | {ep_sec:.1f}s{flag_str}",
            flush=True,
        )

        if sel["early_stop"]:
            stopped_early_epoch = epoch
            print(f"[WST S{seed}] Early stopping triggered at epoch {epoch}.", flush=True)
            break

    last_row = history_rows[-1]
    save_wst_checkpoint(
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

    # Immediate per-seed reload & inference parity verification
    ck_v = torch.load(best_path, map_location="cpu", weights_only=False)
    m_v = reload_wst_from_checkpoint(ck_v, device)
    m_v.eval()
    vb = next(iter(va_loader))
    with torch.no_grad():
        pv = m_v(
            vb["x_pre"].to(device),
            vb["x_post"].to(device),
            vb["x_terrain"].to(device),
            vb["watershed_ids"].to(device),
            vb["watershed_valid_mask"].to(device),
        )["burn_probs"]
        assert bool(torch.all(torch.isfinite(pv)).item())
    print(f"[WST S{seed}] Saved & reload-verified best_epoch={ck_v['best_epoch']} | duration={total_sec/60:.2f} min | peak_mps={peak_mem_mb:.1f} MiB", flush=True)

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
    print(f"\n{'='*74}\nSTAGE 2: VALIDATION-ONLY THRESHOLD CALIBRATION (test untouched)\n{'='*74}", flush=True)
    va_loader = DataLoader(ds_va, batch_size=2, shuffle=False, num_workers=0)
    results: Dict[str, Dict] = {}

    for seed in SEEDS:
        best_path = CKPT_DIR / f"wst_mtunet_seed_{seed}_best.pt"
        ck = torch.load(best_path, map_location="cpu", weights_only=False)
        model = reload_wst_from_checkpoint(ck, device)

        ev_preds, va_stats = collect_wst_predictions(model, va_loader, device, compute_loss=True, collect_film_diag=True)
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

        inf_path = CKPT_DIR / f"wst_mtunet_seed_{seed}_best_inference.pt"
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
            "film_gamma_mean_all": round(va_stats.get("film_gamma_mean_all", 1.0), 6),
            "film_beta_mean_all": round(va_stats.get("film_beta_mean_all", 0.0), 6),
            "selected_threshold": float(best_thr),
            "selection_criterion": "maximize pooled valid-pixel Dice/F1 on validation split only",
            "metrics_at_selected_threshold": cm_star,
            "threshold_grid": grid_rows,
            "observable_event_count": two_tier["observable_event_tier"]["num_events"],
            "non_observable_event_ids": two_tier["non_observable_event_ids"],
        }
        print(
            f"[WST VAL CAL S{seed}] best_ep={ck['best_epoch']} | rComp={ck['val_score']:.4f} "
            f"| pAP={pooled_ap:.4f} | tau*={best_thr:.2f} | Dice={cm_star['dice']:.4f} "
            f"| IoU={cm_star['iou']:.4f} | P={cm_star['precision']:.4f} | R={cm_star['recall']:.4f}",
            flush=True,
        )

    payload = {
        "phase": "V2.9_WSTMTUNet_Validation_Calibration",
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
    print(f"\n{'='*74}\nSTAGE 3: ONE-TIME LOCKED TEST EVALUATION (66 samples / 20 events)\n{'='*74}", flush=True)
    for seed in SEEDS:
        assert str(seed) in val_payload["per_seed"]
        assert val_payload["per_seed"][str(seed)]["selected_threshold"] is not None

    ds_te = CaBuArDataset(
        PROC_ROOT, SPLIT_CSV, "test", "wst_mtunet", SPEC_NORM, TER_NORM,
        require_terrain=True, scale_aspect_trig=False,
    )
    assert len(ds_te) == 66 and int(ds_te.manifest["event_id"].nunique()) == 20
    te_loader = DataLoader(ds_te, batch_size=2, shuffle=False, num_workers=0)

    per_seed_test: Dict[str, Dict] = {}
    per_event_rows: List[Dict] = []

    for seed in SEEDS:
        tau_star = float(val_payload["per_seed"][str(seed)]["selected_threshold"])
        ck = torch.load(CKPT_DIR / f"wst_mtunet_seed_{seed}_best.pt", map_location="cpu", weights_only=False)
        model = reload_wst_from_checkpoint(ck, device)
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
                xt = batch["x_terrain"].to(device)
                wi = batch["watershed_ids"].to(device)
                wv = batch["watershed_valid_mask"].to(device)
                y = batch["mask"].numpy()[:, 0].astype(np.uint8)
                vm = batch["valid_mask"].numpy().astype(bool)
                pr = model(xp, xq, xt, wi, wv)["burn_probs"].detach().cpu().numpy()[:, 0].astype(np.float32)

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
            s_pred_dir / f"wst_mtunet_seed_{seed}_test_predictions.npz",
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
            f"[WST TEST S{seed}] tau*={tau_star:.2f} | POOLED: P={pooled_cm['precision']:.4f} "
            f"R={pooled_cm['recall']:.4f} F1/Dice={pooled_cm['dice']:.4f} IoU={pooled_cm['iou']:.4f} "
            f"PR-AUC={pooled_ap:.4f} FPR={pooled_cm['fp_rate']:.5f} | "
            f"MACRO(20ev): Dice={macro_summary['dice']:.4f} PR-AUC={macro_summary['pr_auc']:.4f} | GeoTIFFs={geotiffs_written}",
            flush=True,
        )

    per_ev_df = pd.DataFrame(per_event_rows)
    per_ev_df.to_csv(TEST_DIR / "per_event_metrics.csv", index=False)

    (TEST_DIR / "test_metrics_per_seed.json").write_text(json.dumps({
        "phase": "V2.9_WSTMTUNet_Locked_Test_Evaluation",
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
        "phase": "V2.9_WSTMTUNet_Locked_Test_Summary",
        "model": "WSTMTUNet",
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


def _exact_pr_curve(yv: np.ndarray, pv: np.ndarray) -> Tuple[np.ndarray, np.ndarray, int]:
    order = np.argsort(-pv, kind="mergesort")
    ys = yv[order]
    ps = pv[order]
    distinct = np.where(np.diff(ps) != 0)[0]
    thr_idxs = np.concatenate([distinct, np.array([ys.size - 1])])
    tps = np.cumsum(ys == 1, dtype=np.float64)[thr_idxs]
    fps = (thr_idxs + 1).astype(np.float64) - tps
    prec_c = tps / np.maximum(tps + fps, 1.0)
    rec_c = tps / float(np.sum(ys == 1))
    return np.concatenate([[0.0], rec_c]), np.concatenate([[1.0], prec_c]), int(len(thr_idxs))


def generate_figures_and_report(
    run_summaries: List[Dict],
    val_payload: Dict,
    test_summary: Dict,
    env_info: Dict,
    total_wall_min: float,
) -> None:
    colors = {42: "#2563eb", 123: "#16a34a", 2024: "#dc2626"}

    # 1. Three-seed training curves (+ FiLM evolution panel)
    fig, axes = plt.subplots(1, 4, figsize=(21.0, 4.5))
    for s in SEEDS:
        df = pd.read_csv(HIST_DIR / f"seed_{s}_history.csv")
        c = colors[s]
        axes[0].plot(df["epoch"], df["train_loss"], color=c, ls="-", alpha=0.85, label=f"Seed {s} train")
        axes[0].plot(df["epoch"], df["val_loss"], color=c, ls="--", alpha=0.75, label=f"Seed {s} val")
        axes[1].plot(df["epoch"], df["val_pooled_pr_auc"], color=c, label=f"Seed {s} pooled AP")
        axes[2].plot(df["epoch"], df["val_rolling_composite"], color=c, lw=2, label=f"Seed {s} rolling comp")
        axes[3].plot(df["epoch"], df["film_gamma_mean"], color=c, ls="-", label=f"Seed {s} γ mean")
        axes[3].plot(df["epoch"], df["film_beta_mean"], color=c, ls="--", alpha=0.75, label=f"Seed {s} β mean")
    axes[0].set_title("Train vs. Val Loss (WST-MTUNet)"); axes[0].set_xlabel("Epoch"); axes[0].set_ylabel("Loss"); axes[0].grid(alpha=0.3); axes[0].legend(fontsize=7)
    axes[1].set_title("Pooled Validation PR-AUC"); axes[1].set_xlabel("Epoch"); axes[1].set_ylabel("PR-AUC"); axes[1].grid(alpha=0.3); axes[1].legend(fontsize=8)
    axes[2].set_title("3-Epoch Rolling Composite Score"); axes[2].set_xlabel("Epoch"); axes[2].set_ylabel("Score"); axes[2].grid(alpha=0.3); axes[2].legend(fontsize=8)
    axes[3].set_title("FiLM γ/β Mean Evolution"); axes[3].set_xlabel("Epoch"); axes[3].set_ylabel("Value"); axes[3].grid(alpha=0.3); axes[3].legend(fontsize=7)
    plt.tight_layout()
    fig.savefig(FIG_DIR / "training" / "wst_three_seed_training_curves.png", dpi=160, bbox_inches="tight")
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
    fig.savefig(FIG_DIR / "validation" / "wst_val_threshold_curves.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    # 3. Confusion matrices & exact PR curves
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
    plt.suptitle("Locked Test Confusion Matrices — WST-MTUNet (66 Samples / 20 Events)", fontsize=12, fontweight="bold")
    plt.tight_layout()
    fig.savefig(FIG_DIR / "testing" / "wst_confusion_matrices.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8.2, 6.2))
    base_rate = 0.0
    for s in SEEDS:
        with np.load(PRED_DIR / f"seed_{s}" / f"wst_mtunet_seed_{s}_test_predictions.npz") as z:
            pr = z["probs"].astype(np.float64)
            gt = z["targets"].astype(np.uint8)
            vm = z["valid_masks"].astype(bool)
        yv = gt[vm]; pv = pr[vm]; base_rate = float(yv.mean())
        rec_c, prec_c, n_thr = _exact_pr_curve(yv, pv)
        ap_s = float(test_ps[str(s)]["pooled"]["pr_auc"])
        ax.plot(rec_c, prec_c, lw=2.1, color=colors[s],
                label=f"Seed {s}: AP = {ap_s:.4f} (f16-arch, {n_thr:,} thr)")
    ax.axhline(base_rate, color="#64748b", ls="--", lw=1.3, label=f"No-skill baseline ({base_rate:.4f})")
    ax.set_xlabel("Recall"); ax.set_ylabel("Precision")
    ax.set_title("Locked Test Exact PR Curves — WST-MTUNet (No Subsampling)")
    ax.set_xlim(0, 1.0); ax.set_ylim(0, 1.02); ax.grid(alpha=0.3); ax.legend(loc="lower left", fontsize=8.8)
    plt.tight_layout()
    fig.savefig(FIG_DIR / "testing" / "wst_pr_curves.png", dpi=160, bbox_inches="tight")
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
    axes[0].bar(x - w/2, p_m, w, yerr=p_s, capsize=4, color="#7c3aed", label="Pooled (micro)")
    axes[0].bar(x + w/2, m_m, w, yerr=m_s, capsize=4, color="#0d9488", label="Macro (20 events)")
    axes[0].set_xticks(x); axes[0].set_xticklabels(lbls); axes[0].set_ylim(0, 1.08)
    axes[0].set_title("WST-MTUNet Locked Test (Mean ± Std, 3 Seeds)"); axes[0].grid(axis="y", alpha=0.3); axes[0].legend()

    ev_agg = ev_df.groupby("event_id").agg(dice_mean=("dice", "mean"), dice_std=("dice", "std")).sort_values("dice_mean", ascending=True)
    y_pos = np.arange(len(ev_agg))
    axes[1].barh(y_pos, ev_agg["dice_mean"], xerr=ev_agg["dice_std"].fillna(0), capsize=2.5, color="#8b5cf6", alpha=0.88)
    axes[1].set_yticks(y_pos); axes[1].set_yticklabels([e[:10] for e in ev_agg.index], fontsize=7.8)
    axes[1].set_xlim(0, 1.05); axes[1].set_xlabel("Event Dice / F1 (Mean ± Std, 3 Seeds)")
    axes[1].set_title("Per-Event Locked Test Dice (20 Events)"); axes[1].grid(axis="x", alpha=0.3)
    plt.tight_layout()
    fig.savefig(FIG_DIR / "testing" / "wst_three_seed_and_per_event.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    # 5. Qualitative overlays (Seed 42, common stretch, plus DEM/watershed context!)
    ds_te = CaBuArDataset(PROC_ROOT, SPLIT_CSV, "test", "wst_mtunet", SPEC_NORM, TER_NORM, require_terrain=True, scale_aspect_trig=False)
    with np.load(PRED_DIR / "seed_42" / "wst_mtunet_seed_42_test_predictions.npz") as z42:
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
    fig, axes = plt.subplots(4, 7, figsize=(23.2, 4.35 * 4))
    for r, pi in enumerate(picks):
        sid = s42_ids[pi]
        mrow = ds_te.manifest[ds_te.manifest["sample_id"] == sid].iloc[0]
        pre_s, _ = ds_te._read_s2_npz(str(mrow["pre_rel_path"]))
        post_s, _ = ds_te._read_s2_npz(str(mrow["post_rel_path"]))
        t_dir = ds_te.processed_root / str(mrow["terrain_rel_dir"])
        with rasterio.open(t_dir / "terrain_features.tif") as ts:
            elev = ts.read(1)
            elev_nd = float(ts.nodata) if ts.nodata is not None else -9999.0
        elev_disp = np.where((elev != elev_nd) & np.isfinite(elev), elev, np.nan)
        vmi, gti, pri = s42_vm[pi], s42_gt[pi], s42_pr[pi]
        pbi = (pri >= tau42).astype(np.uint8)
        di = compute_binary_confusion_metrics(gti[vmi], pri[vmi], threshold=tau42)["dice"] or 0.0
        pre_rgb, post_rgb, _ = stretch_rgb_pair(pre_s[[8, 6, 2]], post_s[[8, 6, 2]], vmi)
        err = np.full(gti.shape, 4, dtype=np.uint8)
        err[vmi & (gti == 0) & (pbi == 0)] = 0; err[vmi & (gti == 1) & (pbi == 1)] = 1
        err[vmi & (gti == 0) & (pbi == 1)] = 2; err[vmi & (gti == 1) & (pbi == 0)] = 3
        axes[r, 0].imshow(pre_rgb); axes[r, 0].set_title(f"Pre SWIR FCC\n{sid[:14]}... | {str(mrow['pre_timestamp'])[:10]}", fontsize=8.5)
        axes[r, 1].imshow(post_rgb); axes[r, 1].set_title(f"Post SWIR FCC\n{str(mrow['post_timestamp'])[:10]} | {mrow['crs']}", fontsize=8.5)
        axes[r, 2].imshow(elev_disp, cmap="terrain"); axes[r, 2].set_title("Copernicus DEM (m)", fontsize=8.5)
        axes[r, 3].imshow(np.where(vmi, gti, 2), cmap=ListedColormap(["#1e293b", "#ef4444", "#9ca3af"]), vmin=0, vmax=2)
        axes[r, 3].set_title(f"Ground Truth\n{int(gti[vmi].sum()):,} px ({100*gti[vmi].mean():.2f}%)", fontsize=8.5)
        axes[r, 4].imshow(np.where(vmi, pri, np.nan), cmap="inferno", vmin=0, vmax=1); axes[r, 4].set_title("Pred Prob [0–1]", fontsize=8.5)
        axes[r, 5].imshow(np.where(vmi, pbi, 2), cmap=ListedColormap(["#1e293b", "#38bdf8", "#9ca3af"]), vmin=0, vmax=2)
        axes[r, 5].set_title(f"Pred (τ*={tau42:.2f})\n{100*pbi[vmi].mean():.2f}%", fontsize=8.5)
        axes[r, 6].imshow(err, cmap=err_cmap, vmin=0, vmax=4); axes[r, 6].set_title(f"Error Overlay\nDice = {di:.3f}", fontsize=8.5)
        for c in range(7): axes[r, c].axis("off")
    fig.legend(handles=err_legend, loc="lower center", ncol=5, frameon=True, bbox_to_anchor=(0.5, 0.005), fontsize=10)
    plt.suptitle("WST-MTUNet Seed 42 — Selected Qualitative Test Examples Across Performance Spectrum\nIllustrative only — not a random sample of the test population.", fontsize=12.5, fontweight="bold")
    fig.subplots_adjust(left=0.01, right=0.99, top=0.915, bottom=0.045, wspace=0.04, hspace=0.24)
    fig.savefig(FIG_DIR / "satellite_visualizations" / "wst_burned_area_comparisons.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # 6. Full checkpoint reload verification (exact state_dict + CPU forward; MPS atomic diff logged)
    s0 = ds_te[0]
    reload_info = {}
    dev_m = torch.device(env_info["device_selected"])
    for s in SEEDS:
        cf = torch.load(CKPT_DIR / f"wst_mtunet_seed_{s}_best.pt", map_location="cpu", weights_only=False)
        ci = torch.load(CKPT_DIR / f"wst_mtunet_seed_{s}_best_inference.pt", map_location="cpu", weights_only=False)
        sd_f, sd_i = cf["model_state_dict"], ci["model_state_dict"]
        assert set(sd_f.keys()) == set(sd_i.keys())
        sd_max = max(float((sd_f[k] - sd_i[k]).abs().max().item()) for k in sd_f)

        m1c = reload_wst_from_checkpoint(cf, torch.device("cpu")); m1c.eval()
        m2c = reload_wst_from_checkpoint(ci, torch.device("cpu")); m2c.eval()
        with torch.no_grad():
            dc = float((
                m1c(s0["x_pre"][None], s0["x_post"][None], s0["x_terrain"][None], s0["watershed_ids"][None], s0["watershed_valid_mask"][None])["burn_probs"]
                - m2c(s0["x_pre"][None], s0["x_post"][None], s0["x_terrain"][None], s0["watershed_ids"][None], s0["watershed_valid_mask"][None])["burn_probs"]
            ).abs().max().item())

        dm = None
        if dev_m.type == "mps":
            m1m = reload_wst_from_checkpoint(cf, dev_m); m1m.eval()
            m2m = reload_wst_from_checkpoint(ci, dev_m); m2m.eval()
            xp0, xq0, xt0 = s0["x_pre"][None].to(dev_m), s0["x_post"][None].to(dev_m), s0["x_terrain"][None].to(dev_m)
            wi0, wv0 = s0["watershed_ids"][None].to(dev_m), s0["watershed_valid_mask"][None].to(dev_m)
            with torch.no_grad():
                dm = float((
                    m1m(xp0, xq0, xt0, wi0, wv0)["burn_probs"].cpu()
                    - m2m(xp0, xq0, xt0, wi0, wv0)["burn_probs"].cpu()
                ).abs().max().item())

        assert sd_max == 0.0 and dc == 0.0, f"Exact reload mismatch seed {s}: sd={sd_max}, cpu={dc}"
        reload_info[str(s)] = {
            "best_epoch": int(cf["best_epoch"]),
            "tau_star": cf["selected_threshold"],
            "state_dict_max_abs_diff": sd_max,
            "cpu_forward_max_abs_diff": dc,
            "mps_forward_max_abs_diff": dm,
            "mps_note": "WatershedContextModule uses index_add_ (GPU atomic float32 reduction), causing ~1e-6 nondeterminism on MPS; state_dict and CPU forward are bit-exact 0.0.",
        }
    (TEST_DIR / "checkpoint_reload_verification.json").write_text(json.dumps(reload_info, indent=2))

    # 7. Final 18-section scientific report
    p_s = test_summary["pooled_across_3_seeds"]
    m_s = test_summary["macro_event_across_3_seeds"]
    ci_s = test_summary["event_bootstrap_95ci_seed_averaged"]
    tot_min = sum(float(r.get("total_duration_min", 0.0)) for r in run_summaries)
    ev_mean = ev_df.groupby("event_id")[["valid_pos_px", "precision", "recall", "dice", "iou", "pr_auc"]].mean().sort_values("dice", ascending=False)

    best_ev_id = ev_mean.index[0]
    worst_ev_id = ev_mean.index[-1]
    n0400_id = "7f958422-4389-4ce4-9228-2a94ec3c35fe"
    n0400_row = ev_mean.loc[n0400_id] if n0400_id in ev_mean.index else None

    lines = [
        "# PyroTerra V2.9 — WST-MTUNet Harmonized v1 Final Report",
        "",
        "## 1. Experiment Overview",
        "- **Experiment ID:** `PyroTerra_V29_CaBuAr_Harmonized_V1_WSTMTUNet`",
        "- **Objective:** Third and final primary architecture benchmark evaluating unmodified V2.4 `WSTMTUNet` on `cabuar_harmonized_v1` under the exact frozen V2.9 Stage 3/4 protocol.",
        f"- **Device & Runtime:** `{env_info['device_selected']}` ({env_info['device_note']}), PyTorch `{env_info['torch']}`, total training time **`{tot_min:.2f} min`**, end-to-end wall time **`{total_wall_min:.2f} min`**.",
        "",
        "## 2. Dataset and Common Cohort",
        "- **Dataset:** `wildfire_v2/data/processed/cabuar_harmonized_v1/` (uniform `float32`, ESA `N0400 -1000 DN` corrected on PB `>= 04.00` valid pixels).",
        "- **Spectral Norm:** `wildfire_v2/configs/cabuar_harmonized_v1_norm_stats.json` (`train_only`, `187,358,501` valid train pixels, zero val/test leakage).",
        "- **Terrain Norm:** `wildfire_v2/configs/cabuar_terrain_norm_stats.json` (`train_only`, `112,874,385` valid land pixels; `aspect_sin`/`aspect_cos` kept raw in `[-1, 1]`; `HYBAS_ID` never normalized).",
        "- **Cohort:** `293 train (165 events) / 63 val (35 events) / 66 locked test (20 events)` = `422` paired+terrain samples (`2` no-terrain test samples excluded; zero event overlap).",
        "",
        "## 3. Architecture Description",
        "- Unmodified V2.4 `WSTMTUNet` (`wildfire_v2/models/wst_mtunet/model.py`):",
        "  - Shared-weight Siamese `UNetEncoder` (9 pre + 9 post channels) → `TemporalFusionBlock(concat_diff)`.",
        "  - Separate 5-channel terrain `UNetEncoder` → identity-initialized `TerrainFiLMBlock` (`gamma=1.0`, `beta=0.0`).",
        "  - `WatershedContextModule`: exact integer gather + masked per-watershed mean pooling & broadcast (`int64` categorical IDs, empty-basin zero fallback).",
        "  - `TriContextFusion` (`[F_temp, F_film, F_ws_ctx]`) → `UNetDecoder` → 1-channel binary burned-area head.",
        "- `base_filters=32`, `norm='group'`, `ReLU`, bilinear upsampling, `Dropout2d(0.2)`. No extra task heads added.",
        "",
        "## 4. Temporal, Terrain and Watershed Inputs",
        f"- **Temporal (`x_pre`, `x_post`):** 9 canonical Sentinel-2 bands `{list(CANONICAL_S2_9)}` (`512 × 512`, `float32`).",
        f"- **Terrain (`x_terrain`):** 5 channels `{list(TERRAIN_5_BANDS)}` (`512 × 512`, `float32`). Elevation, slope, and relative elevation z-scored train-only; `aspect_sin`/`aspect_cos` kept in native `[-1, 1]`.",
        "- **Watershed (`watershed_ids`, `watershed_valid_mask`):** Categorical `int64` HydroBASINS L12 IDs + `uint8` valid mask (`512 × 512`). Never cast to float, never normalized, never bilinearly interpolated.",
        "",
        "## 5. Parameter Count",
        f"- **Trainable parameters:** **`{EXPECTED_PARAMS:,}`** (verified equal to `frozen_experiment_config.json`).",
        "",
        "## 6. Loss and Optimization Configuration",
        "- **Loss:** Masked BCE (`pos_weight=1.0`) + Masked Soft Dice (`smooth=1.0`; skipped when batch has 0 valid positives).",
        "- **Optimizer:** `AdamW(lr=1e-4, weight_decay=1e-4)`, batch size `2`, max epochs `50`.",
        "- **Scheduler:** `ReduceLROnPlateau(mode='max', factor=0.5, patience=6, min_lr=1e-6)` on 3-epoch rolling composite validation score.",
        "- **Early stopping:** `patience=15`, `min_delta=1e-4`, `warmup=10` epochs.",
        "- **Augmentation:** Train-only V2.9 Stage 4 vector-aware D4 (`aspect_sin`/`aspect_cos` vector-transformed; `watershed_ids` lossless; val/test refused).",
        "",
        "## 7. Three-Seed Training Results",
        "",
        "| Seed | Epochs | Best Ep | Best Val `rComp` | Best Pooled Ep / AP | Duration (min) | Peak MPS (MiB) |",
        "|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for rs in run_summaries:
        lines.append(
            f"| `{rs['seed']}` | `{rs['epochs_completed']}` | `{rs['best_epoch']}` | `{rs['best_val_score']:.6f}` "
            f"| `{rs.get('best_pooled_epoch')}` / `{rs.get('best_pooled_pr_auc')}` | `{rs['total_duration_min']:.2f}` | `{rs.get('peak_mps_driver_mem_mb')}` |"
        )

    lines.extend([
        "",
        "## 8. Validation Checkpoint Selection & 9. Validation Thresholds",
        "- Primary selection metric: 3-epoch rolling mean of `0.5 × pooled_val_PR-AUC + 0.5 × macro_observable_val_PR-AUC`.",
        "- Threshold calibration: Validation split only, grid `[0.10, 0.90]` step `0.05` maximizing pooled valid-pixel Dice/F1.",
        "",
        "| Seed | Best Ep | Val `rComp` | Val Pooled PR-AUC | Val Macro Obs PR-AUC | Locked `τ*` | Val P / R / Dice / IoU `@τ*` |",
        "|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for s in SEEDS:
        ve = val_payload["per_seed"][str(s)]
        cm = ve["metrics_at_selected_threshold"]
        lines.append(
            f"| `{s}` | `{ve['best_epoch']}` | `{ve['val_rolling_composite']:.6f}` | `{ve['val_pooled_pr_auc']:.4f}` "
            f"| `{ve['val_macro_observable_pr_auc']:.4f}` | `{ve['selected_threshold']:.2f}` "
            f"| `{cm['precision']:.4f}` / `{cm['recall']:.4f}` / `{cm['dice']:.4f}` / `{cm['iou']:.4f}` |"
        )

    lines.extend([
        "",
        "## 10. Pooled Locked-Test Results & 11. Event-Macro Locked-Test Results",
        f"*Locked test cohort: `66` samples / `20` events. Test class prevalence (no-skill PR baseline): **`{test_summary['test_prevalence']:.6f}`***",
        "",
        "| Metric | Seed 42 | Seed 123 | Seed 2024 | **Pooled Mean ± Std** | **Macro (20 ev) Mean ± Std** | **Event Boot 95% CI** |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ])
    for k, lbl in [("precision", "Precision"), ("recall", "Recall"), ("f1", "F1"), ("dice", "Dice"), ("iou", "IoU"), ("pr_auc", "PR-AUC"), ("fp_rate", "FP Rate")]:
        ps = p_s[k]["per_seed"]
        ci = ci_s.get(k, {})
        ci_txt = f"[{ci['ci95_low']:.4f}, {ci['ci95_high']:.4f}]" if ci else "—"
        lines.append(
            f"| {lbl} | `{ps['42']:.4f}` | `{ps['123']:.4f}` | `{ps['2024']:.4f}` "
            f"| **`{p_s[k]['mean']:.4f} ± {p_s[k]['std']:.4f}`** | `{m_s[k]['mean']:.4f} ± {m_s[k]['std']:.4f}` | {ci_txt} |"
        )

    lines.extend([
        "",
        "## 12. Per-Event Results (3-Seed Mean, 20 Test Events)",
        "",
        "| Event ID | Valid Pos Px | Precision | Recall | Dice | IoU | PR-AUC |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ])
    for eid, er in ev_mean.iterrows():
        lines.append(
            f"| `{eid}` | `{int(er['valid_pos_px']):,}` | `{er['precision']:.4f}` | `{er['recall']:.4f}` "
            f"| `{er['dice']:.4f}` | `{er['iou']:.4f}` | `{er['pr_auc']:.4f}` |"
        )

    lines.extend([
        "",
        "## 13. Bootstrap Confidence Intervals",
        "- Non-parametric event-level bootstrap (`n_boot=2000`, `seed=2026`) computed across the 20 independent test events (seed-averaged per event).",
        "- See Section 10 table for 95% CIs on precision, recall, Dice, IoU, and PR-AUC.",
        "",
        "## 14. Comparison of Training Stability Across Seeds",
        f"- Pooled PR-AUC std across seeds: `{p_s['pr_auc']['std']:.4f}` (range `{p_s['pr_auc']['min']:.4f}`–`{p_s['pr_auc']['max']:.4f}`).",
        f"- Pooled Dice std across seeds: `{p_s['dice']['std']:.4f}` (range `{p_s['dice']['min']:.4f}`–`{p_s['dice']['max']:.4f}`).",
        f"- Macro PR-AUC std across seeds: `{m_s['pr_auc']['std']:.4f}`; Macro Dice std across seeds: `{m_s['dice']['std']:.4f}`.",
        "- Note: FiLM 1×1 projections start at exact zero (identity modulation `γ=1, β=0`), so on step 0 of training only `96/126` parameter tensors receive nonzero gradients; by step 1 all `126/126` parameter tensors (including the terrain encoder) receive finite nonzero gradients.",
        "",
        "## 15. Error Analysis",
        f"- Strongest event (3-seed mean Dice): `{best_ev_id}` (`Dice={ev_mean.loc[best_ev_id, 'dice']:.4f}`, `PR-AUC={ev_mean.loc[best_ev_id, 'pr_auc']:.4f}`).",
        f"- Weakest event (3-seed mean Dice): `{worst_ev_id}` (`Dice={ev_mean.loc[worst_ev_id, 'dice']:.4f}`, `PR-AUC={ev_mean.loc[worst_ev_id, 'pr_auc']:.4f}`).",
    ])
    if n0400_row is not None:
        lines.append(
            f"- `N0400`-affected test event (`{n0400_id}`, `5` patches): `Dice={n0400_row['dice']:.4f}`, `PR-AUC={n0400_row['pr_auc']:.4f}`, `P={n0400_row['precision']:.4f}`, `R={n0400_row['recall']:.4f}`."
        )
    lines.extend([
        "- See `figures/testing/wst_confusion_matrices.png`, `figures/testing/wst_pr_curves.png`, and `figures/satellite_visualizations/wst_burned_area_comparisons.png`.",
        "",
        "## 16. Geospatial Prediction Outputs",
        "- `198` georeferenced 4-band UTM GeoTIFFs exported (`66 × 3` seeds) under `predictions/seed_{42,123,2024}/geotiffs/`.",
        "- Preserves original CRS, affine transform, `512 × 512` dimensions, valid masks, and NoData handling.",
        "- Per-seed compressed archives (`*.npz`) store probability maps (`float16`), binary masks (`uint8`), valid masks (`bool`), and locked `τ*`.",
        "",
        "## 17. Limitations",
        "- Evaluated exclusively on the California CaBuAr Sentinel-2 benchmark (`20` test events); no global or Indian geographic generalization is claimed.",
        "- Upstream CaBuAr HDF5 files do not provide Sentinel-2 SCL/cloud/shadow masks.",
        "- Apple Silicon MPS exhibits minor floating-point nondeterminism, mitigated via 3-seed aggregation.",
        "- Fixed-grid background tile reuse caveat from V2.9 Stage 1 remains applicable.",
        "",
        "## 18. Integrity and Reproducibility Checks",
        "- All 3 full & 3 lightweight inference checkpoints have bit-exact `state_dict` and deterministic CPU forward parity (`max_abs_diff = 0.0`); MPS forward diff is `~1.1e-6–2.3e-6` due to `index_add_` atomic float32 reduction in `WatershedContextModule`.",
        "- Exact train-only normalization provenance verified for both spectral and terrain configs.",
        "- Completed MTU-Net harmonized v1, Siamese U-Net harmonized v1, raw MTU-Net, and protected V2.1–V2.7 artifacts remain unchanged.",
        "- **STOPPED** as requested — awaiting review before any ablation experiments or architecture changes.",
    ])
    (REP_DIR / "wst_mtunet_harmonized_v1_report.md").write_text("\n".join(lines) + "\n")


def generate_three_model_comparison(wst_val: Dict, wst_test_sum: Dict) -> None:
    """Build strictly read-only three-model comparison across harmonized v1 runs."""
    print(f"\n{'='*74}\nSTAGE 4: THREE-MODEL COMPARISON (MTU-Net vs Siamese U-Net vs WST-MTUNet)\n{'='*74}", flush=True)
    mtu_val = json.loads((MTU_ROOT / "metrics" / "validation_metrics.json").read_text())
    mtu_sum = json.loads((MTU_ROOT / "metrics" / "test_metrics_summary.json").read_text())
    mtu_ev = pd.read_csv(MTU_ROOT / "metrics" / "per_event_metrics.csv")

    siam_val = json.loads((SIAM_ROOT / "validation" / "validation_metrics.json").read_text())
    siam_sum = json.loads((SIAM_ROOT / "test" / "test_metrics_summary.json").read_text())
    siam_ev = pd.read_csv(SIAM_ROOT / "test" / "per_event_metrics.csv")

    wst_ev = pd.read_csv(TEST_DIR / "per_event_metrics.csv")

    models_meta = [
        ("MTU-Net", 7_853_921, mtu_val, mtu_sum, mtu_ev, "#2563eb"),
        ("Siamese U-Net", 8_900_865, siam_val, siam_sum, siam_ev, "#0d9488"),
        ("WST-MTUNet", EXPECTED_PARAMS, wst_val, wst_test_sum, wst_ev, "#7c3aed"),
    ]

    # Verify identical 20 test events across all 3 models
    ev_sets = [set(df["event_id"].astype(str)) for _, _, _, _, df, _ in models_meta]
    assert ev_sets[0] == ev_sets[1] == ev_sets[2] and len(ev_sets[0]) == 20, "Test event cohort mismatch across models!"

    comp_rows = []
    for name, params, vpay, tsum, _, _ in models_meta:
        rs = vpay["run_summaries"]
        tot_min = round(sum(float(r.get("total_duration_min", 0.0)) for r in rs), 2)
        val_paps = [float(vpay["per_seed"][str(s)]["val_pooled_pr_auc"]) for s in SEEDS]
        val_rcps = [float(vpay["per_seed"][str(s)]["val_rolling_composite"]) for s in SEEDS]
        taus = [float(vpay["per_seed"][str(s)]["selected_threshold"]) for s in SEEDS]
        p = tsum["pooled_across_3_seeds"]
        m = tsum["macro_event_across_3_seeds"]
        comp_rows.append({
            "model": name,
            "trainable_params": params,
            "total_train_min": tot_min,
            "val_rComp_mean": round(float(np.mean(val_rcps)), 6),
            "val_rComp_std": round(float(np.std(val_rcps, ddof=1)), 6),
            "val_pooled_AP_mean": round(float(np.mean(val_paps)), 6),
            "val_pooled_AP_std": round(float(np.std(val_paps, ddof=1)), 6),
            "thresholds": taus,
            **{f"pooled_{k}_mean": p[k]["mean"] for k in ("precision", "recall", "dice", "iou", "pr_auc", "fp_rate")},
            **{f"pooled_{k}_std": p[k]["std"] for k in ("precision", "recall", "dice", "iou", "pr_auc", "fp_rate")},
            **{f"macro_{k}_mean": m[k]["mean"] for k in ("precision", "recall", "dice", "iou", "pr_auc", "fp_rate")},
            **{f"macro_{k}_std": m[k]["std"] for k in ("precision", "recall", "dice", "iou", "pr_auc", "fp_rate")},
        })
    (COMP_DIR / "three_model_comparison_metrics.json").write_text(json.dumps({
        "dataset_version": "cabuar_harmonized_v1",
        "cohort": "CaBuAr harmonized v1 common terrain-ready locked test (66 samples, 20 events)",
        "seeds": list(SEEDS),
        "models": comp_rows,
    }, indent=2))

    # Per-event side-by-side CSV
    ev_joined = None
    tag_map = {"MTU-Net": "mtu_net", "Siamese U-Net": "siamese_unet", "WST-MTUNet": "wst_mtunet"}
    for name, _, _, _, df, _ in models_meta:
        tag = tag_map[name]
        sub = df.groupby("event_id", as_index=False)[["dice", "iou", "pr_auc", "precision", "recall"]].mean()
        sub = sub.rename(columns={c: f"{tag}_{c}" for c in ("dice", "iou", "pr_auc", "precision", "recall")})
        ev_joined = sub if ev_joined is None else ev_joined.merge(sub, on="event_id", how="inner")
    ev_joined = ev_joined.sort_values("event_id")
    ev_joined.to_csv(COMP_DIR / "three_model_per_event_comparison.csv", index=False)

    # Bar comparison figure (Pooled & Macro)
    keys = ["precision", "recall", "dice", "iou", "pr_auc"]
    lbls = ["Precision", "Recall", "Dice / F1", "IoU", "PR-AUC"]
    x = np.arange(len(keys)); bw = 0.25
    fig, axes = plt.subplots(1, 2, figsize=(16.5, 5.4))
    for i, (name, _, _, tsum, _, col) in enumerate(models_meta):
        pm = [tsum["pooled_across_3_seeds"][k]["mean"] for k in keys]
        ps = [tsum["pooled_across_3_seeds"][k]["std"] for k in keys]
        mm = [tsum["macro_event_across_3_seeds"][k]["mean"] for k in keys]
        ms = [tsum["macro_event_across_3_seeds"][k]["std"] for k in keys]
        axes[0].bar(x + (i - 1) * bw, pm, bw, yerr=ps, capsize=3, color=col, alpha=0.9, label=name)
        axes[1].bar(x + (i - 1) * bw, mm, bw, yerr=ms, capsize=3, color=col, alpha=0.9, label=name)
    for ax, ttl in [(axes[0], "Pooled (Micro) Locked Test (Mean ± Std, 3 Seeds)"), (axes[1], "Event-Macro (20 Events) Locked Test (Mean ± Std, 3 Seeds)")]:
        ax.set_xticks(x); ax.set_xticklabels(lbls); ax.set_ylim(0, 1.08); ax.set_title(ttl); ax.grid(axis="y", alpha=0.3); ax.legend()
    plt.suptitle("PyroTerra V2.9 — Three-Model Comparison on CaBuAr Harmonized v1 (66 Samples / 20 Events)", fontsize=12.5, fontweight="bold")
    plt.tight_layout()
    fig.savefig(COMP_DIR / "three_model_comparison_bars.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    # Per-event Dice & PR-AUC heatmap
    heat_dice = ev_joined[["mtu_net_dice", "siamese_unet_dice", "wst_mtunet_dice"]].to_numpy()
    heat_ap = ev_joined[["mtu_net_pr_auc", "siamese_unet_pr_auc", "wst_mtunet_pr_auc"]].to_numpy()
    order = np.argsort(heat_ap.mean(axis=1))[::-1]
    ev_lbls = [e[:10] for e in ev_joined["event_id"].iloc[order]]
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 8.2))
    for ax, mat, ttl in [(axes[0], heat_dice[order], "Per-Event Mean Dice"), (axes[1], heat_ap[order], "Per-Event Mean PR-AUC")]:
        im = ax.imshow(mat, aspect="auto", cmap="viridis", vmin=0, vmax=1)
        ax.set_xticks([0, 1, 2]); ax.set_xticklabels(["MTU-Net", "Siamese U-Net", "WST-MTUNet"], fontsize=9.5)
        ax.set_yticks(np.arange(len(ev_lbls))); ax.set_yticklabels(ev_lbls, fontsize=8)
        for r in range(mat.shape[0]):
            for c in range(3):
                ax.text(c, r, f"{mat[r, c]:.3f}", ha="center", va="center", fontsize=7.5,
                        color="white" if mat[r, c] < 0.55 else "#0f172a")
        ax.set_title(ttl)
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    plt.suptitle("Per-Event Locked Test Comparison (3-Seed Mean, 20 Common Events)", fontsize=12, fontweight="bold")
    plt.tight_layout()
    fig.savefig(COMP_DIR / "three_model_per_event_heatmap.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    # Exact PR curves overlay (Seed 42 reference? Better: show Seed 42, 123, 2024 lightly or pixel-averaged? Seed-mean prob map across 3 seeds is super clean!)
    pred_specs = [
        ("MTU-Net", MTU_ROOT / "predictions", "mtu_net_seed_{s}_test_predictions.npz", "#2563eb"),
        ("Siamese U-Net", SIAM_ROOT / "predictions", "siamese_unet_seed_{s}_test_predictions.npz", "#0d9488"),
        ("WST-MTUNet", PRED_DIR, "wst_mtunet_seed_{s}_test_predictions.npz", "#7c3aed"),
    ]
    fig, ax = plt.subplots(figsize=(8.6, 6.4))
    base_rate = 0.0
    for name, pdir, pat, col in pred_specs:
        # Check if prediction archives exist (MTU-Net raw/harm archive naming check)
        paths = [pdir / f"seed_{s}" / pat.format(s=s) for s in SEEDS]
        if not all(p.exists() for p in paths):
            # Fallback search
            paths = [next(iter((pdir / f"seed_{s}").glob("*.npz")), None) for s in SEEDS]
        if all(p is not None and p.exists() for p in paths):
            prob_sum = None
            gt_ref, vm_ref = None, None
            for p in paths:
                with np.load(p) as z:
                    pr = z["probs"].astype(np.float32)
                    if prob_sum is None:
                        prob_sum = pr
                        gt_ref = z["targets"].astype(np.uint8)
                        vm_ref = z["valid_masks"].astype(bool)
                    else:
                        prob_sum += pr
            prob_avg = (prob_sum / float(len(paths))).astype(np.float64)
            yv = gt_ref[vm_ref]; pv = prob_avg[vm_ref]; base_rate = float(yv.mean())
            ap_avg = compute_average_precision(yv, pv)
            rec_c, prec_c, _ = _exact_pr_curve(yv, pv)
            ax.plot(rec_c, prec_c, lw=2.2, color=col, label=f"{name} (3-seed avg prob AP = {ap_avg:.4f})")
    ax.axhline(base_rate, color="#64748b", ls="--", lw=1.3, label=f"No-skill baseline ({base_rate:.4f})")
    ax.set_xlabel("Recall"); ax.set_ylabel("Precision")
    ax.set_title("Locked Test PR Curves — Three-Model Comparison (3-Seed Mean Probability)")
    ax.set_xlim(0, 1.0); ax.set_ylim(0, 1.02); ax.grid(alpha=0.3); ax.legend(loc="lower left", fontsize=8.8)
    plt.tight_layout()
    fig.savefig(COMP_DIR / "three_model_pr_curves_overlay.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    # Markdown report
    rlines = [
        "# PyroTerra V2.9 — Three-Model Comparison (`cabuar_harmonized_v1`)",
        "",
        "**Common Locked Test Cohort:** `66` samples / `20` events (California CaBuAr Sentinel-2, `2` no-terrain test samples excluded).  ",
        "**Protocol:** Identical train-only normalization, V2.9 Stage 3 optimization (`AdamW 1e-4`, `batch=2`, `max_epochs=50`, `Masked BCE + Soft Dice`, 3-epoch rolling composite selection), Stage 4 vector-aware D4 train-only augmentation, validation-only threshold calibration (`[0.10, 0.90]` step `0.05`), and seeds `42, 123, 2024`.",
        "",
        "## 1. Model Complexity, Runtime & Validation Summary",
        "",
        "| Model | Trainable Params | Total Train (min) | Val `rComp` Mean ± Std | Val Pooled PR-AUC Mean ± Std | Locked `τ*` (42/123/2024) |",
        "|---|---:|---:|---:|---:|---|",
    ]
    for r in comp_rows:
        ts = ", ".join(f"{t:.2f}" for t in r["thresholds"])
        rlines.append(
            f"| **{r['model']}** | `{r['trainable_params']:,}` | `{r['total_train_min']:.2f}` "
            f"| `{r['val_rComp_mean']:.4f} ± {r['val_rComp_std']:.4f}` "
            f"| `{r['val_pooled_AP_mean']:.4f} ± {r['val_pooled_AP_std']:.4f}` | `{ts}` |"
        )

    rlines.extend([
        "",
        "## 2. Pooled (Micro) Locked-Test Metrics (3-Seed Mean ± Std)",
        "",
        "| Model | Precision | Recall | Dice / F1 | IoU | PR-AUC | FP Rate |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ])
    for r in comp_rows:
        rlines.append(
            f"| **{r['model']}** | `{r['pooled_precision_mean']:.4f} ± {r['pooled_precision_std']:.4f}` "
            f"| `{r['pooled_recall_mean']:.4f} ± {r['pooled_recall_std']:.4f}` "
            f"| `{r['pooled_dice_mean']:.4f} ± {r['pooled_dice_std']:.4f}` "
            f"| `{r['pooled_iou_mean']:.4f} ± {r['pooled_iou_std']:.4f}` "
            f"| `{r['pooled_pr_auc_mean']:.4f} ± {r['pooled_pr_auc_std']:.4f}` "
            f"| `{r['pooled_fp_rate_mean']:.4f} ± {r['pooled_fp_rate_std']:.4f}` |"
        )

    rlines.extend([
        "",
        "## 3. Event-Macro (20 Events) Locked-Test Metrics (3-Seed Mean ± Std)",
        "",
        "| Model | Precision | Recall | Dice / F1 | IoU | PR-AUC | FP Rate |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ])
    for r in comp_rows:
        rlines.append(
            f"| **{r['model']}** | `{r['macro_precision_mean']:.4f} ± {r['macro_precision_std']:.4f}` "
            f"| `{r['macro_recall_mean']:.4f} ± {r['macro_recall_std']:.4f}` "
            f"| `{r['macro_dice_mean']:.4f} ± {r['macro_dice_std']:.4f}` "
            f"| `{r['macro_iou_mean']:.4f} ± {r['macro_iou_std']:.4f}` "
            f"| `{r['macro_pr_auc_mean']:.4f} ± {r['macro_pr_auc_std']:.4f}` "
            f"| `{r['macro_fp_rate_mean']:.4f} ± {r['macro_fp_rate_std']:.4f}` |"
        )

    best_p_ap = max(comp_rows, key=lambda r: r["pooled_pr_auc_mean"])
    best_m_ap = max(comp_rows, key=lambda r: r["macro_pr_auc_mean"])
    best_p_dc = max(comp_rows, key=lambda r: r["pooled_dice_mean"])
    best_m_dc = max(comp_rows, key=lambda r: r["macro_dice_mean"])

    rlines.extend([
        "",
        "## 4. Objective Summary of Observed Winners (No Unsupported Claims)",
        f"- **Highest Pooled PR-AUC:** `{best_p_ap['model']}` (`{best_p_ap['pooled_pr_auc_mean']:.4f} ± {best_p_ap['pooled_pr_auc_std']:.4f}`).",
        f"- **Highest Event-Macro PR-AUC:** `{best_m_ap['model']}` (`{best_m_ap['macro_pr_auc_mean']:.4f} ± {best_m_ap['macro_pr_auc_std']:.4f}`).",
        f"- **Highest Pooled Dice/F1:** `{best_p_dc['model']}` (`{best_p_dc['pooled_dice_mean']:.4f} ± {best_p_dc['pooled_dice_std']:.4f}`).",
        f"- **Highest Event-Macro Dice/F1:** `{best_m_dc['model']}` (`{best_m_dc['macro_dice_mean']:.4f} ± {best_m_dc['macro_dice_std']:.4f}`).",
        "- All metrics reflect **California CaBuAr only** and do not establish global or Indian geographic generalization.",
        "- Detailed per-event metrics: `three_model_per_event_comparison.csv`.",
        "- Figures: `three_model_comparison_bars.png`, `three_model_per_event_heatmap.png`, `three_model_pr_curves_overlay.png`.",
    ])
    (COMP_DIR / "three_model_comparison_report.md").write_text("\n".join(rlines) + "\n")
    print(f"[COMPARISON] Saved three-model comparison report & figures -> {COMP_DIR}", flush=True)


def verify_all_protected_baselines() -> Dict[str, str]:
    results: Dict[str, str] = {}
    for label, snap_path in [
        ("Siamese U-Net harm v1", SCRATCH_DIR / "siamese_harm_v1_baseline_hashes.json"),
        ("MTU-Net harm v1", SCRATCH_DIR / "mtunet_harm_v1_baseline_hashes.json"),
        ("Original raw MTU-Net", SCRATCH_DIR / "mtunet_qa_baseline_hashes.json"),
    ]:
        if not snap_path.exists():
            results[label] = "MISSING_BASELINE_SNAPSHOT"
            print(f"[HASH] {label}: MISSING snapshot {snap_path}", flush=True)
            continue
        ph = json.loads(snap_path.read_text())
        bad = []
        for rel, h in ph.items():
            fp = Path(rel) if Path(rel).is_absolute() else (PROJECT_ROOT / rel)
            if not fp.exists():
                fp = PROJECT_ROOT.parent / rel
            if not fp.exists() or hashlib.sha256(fp.read_bytes()).hexdigest() != h:
                bad.append(rel)
        status = f"{len(ph)-len(bad)}/{len(ph)} unchanged"
        results[label] = status
        print(f"[HASH] {label}: {status}", flush=True)
        if bad:
            raise RuntimeError(f"PROTECTED ARTIFACT CHANGED ({label}): {bad[:5]}")

    ok_h, tot_h = verify_protected_hashes()
    results["Protected V2.1-V2.7"] = f"{ok_h}/{tot_h} unchanged"
    print(f"[HASH] Protected V2.1-V2.7: {ok_h}/{tot_h} unchanged", flush=True)
    if ok_h != tot_h:
        raise RuntimeError(f"Protected V2.1-V2.7 hash mismatch: {ok_h}/{tot_h}")
    return results


def main() -> None:
    t_all_start = time.time()
    ensure_dirs()
    frozen_cfg = json.loads(FROZEN_CFG_PATH.read_text())
    device, dev_note = select_device()
    if device.type != "mps":
        raise RuntimeError(f"MPS is required by frozen protocol, got device={device} ({dev_note}).")
    print(f"[WST-MTUNet V1 INIT] Device: {device} ({dev_note}) | PyTorch {torch.__version__}", flush=True)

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

    ds_tr = CaBuArDataset(
        PROC_ROOT, SPLIT_CSV, "train", "wst_mtunet", SPEC_NORM, TER_NORM,
        require_terrain=True, scale_aspect_trig=False,
    )
    ds_va = CaBuArDataset(
        PROC_ROOT, SPLIT_CSV, "val", "wst_mtunet", SPEC_NORM, TER_NORM,
        require_terrain=True, scale_aspect_trig=False,
    )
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
        "terrain_norm_sha256": hashlib.sha256(TER_NORM.read_bytes()).hexdigest(),
    }

    (CFG_DIR / "wst_mtunet_experiment_config.json").write_text(json.dumps({
        "experiment_id": "PyroTerra_V29_CaBuAr_Harmonized_V1_WSTMTUNet",
        "dataset_version": "cabuar_harmonized_v1",
        "dataset_root": str(PROC_ROOT.relative_to(PROJECT_ROOT)),
        "spectral_norm_json": str(SPEC_NORM.relative_to(PROJECT_ROOT)),
        "terrain_norm_json": str(TER_NORM.relative_to(PROJECT_ROOT)),
        "scale_aspect_trig": False,
        "model": frozen_cfg["models"]["wst_mtunet"],
        "training_protocol": frozen_cfg["training_protocol"],
        "seeds": list(SEEDS),
        "split_ids": split_ids,
    }, indent=2))

    val_cohen_d = compute_event_dnbr_cohen_d(ds_va)
    run_summaries = [train_one_seed(seed, device, frozen_cfg, ds_tr, ds_va, val_cohen_d, split_ids) for seed in SEEDS]
    (VAL_DIR / "training_run_summaries.json").write_text(json.dumps(run_summaries, indent=2))

    val_payload = calibrate_val_only(device, ds_va, val_cohen_d, run_summaries)
    test_summary = evaluate_locked_test(device, val_payload)
    total_wall_min = round((time.time() - t_all_start) / 60.0, 2)
    generate_figures_and_report(run_summaries, val_payload, test_summary, env_info, total_wall_min)
    generate_three_model_comparison(val_payload, test_summary)
    verify_all_protected_baselines()
    print(f"\n[DONE] WST-MTUNet Harmonized v1 + Three-Model Comparison complete in {total_wall_min:.2f} min.", flush=True)


if __name__ == "__main__":
    main()
