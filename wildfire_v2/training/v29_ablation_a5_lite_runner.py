"""PyroTerra V2.9 — Ablation A5-Lite (A5-v2) Runner: Compact, Bounded, Residual-Gated WST-MTUNet.

Strict scientific protocol (identical to A1–A6):
  - Uses `cabuar_harmonized_v1` (293 train / 63 val; LOCKED 66-SAMPLE TEST SPLIT NEVER INSTANTIATED OR READ!).
  - Uses `WSTMTUNetV2` (`terrain_base_filters=16`, bounded FiLM `alpha=0.5`, watershed pools `f_temp`,
    residual gated fusion `sigmoid(-2.2) ≈ 0.0998`).
  - Exact frozen Stage 3 optimization (`AdamW(lr=1e-4, wd=1e-4)`, `batch=2`, `max_epochs=50`,
    `ReduceLROnPlateau(mode='max', factor=0.5, patience=6, min_lr=1e-6)`, early stopping warmup/patience/delta
    from `frozen_experiment_config.json`) and Stage 4 train-only vector-aware D4 augmentation.
  - Trains seeds [42, 123, 2024] sequentially on Apple Silicon MPS.
  - Logs FiLM gamma/beta distributions (mean & std), learned watershed gate values [L0..L4],
    train/val loss gap, LR history, grad norms, and peak MPS memory at every epoch.
  - Verifies ALL A1–A6 + protected V2.1-V2.7 immutable reference hashes pre- and post-flight.
  - Creates separate `reference_manifest_A5_lite.json` post-flight (after training completes).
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
from wildfire_v2.models.ablations.wst_mtunet_v2_lite import (
    DEFAULT_FILM_ALPHA,
    DEFAULT_WS_GATE_INIT_LOGIT,
    WSTMTUNetV2,
)
from wildfire_v2.preprocessing.cabuar_io import (
    CABUAR_ALL_12_BANDS,
    CABUAR_TO_CANONICAL_9_INDICES,
    CaBuArDataset,
)
from wildfire_v2.preprocessing.floga_io import CANONICAL_S2_9
from wildfire_v2.preprocessing.vector_d4_augmentation import apply_d4_sample, random_d4_op
from wildfire_v2.training.checkpoint_selector import RollingCompositeCheckpointSelector
from wildfire_v2.training.v29_ablation_a6_runner import verify_all_references_a1_to_a5
from wildfire_v2.training.v29_mtu_net_runner import (
    MIN_DNBR_COHEN_D,
    MIN_VALID_POS_PX,
    REMOVED_BANDS,
    SEEDS,
    THRESHOLD_GRID,
    compute_event_dnbr_cohen_d,
    seed_everything,
    select_device,
)
from wildfire_v2.training.v29_stage2_mtunet_smoke_test import masked_bce_soft_dice

# Paths
PROC_ROOT = V2_ROOT / "data" / "processed" / "cabuar_harmonized_v1"
SPLIT_CSV = PROC_ROOT / "metadata" / "cabuar_split_manifest.csv"
SPEC_NORM = V2_ROOT / "configs" / "cabuar_harmonized_v1_norm_stats.json"
TER_NORM = V2_ROOT / "configs" / "cabuar_terrain_norm_stats.json"
FROZEN_CFG_PATH = V2_ROOT / "results" / "v29_stage3_experiment_design" / "frozen_experiment_config.json"

ABL_ROOT = V2_ROOT / "results" / "v29_model_training" / "ablations"
REF_A6_PATH = ABL_ROOT / "reference_manifest_A6.json"
REF_A5_LITE_PATH = ABL_ROOT / "reference_manifest_A5_lite.json"

OUT_ROOT = ABL_ROOT / "A5_lite_wst_mtunet_v2"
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
A6_VAL_JSON = ABL_ROOT / "A6_siamese_capacity_matched" / "validation" / "validation_metrics.json"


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


def build_a5_lite_model() -> WSTMTUNetV2:
    return WSTMTUNetV2(
        in_channels_per_branch=9,
        terrain_channels=5,
        base_filters=32,
        terrain_base_filters=16,
        norm="group",
        bottleneck_dropout=0.2,
        film_alpha=DEFAULT_FILM_ALPHA,
        ws_gate_init_logit=DEFAULT_WS_GATE_INIT_LOGIT,
    )


def reload_a5_lite_from_checkpoint(ckpt: Dict, device: torch.device) -> WSTMTUNetV2:
    cfg = ckpt["model_config"]
    model = WSTMTUNetV2(
        in_channels_per_branch=int(cfg["in_channels_per_branch"]),
        terrain_channels=int(cfg["terrain_channels"]),
        base_filters=int(cfg["base_filters"]),
        terrain_base_filters=int(cfg["terrain_base_filters"]),
        norm=str(cfg["norm"]),
        bottleneck_dropout=float(cfg["bottleneck_dropout"]),
        film_alpha=float(cfg["film_alpha"]),
        ws_gate_init_logit=float(cfg["ws_gate_init_logit"]),
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    return model


class TrainOnlyA5LiteD4Wrapper(Dataset):
    """Applies identical vector-aware interpolation-free D4 transform (aspect_sin/cos rotated,
    watershed_ids lossless int64). Strictly refuses non-train splits.
    """

    def __init__(self, base_ds: CaBuArDataset, seed: int) -> None:
        if base_ds.split != "train":
            raise ValueError(f"TrainOnlyA5LiteD4Wrapper refuses split={base_ds.split!r}. Train only!")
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


def verify_all_references_a1_to_a6() -> Dict[str, str]:
    status = verify_all_references_a1_to_a5()
    m6 = json.loads(REF_A6_PATH.read_text())
    bad = [
        r for r, meta in m6["files"].items()
        if not (PROJECT_ROOT / r).exists() or _sha256_file(PROJECT_ROOT / r) != meta["sha256"]
    ]
    s6 = f"{m6['file_count']-len(bad)}/{m6['file_count']} files verified unchanged" if not bad else f"FAIL: {bad[:5]}"
    status["A6_siamese_capacity_matched"] = s6
    print(f"[REF HASH] A6_siamese_capacity_matched: {s6}", flush=True)
    if bad:
        raise RuntimeError(f"IMMUTABLE REFERENCE MODIFIED (A6): {bad[:5]}")
    return status


def save_a5_lite_reference_manifest() -> str:
    extra = [
        PROJECT_ROOT / "wildfire_v2/models/ablations/wst_mtunet_v2_lite.py",
        PROJECT_ROOT / "wildfire_v2/tests/test_v29_ablation_a5_lite.py",
        PROJECT_ROOT / "wildfire_v2/training/v29_ablation_a5_lite_runner.py",
        SPEC_NORM,
        TER_NORM,
    ]
    # Exclude live log file so hash stays deterministic after process exit
    files = {
        str(p.relative_to(PROJECT_ROOT)): {"bytes": p.stat().st_size, "sha256": _sha256_file(p)}
        for p in sorted(extra + [x for x in OUT_ROOT.rglob("*") if x.is_file() and not x.name.endswith(".log")])
    }
    m = {
        "manifest_version": "pyroterra_v29_ablation_reference_A5_lite_v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "policy": "IMMUTABLE REFERENCE — A5-Lite directory preserved in-place without modification or duplication.",
        "experiment_dir": str(OUT_ROOT.relative_to(PROJECT_ROOT)),
        "file_count": len(files),
        "total_hashed_bytes": sum(v["bytes"] for v in files.values()),
        "files": files,
    }
    REF_A5_LITE_PATH.write_text(json.dumps(m, indent=2))
    h = _sha256_file(REF_A5_LITE_PATH)
    print(f"[SAVED] A5-Lite reference manifest: {len(files)} files -> {REF_A5_LITE_PATH} (sha256={h})", flush=True)
    return h


def save_a5_lite_checkpoint(
    path: Path,
    model: WSTMTUNetV2,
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
        "architecture": "WSTMTUNetV2",
        "ablation_id": "A5_lite",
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
            "x_terrain_channels_0_to_4": ["elevation", "slope", "aspect_sin", "aspect_cos", "relative_elevation"],
            "watershed_ids_dtype": "int64_categorical_never_normalized",
            "watershed_valid_mask_dtype": "uint8",
            "source_12_bands": list(CABUAR_ALL_12_BANDS),
            "retained_0based_indices": list(CABUAR_TO_CANONICAL_9_INDICES),
            "removed_bands": list(REMOVED_BANDS),
        },
        "normalization_config_ref": {
            "spectral_path": str(SPEC_NORM.relative_to(PROJECT_ROOT)),
            "spectral_key": "cabuar_s2_l2a_9band",
            "terrain_path": str(TER_NORM.relative_to(PROJECT_ROOT)),
            "hybas_id_normalized": False,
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


def collect_a5_lite_predictions(
    model: WSTMTUNetV2,
    loader: DataLoader,
    device: torch.device,
    compute_loss: bool = True,
) -> Tuple[Dict[str, Dict[str, np.ndarray]], Dict[str, float]]:
    model.eval()
    loss_sum, bce_sum, dice_sum, n_batches = 0.0, 0.0, 0.0, 0
    g_means, g_stds, b_means, b_stds, g_l4_m, g_l4_s, b_l4_m, b_l4_s = [], [], [], [], [], [], [], []
    ws_gates_snap = None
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
            out = model(xp, xq, xt, wi, wv, return_diagnostics=True)

            if compute_loss:
                l_tot, l_bce, l_dice = masked_bce_soft_dice(out["burn_logits"], y, vm, pos_weight=1.0, smooth=1.0)
                loss_sum += float(l_tot.item())
                bce_sum += l_bce
                dice_sum += l_dice
            n_batches += 1

            gm = out["film_gamma_means"].cpu().numpy()
            gs = out["film_gamma_stds"].cpu().numpy()
            bm = out["film_beta_means"].cpu().numpy()
            bs = out["film_beta_stds"].cpu().numpy()
            g_means.append(float(gm.mean())); g_stds.append(float(gs.mean()))
            b_means.append(float(bm.mean())); b_stds.append(float(bs.mean()))
            g_l4_m.append(float(gm[4])); g_l4_s.append(float(gs[4]))
            b_l4_m.append(float(bm[4])); b_l4_s.append(float(bs[4]))
            ws_gates_snap = out["ws_gates"].cpu().numpy()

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
        "film_gamma_mean": float(np.mean(g_means)),
        "film_gamma_std": float(np.mean(g_stds)),
        "film_beta_mean": float(np.mean(b_means)),
        "film_beta_std": float(np.mean(b_stds)),
        "film_gamma_l4_mean": float(np.mean(g_l4_m)),
        "film_gamma_l4_std": float(np.mean(g_l4_s)),
        "film_beta_l4_mean": float(np.mean(b_l4_m)),
        "film_beta_l4_std": float(np.mean(b_l4_s)),
    }
    if ws_gates_snap is not None:
        for l_idx in range(5):
            stats[f"ws_gate_l{l_idx}"] = float(ws_gates_snap[l_idx])
    return per_event, stats


def train_one_seed(
    seed: int,
    device: torch.device,
    frozen_cfg: Dict,
    ds_tr_base: CaBuArDataset,
    ds_va: CaBuArDataset,
    val_cohen_d: Dict[str, Optional[float]],
    split_ids: Dict,
    n_params_expected: int,
) -> Dict:
    hist_path = HIST_DIR / f"seed_{seed}_history.csv"
    best_path = CKPT_DIR / f"a5_lite_seed_{seed}_best.pt"
    best_pool_path = CKPT_DIR / f"a5_lite_seed_{seed}_best_pooled.pt"
    last_path = CKPT_DIR / f"a5_lite_seed_{seed}_last.pt"

    if best_path.exists() and hist_path.exists() and last_path.exists():
        ck = torch.load(best_path, map_location="cpu", weights_only=False)
        print(f"[SKIP] A5-Lite Seed {seed} already completed (best_epoch={ck['best_epoch']}, val_score={ck['val_score']:.6f}).", flush=True)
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

    print(f"\n{'='*76}\nSTARTING ABLATION A5-LITE (Bounded Gated WST-MTUNet v2) — SEED {seed} ({device})\n{'='*76}", flush=True)
    seed_everything(seed)

    tr_wrap = TrainOnlyA5LiteD4Wrapper(ds_tr_base, seed=seed)
    g = torch.Generator()
    g.manual_seed(seed)
    tr_loader = DataLoader(tr_wrap, batch_size=batch_size, shuffle=True, generator=g, num_workers=0, drop_last=False)
    va_loader = DataLoader(ds_va, batch_size=batch_size, shuffle=False, num_workers=0)

    model = build_a5_lite_model().to(device)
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
                assert wv.shape == (batch_size, 512, 512) and wv.dtype == torch.uint8
                assert y.shape == (batch_size, 1, 512, 512)

            optimizer.zero_grad(set_to_none=True)
            out = model(xp, xq, xt, wi, wv)
            loss, bce_v, dice_v = masked_bce_soft_dice(out["burn_logits"], y, vm, pos_weight=1.0, smooth=1.0)
            lv = float(loss.item())
            if not np.isfinite(lv) or lv > 50.0:
                raise FloatingPointError(f"Unstable/non-finite train loss A5-Lite seed={seed} ep={epoch} step={step}: {lv}")
            loss.backward()

            total_gn = float(torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=float("inf")).item())
            if not np.isfinite(total_gn):
                raise FloatingPointError(f"Non-finite grad norm A5-Lite seed={seed} ep={epoch} step={step}")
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

        ev_preds, va_stats = collect_a5_lite_predictions(model, va_loader, device, compute_loss=True)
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
            "film_gamma_mean": round(va_stats["film_gamma_mean"], 6),
            "film_gamma_std": round(va_stats["film_gamma_std"], 6),
            "film_beta_mean": round(va_stats["film_beta_mean"], 6),
            "film_beta_std": round(va_stats["film_beta_std"], 6),
            "film_gamma_l4_mean": round(va_stats["film_gamma_l4_mean"], 6),
            "film_gamma_l4_std": round(va_stats["film_gamma_l4_std"], 6),
            "film_beta_l4_mean": round(va_stats["film_beta_l4_mean"], 6),
            "film_beta_l4_std": round(va_stats["film_beta_l4_std"], 6),
            **{f"ws_gate_l{l}": round(va_stats[f"ws_gate_l{l}"], 6) for l in range(5)},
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
            save_a5_lite_checkpoint(
                best_path, model, optimizer, scheduler, seed, epoch, val_snap,
                frozen_cfg, split_ids, criterion="rolling3_composite", save_inference_copy=True,
            )
        if "best_pooled" in sel["saved"]:
            save_a5_lite_checkpoint(
                best_pool_path, model, optimizer, scheduler, seed, epoch, val_snap,
                frozen_cfg, split_ids, criterion="pooled_val_pr_auc", save_inference_copy=False,
            )

        flag_str = f" [{','.join(sel['saved'])}]" if sel["saved"] else ""
        print(
            f"[A5L S{seed}] ep {epoch:02d}/{max_epochs} | lr={cur_lr:.2e} | tr={row['train_loss']:.4f} "
            f"| va={row['val_loss']:.4f} (gap={row['loss_gap_val_minus_train']:+.3f}) "
            f"| pAP={pooled_ap:.4f} | mObs={macro_obs_ap:.4f} | rComp={rolling_comp:.4f} "
            f"| gL4={va_stats['film_gamma_l4_mean']:.2f}±{va_stats['film_gamma_l4_std']:.2f} "
            f"| wL4={va_stats['ws_gate_l4']:.3f} | {ep_sec:.1f}s{flag_str}",
            flush=True,
        )

        if sel["early_stop"]:
            stopped_early_epoch = epoch
            print(f"[A5L S{seed}] Early stopping triggered at epoch {epoch}.", flush=True)
            break

    last_row = history_rows[-1]
    save_a5_lite_checkpoint(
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

    cf = torch.load(best_path, map_location="cpu", weights_only=False)
    ci = torch.load(CKPT_DIR / f"a5_lite_seed_{seed}_best_inference.pt", map_location="cpu", weights_only=False)
    sd_max = max(float((cf["model_state_dict"][k] - ci["model_state_dict"][k]).abs().max().item()) for k in cf["model_state_dict"])
    m1c = reload_a5_lite_from_checkpoint(cf, torch.device("cpu")); m1c.eval()
    m2c = reload_a5_lite_from_checkpoint(ci, torch.device("cpu")); m2c.eval()
    sv0 = ds_va[0]
    with torch.no_grad():
        dc = float((
            m1c(sv0["x_pre"][None], sv0["x_post"][None], sv0["x_terrain"][None], sv0["watershed_ids"][None], sv0["watershed_valid_mask"][None])["burn_probs"]
            - m2c(sv0["x_pre"][None], sv0["x_post"][None], sv0["x_terrain"][None], sv0["watershed_ids"][None], sv0["watershed_valid_mask"][None])["burn_probs"]
        ).abs().max().item())
    assert sd_max == 0.0 and dc == 0.0
    print(f"[A5L S{seed}] Saved & reload-verified best_epoch={cf['best_epoch']} | sd_diff={sd_max} | cpu_diff={dc} | duration={total_sec/60:.2f} min | peak_mps={peak_mem_mb:.1f} MiB", flush=True)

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
    ds_va: CaBuArDataset,
    val_cohen_d: Dict[str, Optional[float]],
    run_summaries: List[Dict],
) -> Dict:
    print(f"\n{'='*76}\nSTAGE 2: A5-LITE VALIDATION-ONLY THRESHOLD CALIBRATION (LOCKED TEST UNTOUCHED)\n{'='*76}", flush=True)
    va_loader = DataLoader(ds_va, batch_size=2, shuffle=False, num_workers=0)
    results: Dict[str, Dict] = {}

    for seed in SEEDS:
        best_path = CKPT_DIR / f"a5_lite_seed_{seed}_best.pt"
        ck = torch.load(best_path, map_location="cpu", weights_only=False)
        model = reload_a5_lite_from_checkpoint(ck, device)

        ev_preds, va_stats = collect_a5_lite_predictions(model, va_loader, device, compute_loss=True)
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

        inf_path = CKPT_DIR / f"a5_lite_seed_{seed}_best_inference.pt"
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
            f"[A5L VAL CAL S{seed}] best_ep={ck['best_epoch']} | rComp={ck['val_score']:.4f} "
            f"| pAP={pooled_ap:.4f} | mObs={two_tier['observable_event_tier']['macro_pr_auc']:.4f} "
            f"| tau*={best_thr:.2f} | Dice={cm_star['dice']:.4f} | IoU={cm_star['iou']:.4f}",
            flush=True,
        )

    payload = {
        "phase": "V2.9_Ablation_A5_Lite_Validation_Calibration",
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


def generate_figures_and_report(
    run_summaries: List[Dict],
    val_payload: Dict,
    n_params: int,
    env_info: Dict,
    total_wall_min: float,
    ref_hash_status: Dict[str, str],
) -> None:
    colors = {42: "#2563eb", 123: "#16a34a", 2024: "#dc2626"}
    fig, axes = plt.subplots(1, 4, figsize=(21.5, 4.5))
    for s in SEEDS:
        df = pd.read_csv(HIST_DIR / f"seed_{s}_history.csv")
        c = colors[s]
        axes[0].plot(df["epoch"], df["train_loss"], color=c, ls="-", alpha=0.85, label=f"S{s} train")
        axes[0].plot(df["epoch"], df["val_loss"], color=c, ls="--", alpha=0.75, label=f"S{s} val")
        axes[1].plot(df["epoch"], df["loss_gap_val_minus_train"], color=c, lw=1.8, label=f"S{s} gap")
        axes[2].plot(df["epoch"], df["ws_gate_l4"], color=c, lw=1.8, label=f"S{s} g_ws L4")
        axes[3].plot(df["epoch"], df["val_rolling_composite"], color=c, lw=2, label=f"S{s} rComp")
    axes[0].set_title("Train vs Val Loss (A5-Lite)"); axes[0].grid(alpha=0.3); axes[0].legend(fontsize=7)
    axes[1].set_title("Overfitting Gap (val − train)"); axes[1].axhline(0, color="#64748b", ls=":"); axes[1].grid(alpha=0.3); axes[1].legend(fontsize=8)
    axes[2].set_title("Watershed Gate σ(g_ws) at L4"); axes[2].set_ylim(0, 1); axes[2].grid(alpha=0.3); axes[2].legend(fontsize=8)
    axes[3].set_title("3-Epoch Rolling Composite"); axes[3].grid(alpha=0.3); axes[3].legend(fontsize=8)
    plt.tight_layout()
    fig.savefig(FIG_DIR / "training" / "a5_lite_three_seed_training_curves.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.3))
    for idx, s in enumerate(SEEDS):
        ve = val_payload["per_seed"][str(s)]
        g = pd.DataFrame(ve["threshold_grid"])
        axes[idx].plot(g["threshold"], g["dice"], lw=2.2, label="Dice / F1")
        axes[idx].plot(g["threshold"], g["iou"], lw=1.8, label="IoU")
        axes[idx].axvline(ve["selected_threshold"], color="red", ls=":", lw=1.8, label=f"τ*={ve['selected_threshold']:.2f}")
        axes[idx].set_title(f"A5-Lite S{s} Val Threshold Sweep"); axes[idx].set_ylim(0, 1.0); axes[idx].grid(alpha=0.3); axes[idx].legend(fontsize=8)
    plt.tight_layout()
    fig.savefig(FIG_DIR / "validation" / "a5_lite_val_threshold_curves.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    def val_stats(vp: Dict, name: str, params: int) -> Dict:
        rc = [float(vp["per_seed"][str(s)]["val_rolling_composite"]) for s in SEEDS]
        pa = [float(vp["per_seed"][str(s)]["val_pooled_pr_auc"]) for s in SEEDS]
        mo = [float(vp["per_seed"][str(s)]["val_macro_observable_pr_auc"]) for s in SEEDS]
        dc = [float(vp["per_seed"][str(s)]["metrics_at_selected_threshold"]["dice"]) for s in SEEDS]
        io = [float(vp["per_seed"][str(s)]["metrics_at_selected_threshold"]["iou"]) for s in SEEDS]
        ts = [float(vp["per_seed"][str(s)]["selected_threshold"]) for s in SEEDS]
        tm = round(sum(float(r.get("total_duration_min", 0.0)) for r in vp["run_summaries"]), 2)
        return {"model": name, "params": params, "train_min": tm, "taus": ts,
                "rComp_m": float(np.mean(rc)), "rComp_s": float(np.std(rc, ddof=1)),
                "pAP_m": float(np.mean(pa)), "pAP_s": float(np.std(pa, ddof=1)),
                "mObs_m": float(np.mean(mo)), "mObs_s": float(np.std(mo, ddof=1)),
                "dice_m": float(np.mean(dc)), "dice_s": float(np.std(dc, ddof=1)),
                "iou_m": float(np.mean(io)), "iou_s": float(np.std(io, ddof=1))}

    cmp_rows = [
        val_stats(json.loads(A1_VAL_JSON.read_text()), "A1: Siamese U-Net", 8_900_865),
        val_stats(json.loads(A2_VAL_JSON.read_text()), "A2: Siamese + Terrain Concat", 9_256_993),
        val_stats(json.loads(A3_VAL_JSON.read_text()), "A3: Siamese + Terrain FiLM", 14_316_001),
        val_stats(json.loads(A4_VAL_JSON.read_text()), "A4: Siamese + Watershed Only", 9_601_217),
        val_stats(json.loads(A5_VAL_JSON.read_text()), "A5: Full WST-MTUNet", 15_365_537),
        val_stats(json.loads(A6_VAL_JSON.read_text()), "A6: Capacity-Matched Siamese", 14_518_513),
        val_stats(val_payload, "A5-Lite: Bounded Gated WST-MTUNet v2", n_params),
    ]
    tot_min = round(sum(float(r.get("total_duration_min", 0.0)) for r in run_summaries), 2)
    lines = [
        "# PyroTerra V2.9 — Ablation A5-Lite (A5-v2) Report",
        "",
        "> **Strict Isolation:** Locked 66-sample test set (`20` events) was **NOT instantiated, read, or evaluated**.",
        "",
        f"- **Model:** `WSTMTUNetV2` (`{n_params:,}` trainable params; `terrain_base_filters=16`, bounded FiLM `alpha={DEFAULT_FILM_ALPHA}`, watershed pools `f_temp`, residual gate init `sigmoid({DEFAULT_WS_GATE_INIT_LOGIT}) ≈ 0.0998`).",
        f"- **Runtime:** `{tot_min:.2f} min` training / `{total_wall_min:.2f} min` wall on `{env_info['device_selected']}`.",
        "",
        "| Experiment | Params | Train (min) | Val `rComp` | Val Pooled PR-AUC | Val Macro Obs PR-AUC | Val Dice `@τ*` | Val IoU `@τ*` | Val `τ*` |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for r in cmp_rows:
        ts = ", ".join(f"{t:.2f}" for t in r["taus"])
        lines.append(
            f"| **{r['model']}** | `{r['params']:,}` | `{r['train_min']:.2f}` "
            f"| `{r['rComp_m']:.4f} ± {r['rComp_s']:.4f}` | `{r['pAP_m']:.4f} ± {r['pAP_s']:.4f}` "
            f"| `{r['mObs_m']:.4f} ± {r['mObs_s']:.4f}` | `{r['dice_m']:.4f} ± {r['dice_s']:.4f}` "
            f"| `{r['iou_m']:.4f} ± {r['iou_s']:.4f}` | `{ts}` |"
        )
    lines.extend(["", "## Reference Integrity", *[f"- `{k}`: `{v}`" for k, v in ref_hash_status.items()]])
    (REP_DIR / "a5_lite_wst_mtunet_v2_report.md").write_text("\n".join(lines) + "\n")


def main() -> None:
    t_all = time.time()
    ensure_dirs()
    frozen_cfg = json.loads(FROZEN_CFG_PATH.read_text())
    device, dev_note = select_device()
    print(f"[A5-LITE INIT] Device: {device} ({dev_note}) | PyTorch {torch.__version__}", flush=True)

    print("[PRE-FLIGHT] Verifying A1–A6 + protected V2.1-V2.7 reference hashes...", flush=True)
    verify_all_references_a1_to_a6()

    probe = build_a5_lite_model()
    n_params = sum(p.numel() for p in probe.parameters() if p.requires_grad)
    model_cfg = probe.get_config()
    del probe
    print(f"[A5-LITE INIT] Trainable params: {n_params:,}", flush=True)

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
        "test_accessed": False,
        "split_manifest_sha256": _sha256_file(SPLIT_CSV),
        "spectral_norm_sha256": _sha256_file(SPEC_NORM),
        "terrain_norm_sha256": _sha256_file(TER_NORM),
    }

    (CFG_DIR / "a5_lite_experiment_config.json").write_text(json.dumps({
        "experiment_id": "PyroTerra_V29_Ablation_A5_Lite_WSTMTUNetV2",
        "dataset_version": "cabuar_harmonized_v1",
        "dataset_root": str(PROC_ROOT.relative_to(PROJECT_ROOT)),
        "spectral_norm_json": str(SPEC_NORM.relative_to(PROJECT_ROOT)),
        "terrain_norm_json": str(TER_NORM.relative_to(PROJECT_ROOT)),
        "hybas_id_normalized": False,
        "model": {**model_cfg, "trainable_params": n_params},
        "training_protocol": frozen_cfg["training_protocol"],
        "seeds": list(SEEDS),
        "split_ids": split_ids,
    }, indent=2))

    val_cohen_d = compute_event_dnbr_cohen_d(ds_va)
    run_summaries = [
        train_one_seed(seed, device, frozen_cfg, ds_tr, ds_va, val_cohen_d, split_ids, n_params)
        for seed in SEEDS
    ]
    (VAL_DIR / "training_run_summaries.json").write_text(json.dumps(run_summaries, indent=2))

    val_payload = calibrate_val_only(device, ds_va, val_cohen_d, run_summaries)
    total_wall_min = round((time.time() - t_all) / 60.0, 2)

    print("[POST-FLIGHT] Re-verifying A1–A6 + protected V2.1-V2.7 reference hashes...", flush=True)
    ref_status = verify_all_references_a1_to_a6()
    generate_figures_and_report(run_summaries, val_payload, n_params, env_info, total_wall_min, ref_status)
    save_a5_lite_reference_manifest()
    print(f"\n[DONE] Ablation A5-Lite complete (val-only, test untouched) in {total_wall_min:.2f} min.", flush=True)


if __name__ == "__main__":
    main()
