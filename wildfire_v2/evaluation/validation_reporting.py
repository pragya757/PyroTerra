"""Two-tier validation reporting for wildfire burned-area segmentation (V2.1).

Implements:
  Tier 1 — All-event validation (RETAINS every event, including zero-TP & cloud-occluded).
  Tier 2 — Spectrally observable-event validation (diagnostic subset qualifying on
           pre-registered, MODEL-INDEPENDENT optical separability: valid_pos_px >= min_pos
           and raw dNBR Cohen's d >= min_cohen_d).

Also computes:
  - Exact continuous Average Precision (PR-AUC) matching sklearn's step-wise AP.
  - Pooled & macro event-level PR-AUC.
  - Per-event TP, FP, TN, FN, Precision, Recall, Dice/F1, IoU, valid pixel counts.
  - Graceful handling of zero-positive / cloud-only events (FP-only reporting, no NaN!).
  - Optional SCL land-cover false-positive stratification.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np


@dataclass(frozen=True)
class EventEvalInput:
    """Validation predictions and ground truth for one event (flattened or 2D)."""

    event_id: str
    probs: np.ndarray              # float32 continuous probabilities in [0, 1]
    targets: np.ndarray            # uint8 binary target (0 or 1)
    valid_mask: np.ndarray         # bool valid pixels (True = evaluated)
    dnbr_cohen_d: Optional[float]  # precomputed model-independent input separability
    scl_after: Optional[np.ndarray] = None  # optional post-fire SCL for FP audit
    split: str = "val"


def compute_average_precision(y_true: np.ndarray, y_score: np.ndarray) -> Optional[float]:
    """Compute exact step-wise Average Precision (PR-AUC) in pure NumPy.

    Returns None when y_true has zero positives or zero negatives (undefined AP).
    """
    y = np.asarray(y_true, dtype=np.int8).ravel()
    s = np.asarray(y_score, dtype=np.float64).ravel()
    if y.size == 0 or y.size != s.size:
        raise ValueError("y_true and y_score must be non-empty and equal length.")
    if not np.all(np.isfinite(s)):
        raise ValueError("y_score contains NaN or Inf values on valid pixels.")
    n_pos = int(np.sum(y == 1))
    n_neg = int(y.size - n_pos)
    if n_pos == 0 or n_neg == 0:
        return None

    # Sort descending by score; stable sort ensures deterministic tie handling
    order = np.argsort(-s, kind="mergesort")
    y_sorted = y[order]
    s_sorted = s[order]

    # Distinct score indices (standard exact AP over score ties)
    distinct = np.where(np.diff(s_sorted) != 0)[0]
    thr_idxs = np.concatenate([distinct, np.array([y_sorted.size - 1])])

    tps = np.cumsum(y_sorted == 1, dtype=np.float64)[thr_idxs]
    fps = (thr_idxs + 1).astype(np.float64) - tps
    precision = tps / np.maximum(tps + fps, 1.0)
    recall = tps / float(n_pos)

    recall_prev = np.concatenate([[0.0], recall[:-1]])
    ap = float(np.sum((recall - recall_prev) * precision))
    return ap


def compute_binary_confusion_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.5,
) -> Dict:
    """Compute TP/FP/TN/FN, Precision, Recall, Dice/F1, IoU on valid pixels only."""
    y = np.asarray(y_true, dtype=np.uint8).ravel()
    p = np.asarray(y_prob, dtype=np.float64).ravel()
    pred = (p >= threshold).astype(np.uint8)

    tp = int(np.sum((pred == 1) & (y == 1)))
    fp = int(np.sum((pred == 1) & (y == 0)))
    tn = int(np.sum((pred == 0) & (y == 0)))
    fn = int(np.sum((pred == 0) & (y == 1)))

    n_valid = tp + fp + tn + fn
    n_pos = tp + fn
    n_neg = tn + fp

    precision = float(tp / (tp + fp)) if (tp + fp) > 0 else (0.0 if n_pos > 0 else None)
    recall = float(tp / (tp + fn)) if (tp + fn) > 0 else None
    dice = float(2 * tp / (2 * tp + fp + fn)) if (2 * tp + fp + fn) > 0 else (0.0 if n_pos > 0 else None)
    iou = float(tp / (tp + fp + fn)) if (tp + fp + fn) > 0 else (0.0 if n_pos > 0 else None)
    fp_rate = float(fp / n_neg) if n_neg > 0 else None

    return {
        "threshold": round(float(threshold), 4),
        "valid_px": n_valid,
        "valid_pos_px": n_pos,
        "valid_neg_px": n_neg,
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "precision": None if precision is None else round(precision, 6),
        "recall": None if recall is None else round(recall, 6),
        "dice": None if dice is None else round(dice, 6),
        "iou": None if iou is None else round(iou, 6),
        "fp_rate": None if fp_rate is None else round(fp_rate, 8),
    }


def qualify_observable_event(
    valid_pos_px: int,
    dnbr_cohen_d: Optional[float],
    min_valid_pos_px: int = 25,
    min_dnbr_cohen_d: float = 0.50,
) -> Tuple[bool, str]:
    """Classify whether an event enters the Spectrally Observable diagnostic tier.

    Uses model-independent precomputed optical separability ONLY.
    """
    if valid_pos_px < min_valid_pos_px:
        return False, f"insufficient_valid_pos_px ({valid_pos_px} < {min_valid_pos_px})"
    if dnbr_cohen_d is None:
        return False, "missing_dnbr_cohen_d"
    if dnbr_cohen_d < min_dnbr_cohen_d:
        return False, f"low_optical_separability (d={dnbr_cohen_d:.3f} < {min_dnbr_cohen_d:.2f})"
    return True, f"observable (pos={valid_pos_px}, d={dnbr_cohen_d:.3f})"


def _aggregate_tier(
    event_records: Sequence[Dict],
    pooled_y: np.ndarray,
    pooled_p: np.ndarray,
    threshold: float,
) -> Dict:
    """Compute pooled & macro metrics for a subset of events."""
    if not event_records or pooled_y.size == 0:
        return {
            "num_events": 0,
            "num_events_with_ap": 0,
            "pooled_pr_auc": None,
            "macro_pr_auc": None,
            "pooled_confusion": None,
        }
    pooled_ap = compute_average_precision(pooled_y, pooled_p)
    pooled_cm = compute_binary_confusion_metrics(pooled_y, pooled_p, threshold=threshold)
    aps = [r["pr_auc"] for r in event_records if r["pr_auc"] is not None]
    macro_ap = float(np.mean(aps)) if aps else None
    return {
        "num_events": len(event_records),
        "num_events_with_ap": len(aps),
        "event_ids": [r["event_id"] for r in event_records],
        "pooled_pr_auc": None if pooled_ap is None else round(pooled_ap, 6),
        "macro_pr_auc": None if macro_ap is None else round(macro_ap, 6),
        "pooled_confusion": pooled_cm,
    }


def evaluate_two_tier_validation(
    events: Sequence[EventEvalInput],
    threshold: float = 0.50,
    min_valid_pos_px: int = 25,
    min_dnbr_cohen_d: float = 0.50,
    forbid_test_split: bool = True,
) -> Dict:
    """Run two-tier validation reporting over a list of events.

    Strictly refuses split == 'test' when forbid_test_split=True.
    """
    if not events:
        raise ValueError("evaluate_two_tier_validation received zero events.")

    per_event: Dict[str, Dict] = {}
    all_y_list: List[np.ndarray] = []
    all_p_list: List[np.ndarray] = []
    obs_y_list: List[np.ndarray] = []
    obs_p_list: List[np.ndarray] = []
    all_records: List[Dict] = []
    obs_records: List[Dict] = []
    non_obs_records: List[Dict] = []

    for ev in events:
        if forbid_test_split and ev.split == "test":
            raise PermissionError(
                f"Event '{ev.event_id}' belongs to locked 'test' split; forbidden in validation reporting."
            )
        if ev.probs.shape != ev.targets.shape or ev.probs.shape != ev.valid_mask.shape:
            raise ValueError(f"Shape mismatch inside EventEvalInput for '{ev.event_id}'.")

        vm = ev.valid_mask.astype(bool)
        yv = ev.targets[vm].astype(np.uint8)
        pv = ev.probs[vm].astype(np.float64)

        if yv.size == 0:
            rec = {
                "event_id": ev.event_id,
                "valid_px": 0,
                "valid_pos_px": 0,
                "valid_neg_px": 0,
                "dnbr_cohen_d": ev.dnbr_cohen_d,
                "observable": False,
                "qualification_reason": "empty_valid_mask",
                "pr_auc": None,
                "metrics": None,
                "fp_scl_counts": None,
            }
            per_event[ev.event_id] = rec
            all_records.append(rec)
            non_obs_records.append(rec)
            continue

        ap = compute_average_precision(yv, pv)
        cm = compute_binary_confusion_metrics(yv, pv, threshold=threshold)
        is_obs, reason = qualify_observable_event(
            cm["valid_pos_px"], ev.dnbr_cohen_d, min_valid_pos_px, min_dnbr_cohen_d
        )

        fp_scl_counts = None
        if ev.scl_after is not None:
            scl_v = ev.scl_after[vm]
            fp_sel = (pv >= threshold) & (yv == 0)
            if np.any(fp_sel):
                vals, cnts = np.unique(scl_v[fp_sel], return_counts=True)
                fp_scl_counts = {int(k): int(v) for k, v in zip(vals, cnts)}
            else:
                fp_scl_counts = {}

        rec = {
            "event_id": ev.event_id,
            "valid_px": cm["valid_px"],
            "valid_pos_px": cm["valid_pos_px"],
            "valid_neg_px": cm["valid_neg_px"],
            "dnbr_cohen_d": ev.dnbr_cohen_d,
            "observable": is_obs,
            "qualification_reason": reason,
            "pr_auc": None if ap is None else round(ap, 6),
            "metrics": cm,
            "fp_scl_counts": fp_scl_counts,
        }
        per_event[ev.event_id] = rec
        all_records.append(rec)
        all_y_list.append(yv)
        all_p_list.append(pv)
        if is_obs:
            obs_records.append(rec)
            obs_y_list.append(yv)
            obs_p_list.append(pv)
        else:
            non_obs_records.append(rec)

    all_y = np.concatenate(all_y_list) if all_y_list else np.empty(0, dtype=np.uint8)
    all_p = np.concatenate(all_p_list) if all_p_list else np.empty(0, dtype=np.float64)
    obs_y = np.concatenate(obs_y_list) if obs_y_list else np.empty(0, dtype=np.uint8)
    obs_p = np.concatenate(obs_p_list) if obs_p_list else np.empty(0, dtype=np.float64)

    all_tier = _aggregate_tier(all_records, all_y, all_p, threshold)
    obs_tier = _aggregate_tier(obs_records, obs_y, obs_p, threshold)

    obs_aps = [r["pr_auc"] for r in obs_records if r["pr_auc"] is not None]
    non_obs_aps = [r["pr_auc"] for r in non_obs_records if r["pr_auc"] is not None]
    tier_gap = {
        "observable_macro_pr_auc": round(float(np.mean(obs_aps)), 6) if obs_aps else None,
        "non_observable_macro_pr_auc": round(float(np.mean(non_obs_aps)), 6) if non_obs_aps else None,
        "macro_pr_auc_delta": (
            round(float(np.mean(obs_aps) - np.mean(non_obs_aps)), 6)
            if (obs_aps and non_obs_aps)
            else None
        ),
    }

    return {
        "threshold": round(float(threshold), 4),
        "qualification_rule": {
            "min_valid_pos_px": min_valid_pos_px,
            "min_dnbr_cohen_d": min_dnbr_cohen_d,
        },
        "all_event_tier": all_tier,
        "observable_event_tier": obs_tier,
        "non_observable_event_ids": [r["event_id"] for r in non_obs_records],
        "tier_difference_summary": tier_gap,
        "per_event": per_event,
    }
