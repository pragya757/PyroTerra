"""Stabilized 3-epoch rolling composite checkpoint selector (V2.1).

Motivated by Phase 6B.4 Investigation B:
  Selecting checkpoints from single-epoch pooled validation PR-AUC allowed one
  20 m event (60.9% of valid burned pixels) to trigger an Epoch 3 spike stop
  on A3_d4_seed2024 (2020/786775_345 PR-AUC = 0.0032), while macro 4-event
  performance was still improving (0.0432 -> 0.0919 at Epoch 18).

Proposed V2.1 score:
  raw_composite(e)     = w_pool * pooled_pr_auc(e) + w_macro * macro_obs_pr_auc(e)
  rolling_composite(e) = mean(raw_composite(max(1, e - W + 1) .. e))

Features:
  - Strictly forbids split == 'test'.
  - Transparently handles events with undefined PR-AUC (zero-pos / cloud-only).
  - Tracks & saves THREE separate checkpoints:
      1. best_pooled.pth
      2. best_macro_observable.pth
      3. best_composite.pth  (primary stabilized selector!)
  - Writes selection_history.csv and selection_summary.json.
  - Supports warmup epochs and patience-based early stopping on rolling composite.
"""

from __future__ import annotations

import csv
import json
from collections import deque
from pathlib import Path
from typing import Deque, Dict, List, Optional, Tuple

import numpy as np


class RollingCompositeCheckpointSelector:
    """Tracks validation history and saves best pooled, macro-observable, and rolling composite."""

    def __init__(
        self,
        save_dir: Path | str,
        rolling_window: int = 3,
        pooled_weight: float = 0.5,
        macro_observable_weight: float = 0.5,
        warmup_epochs: int = 10,
        early_stopping_patience: int = 15,
        early_stopping_min_delta: float = 1e-4,
        split: str = "val",
    ) -> None:
        if split == "test":
            raise PermissionError("Locked 'test' split cannot be used for checkpoint selection.")
        if rolling_window < 1:
            raise ValueError(f"rolling_window must be >= 1, got {rolling_window}.")
        if not np.isclose(pooled_weight + macro_observable_weight, 1.0):
            raise ValueError(
                f"Weights must sum to 1.0, got {pooled_weight} + {macro_observable_weight}."
            )

        self.save_dir = Path(save_dir)
        self.save_dir.mkdir(parents=True, exist_ok=True)
        self.rolling_window = int(rolling_window)
        self.w_pool = float(pooled_weight)
        self.w_macro = float(macro_observable_weight)
        self.warmup_epochs = int(warmup_epochs)
        self.patience = int(early_stopping_patience)
        self.min_delta = float(early_stopping_min_delta)
        self.split = split

        self._window: Deque[float] = deque(maxlen=self.rolling_window)
        self.history: List[Dict] = []

        self.best_pooled: Dict = {"epoch": None, "score": -np.inf, "metrics": None}
        self.best_macro_obs: Dict = {"epoch": None, "score": -np.inf, "metrics": None}
        self.best_composite: Dict = {"epoch": None, "score": -np.inf, "metrics": None}
        self.epochs_since_composite_improve: int = 0

    def _compute_raw_composite(
        self,
        pooled_pr_auc: Optional[float],
        macro_obs_pr_auc: Optional[float],
    ) -> Tuple[Optional[float], str]:
        """Combine pooled and macro observable PR-AUC safely, documenting any fallback."""
        if pooled_pr_auc is None and macro_obs_pr_auc is None:
            return None, "undefined_both_tiers"
        if macro_obs_pr_auc is None:
            return float(pooled_pr_auc), "fallback_pooled_only_no_observable_ap"
        if pooled_pr_auc is None:
            return float(macro_obs_pr_auc), "fallback_macro_obs_only"
        score = self.w_pool * float(pooled_pr_auc) + self.w_macro * float(macro_obs_pr_auc)
        return float(score), "composite_exact"

    def _save_payload(self, filename: str, payload: Optional[Dict], metadata: Dict) -> None:
        """Persist checkpoint metadata (and state_dict via torch if payload contains tensors)."""
        path = self.save_dir / filename
        if payload is not None:
            import torch
            torch.save({"model_state": payload, "metadata": metadata}, path)
        else:
            # Lightweight metadata-only marker for synthetic dry-runs without a model
            (self.save_dir / f"{Path(filename).stem}_meta.json").write_text(
                json.dumps(metadata, indent=2)
            )

    def step(
        self,
        epoch: int,
        eval_report: Dict,
        model_state: Optional[Dict] = None,
    ) -> Dict:
        """Update selector with one epoch's two-tier evaluation report.

        Returns a dict containing rolling score, saved checkpoint flags, and early_stop flag.
        """
        pooled_ap = eval_report["all_event_tier"]["pooled_pr_auc"]
        macro_obs_ap = eval_report["observable_event_tier"]["macro_pr_auc"]
        raw_comp, status = self._compute_raw_composite(pooled_ap, macro_obs_ap)

        if raw_comp is not None:
            self._window.append(raw_comp)
            rolling_comp = float(np.mean(self._window))
        else:
            rolling_comp = None

        saved_flags: List[str] = []
        eligible = epoch >= self.warmup_epochs

        row = {
            "epoch": int(epoch),
            "pooled_pr_auc": pooled_ap,
            "macro_all_pr_auc": eval_report["all_event_tier"]["macro_pr_auc"],
            "macro_observable_pr_auc": macro_obs_ap,
            "raw_composite": None if raw_comp is None else round(raw_comp, 6),
            "rolling_composite": None if rolling_comp is None else round(rolling_comp, 6),
            "window_len": len(self._window),
            "status": status,
            "warmup_complete": eligible,
            "saved": "",
        }

        if pooled_ap is not None and pooled_ap > self.best_pooled["score"]:
            self.best_pooled = {"epoch": int(epoch), "score": float(pooled_ap), "metrics": eval_report}
            self._save_payload(
                "best_pooled.pth",
                model_state,
                {"criterion": "pooled_pr_auc", "epoch": int(epoch), "score": float(pooled_ap)},
            )
            saved_flags.append("best_pooled")

        if macro_obs_ap is not None and macro_obs_ap > self.best_macro_obs["score"]:
            self.best_macro_obs = {"epoch": int(epoch), "score": float(macro_obs_ap), "metrics": eval_report}
            self._save_payload(
                "best_macro_observable.pth",
                model_state,
                {"criterion": "macro_observable_pr_auc", "epoch": int(epoch), "score": float(macro_obs_ap)},
            )
            saved_flags.append("best_macro_observable")

        # Stabilized composite checkpoint respects warmup to ignore early noisy spikes
        early_stop = False
        if rolling_comp is not None and eligible:
            if rolling_comp > self.best_composite["score"] + self.min_delta:
                self.best_composite = {"epoch": int(epoch), "score": float(rolling_comp), "metrics": eval_report}
                self.epochs_since_composite_improve = 0
                self._save_payload(
                    "best_composite.pth",
                    model_state,
                    {
                        "criterion": f"rolling{self.rolling_window}_composite",
                        "epoch": int(epoch),
                        "score": float(rolling_comp),
                        "raw_composite": float(raw_comp),
                        "pooled_pr_auc": pooled_ap,
                        "macro_observable_pr_auc": macro_obs_ap,
                    },
                )
                saved_flags.append("best_composite")
            else:
                self.epochs_since_composite_improve += 1
                if self.epochs_since_composite_improve >= self.patience:
                    early_stop = True

        row["saved"] = ",".join(saved_flags)
        row["epochs_since_improve"] = self.epochs_since_composite_improve
        row["early_stop"] = early_stop
        self.history.append(row)

        return {
            "epoch": int(epoch),
            "raw_composite": row["raw_composite"],
            "rolling_composite": row["rolling_composite"],
            "saved": saved_flags,
            "early_stop": early_stop,
            "status": status,
        }

    def export_artifacts(self) -> Tuple[Path, Path]:
        """Write selection_history.csv and selection_summary.json under save_dir."""
        csv_path = self.save_dir / "selection_history.csv"
        if self.history:
            fields = list(self.history[0].keys())
            with csv_path.open("w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=fields)
                writer.writeheader()
                writer.writerows(self.history)

        summary = {
            "config": {
                "rolling_window": self.rolling_window,
                "pooled_weight": self.w_pool,
                "macro_observable_weight": self.w_macro,
                "warmup_epochs": self.warmup_epochs,
                "early_stopping_patience": self.patience,
                "early_stopping_min_delta": self.min_delta,
                "split": self.split,
            },
            "best_pooled": {
                "epoch": self.best_pooled["epoch"],
                "score": None if self.best_pooled["epoch"] is None else round(self.best_pooled["score"], 6),
            },
            "best_macro_observable": {
                "epoch": self.best_macro_obs["epoch"],
                "score": None if self.best_macro_obs["epoch"] is None else round(self.best_macro_obs["score"], 6),
            },
            "best_composite": {
                "epoch": self.best_composite["epoch"],
                "score": None if self.best_composite["epoch"] is None else round(self.best_composite["score"], 6),
            },
            "total_epochs_recorded": len(self.history),
        }
        json_path = self.save_dir / "selection_summary.json"
        json_path.write_text(json.dumps(summary, indent=2))
        return csv_path, json_path
