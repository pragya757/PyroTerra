"""Dataset loaders, label mappers, and input-contract validators (Phase 6A.2).

Strictly separates:
  - burn2scar (9-ch post-fire Sentinel-2 L1C TOA; burn + 4-class scar_age)
  - FLOGA     (18-ch pre+post Sentinel-2 L2A BOA; burn ONLY)

Scientific guarantees enforced here (NO training performed in this module):
  1. Explicit burn2scar scar-age remapping:
       0 -> 0 (non-burn)
       2 -> 1 (fresh burn, 0-90 d)
       3 -> 2 (old burn, 91-365 d)
       7 -> 3 (older burn, >365 d)
     Raw codes 1 (unused), 4 (cloud), 5 (cloud shadow), 6 (water), and 255 (nodata)
     are explicitly ignored (effective_valid=False, scar_age=-100) in BOTH losses
     and evaluation metrics.
  2. Explicit FLOGA 18-channel ordering:
       Channels 0..8  : pre-fire  [B02, B03, B04, B05, B06, B07, B8A, B11, B12]
       Channels 9..17 : post-fire [B02, B03, B04, B05, B06, B07, B8A, B11, B12]
  3. Dataset-specific train-only z-score normalization validated against norm_stats.json
     (burn2scar_s2_l1c_9band vs. floga_s2_l2a_9band kept strictly separate).
  4. Invalid and padded image pixels are set to 0.0 AFTER z-scoring so padded tiles
     cannot inject large negative (-3 to -6 sigma) artifacts into convolutions.
  5. Class/positive weight calculation strictly refuses val/test splits.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset

EXPECTED_S2_9: Tuple[str, ...] = (
    "B02", "B03", "B04", "B05", "B06", "B07", "B8A", "B11", "B12"
)
CANON_S2_9: Tuple[str, ...] = (
    "Blue", "Green", "Red", "RE1", "RE2", "RE3", "NIR_Narrow", "SWIR1", "SWIR2"
)

NORM_KEY_BURN2SCAR = "burn2scar_s2_l1c_9band"
NORM_KEY_FLOGA = "floga_s2_l2a_9band"

IGNORE_INDEX = -100

# Explicit burn2scar raw mask -> 4-class scar_age mapping (water 6 is IGNORED)
BURN2SCAR_AGE_MAP: Dict[int, int] = {
    0: 0,  # clear (non-burn)
    2: 1,  # fresh burn (0-90 d)
    3: 2,  # old burn (91-365 d)
    7: 3,  # older burn (>365 d)
}
BURN2SCAR_BURN_CODES: Tuple[int, ...] = (2, 3, 7)
BURN2SCAR_IGNORED_CODES: Tuple[int, ...] = (1, 4, 5, 6, 255)  # unused, cloud, shadow, water, nodata
BURN2SCAR_KNOWN_CODES: Tuple[int, ...] = tuple(sorted(set(BURN2SCAR_AGE_MAP) | set(BURN2SCAR_IGNORED_CODES)))

FLOGA_ALLOWED_LABELS: Tuple[int, ...] = (0, 1, 2)  # 0=unburned, 1=target burn, 2=other fire (ignore)
FLOGA_CHANNEL_ORDER = (
    "pre:[B02,B03,B04,B05,B06,B07,B8A,B11,B12] (0..8); "
    "post:[B02,B03,B04,B05,B06,B07,B8A,B11,B12] (9..17)"
)


def load_and_validate_norm_stats(
    norm_stats_path: Path | str,
    dataset_key: str,
    expected_bands: Sequence[str] = EXPECTED_S2_9,
) -> Tuple[np.ndarray, np.ndarray, Dict]:
    """Load train-only z-score statistics and verify split provenance and band order."""
    p = Path(norm_stats_path)
    all_stats = json.loads(p.read_text())
    if dataset_key not in all_stats:
        raise KeyError(
            f"Normalization key '{dataset_key}' not found in {p}. Available: {sorted(all_stats)}"
        )
    entry = all_stats[dataset_key]
    if entry.get("computed_from_split") != "train_only":
        raise ValueError(
            f"Refusing normalization stats '{dataset_key}': computed_from_split="
            f"{entry.get('computed_from_split')!r} (expected 'train_only')."
        )
    bands = tuple(entry.get("bands", ()))
    exp = tuple(expected_bands)
    if bands != exp:
        raise ValueError(
            f"Band order mismatch in norm_stats['{dataset_key}']: got {bands}, expected {exp}."
        )
    mean = np.asarray(entry["mean"], dtype=np.float32)
    std = np.asarray(entry["std"], dtype=np.float32)
    if mean.shape != (len(exp),) or std.shape != (len(exp),):
        raise ValueError(f"Expected mean/std length {len(exp)}, got {mean.shape}/{std.shape}.")
    if not np.all(np.isfinite(mean)) or not np.all(np.isfinite(std)) or np.any(std <= 0.0):
        raise ValueError(f"Invalid mean/std values in norm_stats['{dataset_key}'].")
    return mean, std, entry


def validate_input_contract(
    x: np.ndarray | torch.Tensor,
    mode: str,
    band_names: Sequence[str],
    norm_stats_key: str,
    post_band_names: Optional[Sequence[str]] = None,
) -> None:
    """Validate channel count, exact band ordering, and dataset-specific norm key before model input."""
    exp = tuple(EXPECTED_S2_9)
    if mode == "burn2scar":
        if norm_stats_key != NORM_KEY_BURN2SCAR:
            raise ValueError(
                f"burn2scar must use norm_stats_key='{NORM_KEY_BURN2SCAR}', got '{norm_stats_key}'."
            )
        if tuple(band_names) != exp:
            raise ValueError(f"burn2scar band order mismatch: got {tuple(band_names)}, expected {exp}.")
        if x.shape[-3] != 9:
            raise ValueError(f"burn2scar expects 9 channels, got shape {tuple(x.shape)}.")
    elif mode == "floga":
        if norm_stats_key != NORM_KEY_FLOGA:
            raise ValueError(
                f"FLOGA must use norm_stats_key='{NORM_KEY_FLOGA}', got '{norm_stats_key}'."
            )
        if tuple(band_names) != exp:
            raise ValueError(f"FLOGA pre band order mismatch: got {tuple(band_names)}, expected {exp}.")
        if post_band_names is None or tuple(post_band_names) != exp:
            raise ValueError(
                f"FLOGA post band order mismatch: got {post_band_names}, expected {exp}."
            )
        if x.shape[-3] != 18:
            raise ValueError(f"FLOGA expects 18 channels (pre 0..8, post 9..17), got shape {tuple(x.shape)}.")
    else:
        raise ValueError(f"Unsupported mode '{mode}'. Choose 'burn2scar' or 'floga'.")


def normalize_and_mask(
    img: np.ndarray,
    mean: np.ndarray,
    std: np.ndarray,
    valid_mask: np.ndarray,
) -> np.ndarray:
    """Apply channel-wise z-score normalization, then zero ALL invalid/padded pixels.

    img: (C, H, W) float32; mean/std: (C,) float32; valid_mask: (H, W) bool.
    """
    if img.ndim != 3:
        raise ValueError(f"Expected 3D image (C, H, W), got shape {img.shape}.")
    c, h, w = img.shape
    if mean.shape != (c,) or std.shape != (c,):
        raise ValueError(f"mean/std shape {mean.shape}/{std.shape} does not match C={c}.")
    if valid_mask.shape != (h, w):
        raise ValueError(f"valid_mask shape {valid_mask.shape} does not match HxW=({h}, {w}).")

    vm = valid_mask.astype(bool)
    # Replace non-finite invalid pixels before arithmetic to avoid propagating NaN warnings
    clean = np.where(vm[None, :, :], img.astype(np.float32, copy=False), 0.0)
    out = (clean - mean[:, None, None]) / std[:, None, None]
    out[:, ~vm] = 0.0
    if np.any(vm) and not np.all(np.isfinite(out[:, vm])):
        raise ValueError("Non-finite value detected inside valid_mask after normalization.")
    return out.astype(np.float32, copy=False)


def stack_floga_pre_post(
    pre: np.ndarray,
    post: np.ndarray,
    pre_bands: Sequence[str],
    post_bands: Sequence[str],
) -> np.ndarray:
    """Enforce FLOGA 18-channel ordering: pre [0..8] then post [9..17]."""
    exp = tuple(EXPECTED_S2_9)
    if tuple(pre_bands) != exp:
        raise ValueError(f"FLOGA pre band order mismatch: got {tuple(pre_bands)}, expected {exp}.")
    if tuple(post_bands) != exp:
        raise ValueError(f"FLOGA post band order mismatch: got {tuple(post_bands)}, expected {exp}.")
    if pre.ndim != 3 or post.ndim != 3 or pre.shape != post.shape or pre.shape[0] != 9:
        raise ValueError(
            f"FLOGA expects pre and post both shaped (9, H, W); got {pre.shape} and {post.shape}."
        )
    stacked = np.concatenate([pre, post], axis=0).astype(np.float32, copy=False)
    if stacked.shape[0] != 18:
        raise RuntimeError(f"Expected 18 stacked channels, got {stacked.shape[0]}.")
    return stacked


def map_burn2scar_targets(
    raw_mask: np.ndarray,
    valid_mask: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Explicitly map burn2scar raw mask codes to binary burn, 4-class scar_age, and effective valid mask.

    Mapping:
      0 -> scar_age 0 (non-burn), burn 0.0
      2 -> scar_age 1 (fresh burn), burn 1.0
      3 -> scar_age 2 (old burn), burn 1.0
      7 -> scar_age 3 (older burn), burn 1.0
      1 (unused), 4 (cloud), 5 (shadow), 6 (water), 255 (nodata) ->
          effective_valid = False, scar_age = -100 (IGNORE_INDEX), burn = 0.0 (masked out).

    Returns:
      burn            : (1, H, W) float32 in {0.0, 1.0}
      scar_age        : (H, W) int64 in {0, 1, 2, 3, -100}
      effective_valid : (H, W) bool
    """
    if raw_mask.ndim != 2 or valid_mask.shape != raw_mask.shape:
        raise ValueError(
            f"Expected matching 2D raw_mask & valid_mask; got {raw_mask.shape} and {valid_mask.shape}."
        )
    uniq = set(np.unique(raw_mask).tolist())
    unknown = uniq - set(BURN2SCAR_KNOWN_CODES)
    if unknown:
        raise ValueError(
            f"Unexpected burn2scar raw mask code(s) {sorted(unknown)}; "
            f"allowed={list(BURN2SCAR_KNOWN_CODES)}."
        )

    ignored = np.isin(raw_mask, BURN2SCAR_IGNORED_CODES)
    eff_valid = valid_mask.astype(bool) & (~ignored)

    scar_age = np.full(raw_mask.shape, IGNORE_INDEX, dtype=np.int64)
    for raw_code, cls_idx in BURN2SCAR_AGE_MAP.items():
        scar_age[(raw_mask == raw_code) & eff_valid] = cls_idx

    burn_2d = np.zeros(raw_mask.shape, dtype=np.float32)
    burn_2d[np.isin(raw_mask, BURN2SCAR_BURN_CODES) & eff_valid] = 1.0
    burn = burn_2d[None, :, :]  # (1, H, W)
    return burn, scar_age, eff_valid


def map_floga_targets(
    raw_label: np.ndarray,
    valid_mask: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Map FLOGA label {0, 1, 2} to binary burn (1, H, W) and effective_valid (H, W).

    Label 2 ('other fires same year' & ceil-padding) is explicitly excluded.
    """
    if raw_label.ndim != 2 or valid_mask.shape != raw_label.shape:
        raise ValueError(
            f"Expected matching 2D raw_label & valid_mask; got {raw_label.shape} and {valid_mask.shape}."
        )
    uniq = set(np.unique(raw_label).tolist())
    unknown = uniq - set(FLOGA_ALLOWED_LABELS)
    if unknown:
        raise ValueError(f"Unexpected FLOGA label value(s) {sorted(unknown)}; allowed=(0, 1, 2).")

    eff_valid = valid_mask.astype(bool) & (raw_label != 2)
    burn_2d = ((raw_label == 1) & eff_valid).astype(np.float32)
    return burn_2d[None, :, :], eff_valid


class Burn2ScarDataset(Dataset):
    """PyTorch Dataset for Phase 5B burn2scar 9-ch post-fire Sentinel-2 L1C patches."""

    def __init__(
        self,
        data_root: Path | str,
        split: str,
        norm_stats_path: Optional[Path | str] = None,
        drop_empty_valid: bool = False,
    ) -> None:
        if split not in ("train", "val", "test"):
            raise ValueError(f"Invalid split '{split}'. Expected 'train', 'val', or 'test'.")
        self.data_root = Path(data_root)
        self.split = split
        self.norm_stats_key = NORM_KEY_BURN2SCAR
        ns_path = Path(norm_stats_path) if norm_stats_path is not None else self.data_root / "norm_stats.json"
        self.mean, self.std, self.norm_meta = load_and_validate_norm_stats(
            ns_path, self.norm_stats_key, EXPECTED_S2_9
        )

        all_files = sorted((self.data_root / "burn2scar" / split).glob("*.npz"))
        if not all_files:
            raise FileNotFoundError(f"No burn2scar .npz files found under {self.data_root / 'burn2scar' / split}")

        self.files: List[Path] = []
        if drop_empty_valid:
            for f in all_files:
                with np.load(f, allow_pickle=False) as z:
                    _, _, eff_vm = map_burn2scar_targets(z["mask"], z["valid_mask"])
                    if np.any(eff_vm):
                        self.files.append(f)
        else:
            self.files = all_files

    def __len__(self) -> int:
        return len(self.files)

    def __getitem__(self, idx: int) -> Dict:
        f = self.files[idx]
        with np.load(f, allow_pickle=False) as z:
            raw_img = z["image"]
            raw_mask = z["mask"]
            raw_vm = z["valid_mask"]
            band_names = tuple(z["band_names"].tolist())
            canon_names = tuple(z["canonical_names"].tolist())

        if canon_names != CANON_S2_9:
            raise ValueError(f"Canonical band mismatch in {f.name}: {canon_names}")
        validate_input_contract(raw_img, "burn2scar", band_names, self.norm_stats_key)

        burn, scar_age, eff_vm = map_burn2scar_targets(raw_mask, raw_vm)
        x = normalize_and_mask(raw_img, self.mean, self.std, eff_vm)
        return {
            "image": torch.from_numpy(x),
            "burn": torch.from_numpy(burn),
            "scar_age": torch.from_numpy(scar_age),
            "valid_mask": torch.from_numpy(eff_vm),
            "patch_id": f.stem,
            "norm_stats_key": self.norm_stats_key,
            "band_names": list(band_names),
        }


class FlogaS2Dataset(Dataset):
    """PyTorch Dataset for Phase 5B FLOGA 18-ch pre+post Sentinel-2 L2A patches.

    Enforces channels 0..8 = pre-fire, 9..17 = post-fire in exact EXPECTED_S2_9 order.
    """

    def __init__(
        self,
        data_root: Path | str,
        split: str,
        norm_stats_path: Optional[Path | str] = None,
        drop_empty_valid: bool = True,
    ) -> None:
        if split not in ("train", "val", "test"):
            raise ValueError(f"Invalid split '{split}'. Expected 'train', 'val', or 'test'.")
        self.data_root = Path(data_root)
        self.split = split
        self.norm_stats_key = NORM_KEY_FLOGA
        ns_path = Path(norm_stats_path) if norm_stats_path is not None else self.data_root / "norm_stats.json"
        self.mean, self.std, self.norm_meta = load_and_validate_norm_stats(
            ns_path, self.norm_stats_key, EXPECTED_S2_9
        )
        self.mean_18 = np.concatenate([self.mean, self.mean], axis=0)
        self.std_18 = np.concatenate([self.std, self.std], axis=0)

        all_files = sorted((self.data_root / "floga_s2" / split).glob("*.npz"))
        if not all_files:
            raise FileNotFoundError(f"No FLOGA .npz files found under {self.data_root / 'floga_s2' / split}")

        self.files: List[Path] = []
        self.dropped_empty_valid = 0
        if drop_empty_valid:
            for f in all_files:
                with np.load(f, allow_pickle=False) as z:
                    _, eff_vm = map_floga_targets(z["label"], z["valid_mask"])
                    if np.any(eff_vm):
                        self.files.append(f)
                    else:
                        self.dropped_empty_valid += 1
        else:
            self.files = all_files

    def __len__(self) -> int:
        return len(self.files)

    def __getitem__(self, idx: int) -> Dict:
        f = self.files[idx]
        with np.load(f, allow_pickle=False) as z:
            pre = z["pre"]
            post = z["post"]
            raw_lbl = z["label"]
            raw_vm = z["valid_mask"]
            band_names = tuple(z["band_names"].tolist())
            canon_names = tuple(z["canonical_names"].tolist())

        if canon_names != CANON_S2_9:
            raise ValueError(f"Canonical band mismatch in {f.name}: {canon_names}")

        stacked = stack_floga_pre_post(pre, post, band_names, band_names)
        validate_input_contract(stacked, "floga", band_names, self.norm_stats_key, post_band_names=band_names)

        burn, eff_vm = map_floga_targets(raw_lbl, raw_vm)
        x = normalize_and_mask(stacked, self.mean_18, self.std_18, eff_vm)
        return {
            "image": torch.from_numpy(x),
            "burn": torch.from_numpy(burn),
            "valid_mask": torch.from_numpy(eff_vm),
            "patch_id": f.stem,
            "norm_stats_key": self.norm_stats_key,
            "channel_order": FLOGA_CHANNEL_ORDER,
        }


def compute_burn2scar_train_weights(dataset: Burn2ScarDataset) -> Dict:
    """Compute exact train-only burn pos_weight and 4-class scar_age weights (ignoring 1,4,5,6,255)."""
    if dataset.split != "train":
        raise ValueError(
            f"Refusing to compute loss weights from split='{dataset.split}'; only 'train' is allowed!"
        )
    cls_counts = np.zeros(4, dtype=np.int64)
    ignored_counts: Dict[int, int] = {c: 0 for c in BURN2SCAR_IGNORED_CODES}
    burn_pos = 0
    burn_neg = 0
    for f in dataset.files:
        with np.load(f, allow_pickle=False) as z:
            raw_mask = z["mask"]
            raw_vm = z["valid_mask"]
        burn, scar_age, eff_vm = map_burn2scar_targets(raw_mask, raw_vm)
        for c in range(4):
            cls_counts[c] += int(((scar_age == c) & eff_vm).sum())
        for ic in BURN2SCAR_IGNORED_CODES:
            ignored_counts[ic] += int((raw_mask == ic).sum())
        burn_pos += int(((burn[0] == 1.0) & eff_vm).sum())
        burn_neg += int(((burn[0] == 0.0) & eff_vm).sum())

    total_valid = int(cls_counts.sum())
    if total_valid == 0 or burn_pos == 0 or np.any(cls_counts == 0):
        raise RuntimeError(f"Invalid zero count in burn2scar train split: {cls_counts.tolist()}")
    inv_freq = total_valid / (4.0 * cls_counts.astype(np.float64))
    pos_weight = burn_neg / float(burn_pos)
    return {
        "computed_from_split": "train_only",
        "num_patches": len(dataset.files),
        "ignored_raw_codes": list(BURN2SCAR_IGNORED_CODES),
        "ignored_raw_pixel_counts": ignored_counts,
        "valid_pixels_total": total_valid,
        "burn_neg_px": burn_neg,
        "burn_pos_px": burn_pos,
        "burn_pos_frac": round(burn_pos / total_valid, 6),
        "burn_pos_weight_raw": round(pos_weight, 6),
        "burn_pos_weight_sqrt": round(float(np.sqrt(pos_weight)), 6),
        "scar_age_class_names": ["non_burn", "fresh_burn_0_90d", "old_burn_91_365d", "older_burn_gt_365d"],
        "scar_age_class_counts": [int(x) for x in cls_counts.tolist()],
        "scar_age_class_fracs": [round(float(x / total_valid), 6) for x in cls_counts.tolist()],
        "scar_age_weights_inv_freq": [round(float(x), 6) for x in inv_freq.tolist()],
    }


def compute_floga_train_weights(dataset: FlogaS2Dataset) -> Dict:
    """Compute exact train-only FLOGA burn pos_weight from the effective training DataLoader patches."""
    if dataset.split != "train":
        raise ValueError(
            f"Refusing to compute loss weights from split='{dataset.split}'; only 'train' is allowed!"
        )
    burn_pos = 0
    burn_neg = 0
    label2_ignored = 0
    pos_patches = 0
    neg_patches = 0
    for f in dataset.files:
        with np.load(f, allow_pickle=False) as z:
            raw_lbl = z["label"]
            raw_vm = z["valid_mask"]
        burn, eff_vm = map_floga_targets(raw_lbl, raw_vm)
        bp = int(((burn[0] == 1.0) & eff_vm).sum())
        bn = int(((burn[0] == 0.0) & eff_vm).sum())
        burn_pos += bp
        burn_neg += bn
        label2_ignored += int((raw_lbl == 2).sum())
        if bp > 0:
            pos_patches += 1
        else:
            neg_patches += 1

    total_valid = burn_pos + burn_neg
    if total_valid == 0 or burn_pos == 0:
        raise RuntimeError(f"Invalid zero count in FLOGA train split: pos={burn_pos}, valid={total_valid}")
    pos_weight = burn_neg / float(burn_pos)
    return {
        "computed_from_split": "train_only",
        "sampling_strategy": "positive_patch_aware_stride128_plus_fire_centered_with_3to1_land_negatives",
        "num_patches": len(dataset.files),
        "pos_patches": pos_patches,
        "neg_patches": neg_patches,
        "valid_pixels_total": total_valid,
        "burn_neg_px": burn_neg,
        "burn_pos_px": burn_pos,
        "label2_ignored_px": label2_ignored,
        "burn_pos_frac": round(burn_pos / total_valid, 6),
        "burn_pos_weight_raw": round(pos_weight, 6),
        "burn_pos_weight_sqrt": round(float(np.sqrt(pos_weight)), 6),
    }
