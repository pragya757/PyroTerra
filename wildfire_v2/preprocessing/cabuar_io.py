"""Dedicated CaBuAr (California Burned Areas) dataset loader for PyroTerra V2.5+.

Reuses the shared canonical 9-band constant (`CANONICAL_S2_9`) from `floga_io.py`
without modifying any FLOGA preprocessing or model architecture files.

Supported model input configurations:
  - `mtu_temporal`   : x [18, H, W] (9 pre + 9 post), mask [1, H, W], valid_mask [H, W]
  - `siamese`        : x_pre [9, H, W], x_post [9, H, W], mask [1, H, W], valid_mask [H, W]
  - `wst_mtunet`     : x_pre [9, H, W], x_post [9, H, W], x_terrain [5, H, W],
                       watershed_ids [H, W] int64 (NEVER normalized!),
                       watershed_valid_mask [H, W] uint8, mask [1, H, W], valid_mask [H, W]
  - `mtu_post_only`  : x [9, H, W] (post-fire only — strictly separate experimental track!)

Guarantees:
  - Train-only normalization loaded separately from FLOGA / burn2scar.
  - Invalid pixels zeroed AFTER z-scoring.
  - Categorical HYBAS_ID strictly preserved as integer (never cast to float).
  - Refuses access to missing terrain when `mode="wst_mtunet"`.
  - Deterministic indexing & split filtering via `cabuar_split_manifest.csv`.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import rasterio
import torch
from torch.utils.data import Dataset

from wildfire_v2.preprocessing.floga_io import CANONICAL_S2_9, load_json

CABUAR_ALL_12_BANDS: Tuple[str, ...] = (
    "B01", "B02", "B03", "B04", "B05", "B06", "B07", "B08", "B8A", "B09", "B11", "B12"
)
# Verified exact 0-based indices selecting CANONICAL_S2_9 from CABUAR_ALL_12_BANDS
# (explicitly drops B01=0, B08=7, B09=9; NEVER substitutes B08 for B8A!)
CABUAR_TO_CANONICAL_9_INDICES: Tuple[int, ...] = (1, 2, 3, 4, 5, 6, 8, 10, 11)
TERRAIN_5_BANDS: Tuple[str, ...] = (
    "elevation", "slope", "aspect_sin", "aspect_cos", "relative_elevation"
)
ALLOWED_MODES = ("mtu_temporal", "siamese", "wst_mtunet", "mtu_post_only")


def load_cabuar_norm_stats(norm_path: Path | str, key: str = "cabuar_s2_l2a_9band") -> Tuple[np.ndarray, np.ndarray, Dict]:
    """Load and validate train-only CaBuAr spectral normalization stats."""
    data = load_json(norm_path)
    if key not in data:
        raise KeyError(f"Key {key!r} missing from {norm_path}.")
    entry = data[key]
    if entry.get("computed_from_split") != "train_only":
        raise ValueError(f"Refusing non-train-only normalization stats: {entry.get('computed_from_split')!r}")
    if entry.get("uses_val_or_test_pixels") is not False:
        raise ValueError("Normalization stats must explicitly declare uses_val_or_test_pixels=False.")
    if tuple(entry.get("bands", ())) != CANONICAL_S2_9:
        raise ValueError(f"Expected canonical bands {CANONICAL_S2_9}, got {entry.get('bands')}.")
    mean = np.asarray(entry["mean"], dtype=np.float32)
    std = np.asarray(entry["std"], dtype=np.float32)
    if mean.shape != (9,) or std.shape != (9,) or np.any(~np.isfinite(mean)) or np.any(~np.isfinite(std)) or np.any(std <= 0):
        raise ValueError("Invalid mean/std arrays in CaBuAr spectral normalization stats.")
    return mean, std, entry


def load_cabuar_terrain_norm_stats(
    norm_path: Path | str,
    key: str = "cabuar_terrain_5band_land_only",
) -> Tuple[np.ndarray, np.ndarray, Dict]:
    """Load and validate train-only CaBuAr terrain normalization stats (excludes HYBAS_ID)."""
    data = load_json(norm_path)
    if key not in data:
        raise KeyError(f"Key {key!r} missing from {norm_path}.")
    entry = data[key]
    if entry.get("computed_from_split") != "train_only":
        raise ValueError(f"Refusing non-train-only terrain norm stats: {entry.get('computed_from_split')!r}")
    if entry.get("uses_val_or_test_pixels") is not False:
        raise ValueError("Terrain norm stats must declare uses_val_or_test_pixels=False.")
    if tuple(entry.get("bands", ())) != TERRAIN_5_BANDS:
        raise ValueError(f"Expected terrain bands {TERRAIN_5_BANDS}, got {entry.get('bands')}.")
    if "HYBAS_ID" in entry.get("bands", ()):
        raise ValueError("HYBAS_ID must NEVER be normalized as a continuous channel.")
    mean = np.asarray(entry["mean"], dtype=np.float32)
    std = np.asarray(entry["std"], dtype=np.float32)
    if mean.shape != (5,) or std.shape != (5,) or np.any(~np.isfinite(mean)) or np.any(~np.isfinite(std)) or np.any(std <= 0):
        raise ValueError("Invalid mean/std arrays in CaBuAr terrain normalization stats.")
    return mean, std, entry


def _zscore_and_zero_invalid(
    arr_chw: np.ndarray,
    valid_hw: np.ndarray,
    mean_c: np.ndarray,
    std_c: np.ndarray,
) -> np.ndarray:
    z = (arr_chw.astype(np.float32) - mean_c[:, None, None]) / std_c[:, None, None]
    if not np.all(valid_hw):
        z[:, ~valid_hw] = 0.0
    z[~np.isfinite(z)] = 0.0
    return z


class CaBuArDataset(Dataset):
    """PyTorch Dataset adapter serving CaBuAr samples to MTU-Net, Siamese U-Net, and WST-MTUNet."""

    def __init__(
        self,
        processed_root: Path | str,
        split_manifest_csv: Path | str,
        split: str,
        mode: str,
        spectral_norm_json: Path | str,
        terrain_norm_json: Optional[Path | str] = None,
        require_terrain: bool = False,
        scale_aspect_trig: bool = False,
    ) -> None:
        if mode not in ALLOWED_MODES:
            raise ValueError(f"Unsupported mode={mode!r}. Expected one of {ALLOWED_MODES}.")
        if split not in ("train", "val", "test"):
            raise ValueError(f"Unsupported split={split!r}. Expected 'train', 'val', or 'test'.")

        self.processed_root = Path(processed_root)
        self.split = split
        self.mode = mode
        self.scale_aspect_trig = bool(scale_aspect_trig)

        df = pd.read_csv(split_manifest_csv)
        df = df[df["split"] == split].copy()

        # Filter strictly by temporal pairing contract
        if mode in ("mtu_temporal", "siamese", "wst_mtunet"):
            df = df[df["has_pre_fire"].astype(bool) & df["has_post_fire"].astype(bool)]
        elif mode == "mtu_post_only":
            df = df[df["has_post_fire"].astype(bool)]

        if mode == "wst_mtunet" or require_terrain:
            df = df[df["terrain_available"].astype(bool)]

        self.manifest = df.sort_values("sample_id").reset_index(drop=True)
        if len(self.manifest) == 0:
            raise ValueError(f"No CaBuAr samples match split={split!r}, mode={mode!r}.")

        self.s2_mean, self.s2_std, self.s2_norm_meta = load_cabuar_norm_stats(spectral_norm_json)
        self.reflectance_scale = float(self.s2_norm_meta.get("reflectance_scale_factor", 0.0001))

        self.ter_mean: Optional[np.ndarray] = None
        self.ter_std: Optional[np.ndarray] = None
        if mode == "wst_mtunet":
            if terrain_norm_json is None:
                raise ValueError("terrain_norm_json is required for mode='wst_mtunet'.")
            self.ter_mean, self.ter_std, _ = load_cabuar_terrain_norm_stats(terrain_norm_json)
            if not self.scale_aspect_trig:
                # Keep aspect_sin (idx 2) and aspect_cos (idx 3) in native [-1, 1] range
                self.ter_mean = self.ter_mean.copy()
                self.ter_std = self.ter_std.copy()
                self.ter_mean[2:4] = 0.0
                self.ter_std[2:4] = 1.0

    def __len__(self) -> int:
        return len(self.manifest)

    def _read_s2_npz(self, rel_path: str) -> Tuple[np.ndarray, np.ndarray]:
        p = self.processed_root / rel_path
        with np.load(p) as z:
            raw = z["image"]        # [9, H, W] uint16 or float32
            valid = z["valid_mask"].astype(bool)  # [H, W]
        if raw.shape[0] != 9:
            raise ValueError(f"Expected 9 canonical channels in {p}, got {raw.shape}.")
        refl = raw.astype(np.float32) * self.reflectance_scale if raw.dtype == np.uint16 else raw.astype(np.float32)
        return refl, valid

    def __getitem__(self, idx: int) -> Dict:
        row = self.manifest.iloc[idx]
        sid = str(row["sample_id"])
        eid = str(row["event_id"])

        post_refl, post_valid = self._read_s2_npz(str(row["post_rel_path"]))
        with np.load(self.processed_root / str(row["mask_rel_path"])) as mz:
            target = mz["mask"].astype(np.float32)         # [H, W] in {0, 1}
            mask_valid = mz["valid_mask"].astype(bool)     # [H, W]

        if self.mode == "mtu_post_only":
            vm = post_valid & mask_valid
            post_z = _zscore_and_zero_invalid(post_refl, vm, self.s2_mean, self.s2_std)
            return {
                "sample_id": sid,
                "event_id": eid,
                "x": torch.from_numpy(post_z),
                "mask": torch.from_numpy(target[None, :, :]),
                "valid_mask": torch.from_numpy(vm),
            }

        pre_refl, pre_valid = self._read_s2_npz(str(row["pre_rel_path"]))
        if pre_refl.shape != post_refl.shape:
            raise ValueError(f"Shape mismatch for {sid}: pre={pre_refl.shape}, post={post_refl.shape}")
        vm = pre_valid & post_valid & mask_valid
        pre_z = _zscore_and_zero_invalid(pre_refl, vm, self.s2_mean, self.s2_std)
        post_z = _zscore_and_zero_invalid(post_refl, vm, self.s2_mean, self.s2_std)

        if self.mode == "mtu_temporal":
            x18 = np.concatenate([pre_z, post_z], axis=0)
            return {
                "sample_id": sid,
                "event_id": eid,
                "x": torch.from_numpy(x18),
                "mask": torch.from_numpy(target[None, :, :]),
                "valid_mask": torch.from_numpy(vm),
            }

        sample: Dict = {
            "sample_id": sid,
            "event_id": eid,
            "x_pre": torch.from_numpy(pre_z),
            "x_post": torch.from_numpy(post_z),
            "mask": torch.from_numpy(target[None, :, :]),
            "valid_mask": torch.from_numpy(vm),
        }
        if self.mode == "siamese":
            return sample

        # mode == "wst_mtunet"
        assert self.ter_mean is not None and self.ter_std is not None
        t_dir = self.processed_root / str(row["terrain_rel_dir"])
        with rasterio.open(t_dir / "terrain_features.tif") as ts:
            ter = ts.read()  # [5, H, W] float32
            ter_nd = float(ts.nodata) if ts.nodata is not None else -9999.0
        with rasterio.open(t_dir / "watershed_hybas_l12.tif") as hs:
            ws_ids = hs.read(1)  # [H, W] uint32 (categorical!)
        with rasterio.open(t_dir / "watershed_valid_mask.tif") as ms:
            ws_vm = ms.read(1)   # [H, W] uint8

        ter_valid = np.all((ter != ter_nd) & np.isfinite(ter), axis=0)
        ter_z = _zscore_and_zero_invalid(ter, ter_valid, self.ter_mean, self.ter_std)

        sample["x_terrain"] = torch.from_numpy(ter_z)
        sample["terrain_valid_mask"] = torch.from_numpy(ter_valid)
        # Cast uint32 -> int64 losslessly (PyTorch has no uint32 tensor arithmetic on MPS/CPU)
        sample["watershed_ids"] = torch.from_numpy(ws_ids.astype(np.int64))
        sample["watershed_valid_mask"] = torch.from_numpy(ws_vm.astype(np.uint8))
        return sample
