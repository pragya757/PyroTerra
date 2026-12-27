"""Dedicated FireSR (Zenodo 13384289, CC-BY-4.0) 3-band dataset adapter for PyroTerra V2.7A.

CRITICAL SCIENTIFIC CONTRACT:
  - FireSR Sentinel-2 imagery contains ONLY 3 spectral bands: ('B12', 'B08', 'B04')
    at 20.0 m native/stored resolution in local UTM CRS, stored as `float32` unit
    reflectance (reflectance_scale_factor = 1.0; do NOT multiply by 0.0001).
  - FireSR is MISSING 7 of PyroTerra's 9 canonical Sentinel-2 bands:
    B02, B03, B05, B06, B07, B8A (narrow NIR), and B11.
  - NEVER substitute broad NIR (B08) for narrow NIR (B8A), and NEVER pad or fabricate
    missing channels to force FireSR into unmodified 9-ch / 18-ch V2.4 architectures!
  - All unmodified V2.4 canonical modes (`mtu_floga_18ch`, `mtu_canonical_9ch`,
    `siamese_canonical_9ch`, `wst_mtunet_canonical_9ch`) are EXPLICITLY REFUSED
    with ValueError.
  - Supported FireSR-native 3-band modes (for future dedicated 3-band architectures):
      * `firesr_s2_post_3ch`        : x_post [3, H, W], mask_post [1, H, W]
      * `firesr_s2_pair_3ch`        : x_pre [3, H, W], x_post [3, H, W], mask_post [1, H, W], mask_pre [1, H, W]
      * `firesr_s2_modis_pair`      : adds modis_post [3, Hm, Wm] (B7, B2, B1 @ 250 m; NaNs masked)
      * `firesr_s2_pair_with_terrain`: adds x_terrain [5, H, W], watershed_ids [H, W] int64 (NEVER normalized!)
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd
import rasterio
import torch
from torch.utils.data import Dataset

from wildfire_v2.preprocessing.floga_io import CANONICAL_S2_9, load_json

FIRESR_S2_3_BANDS: Tuple[str, ...] = ("B12", "B08", "B04")
FIRESR_MODIS_3_BANDS: Tuple[str, ...] = ("B7", "B2", "B1")
FIRESR_MISSING_FROM_CANONICAL_9: Tuple[str, ...] = tuple(
    b for b in CANONICAL_S2_9 if b not in FIRESR_S2_3_BANDS
)
TERRAIN_5_BANDS: Tuple[str, ...] = (
    "elevation", "slope", "aspect_sin", "aspect_cos", "relative_elevation"
)
ALLOWED_FIRESR_MODES: Tuple[str, ...] = (
    "firesr_s2_post_3ch",
    "firesr_s2_pair_3ch",
    "firesr_s2_modis_pair",
    "firesr_s2_pair_with_terrain",
)
REFUSED_CANONICAL_V24_MODES: Tuple[str, ...] = (
    "mtu_floga_18ch",
    "mtu_canonical_9ch",
    "siamese_canonical_9ch",
    "wst_mtunet_canonical_9ch",
    "mtu_temporal",
    "siamese",
    "wst_mtunet",
)


def validate_firesr_mode(mode: str) -> None:
    """Enforce strict refusal of unmodified 9-ch / 18-ch canonical V2.4 modes."""
    if mode in REFUSED_CANONICAL_V24_MODES:
        raise ValueError(
            f"Mode {mode!r} is NOT compatible with FireSR: FireSR S2 contains ONLY 3 bands "
            f"{FIRESR_S2_3_BANDS}, missing 7/9 canonical bands {FIRESR_MISSING_FROM_CANONICAL_9}. "
            "NEVER substitute B08 for B8A or zero-pad/fabricate missing bands."
        )
    if mode not in ALLOWED_FIRESR_MODES:
        raise ValueError(f"Unsupported FireSR mode={mode!r}. Expected one of {ALLOWED_FIRESR_MODES}.")


def load_firesr_norm_stats(
    norm_path: Path | str,
    key: str = "firesr_s2_3band_b12_b08_b04",
) -> Tuple[np.ndarray, np.ndarray, Dict]:
    """Load and validate train-only FireSR 3-band normalization statistics."""
    data = load_json(norm_path)
    if key not in data:
        raise KeyError(f"Key {key!r} missing from {norm_path}.")
    entry = data[key]
    if entry.get("computed_from_split") != "train_only":
        raise ValueError(f"Refusing non-train-only norm stats: {entry.get('computed_from_split')!r}")
    if entry.get("uses_val_or_test_pixels") is not False:
        raise ValueError("Normalization stats must declare uses_val_or_test_pixels=False.")
    if tuple(entry.get("bands", ())) != FIRESR_S2_3_BANDS:
        raise ValueError(f"Expected FireSR bands {FIRESR_S2_3_BANDS}, got {entry.get('bands')}.")
    if float(entry.get("reflectance_scale_factor", 0.0)) != 1.0:
        raise ValueError("FireSR S2 GeoTIFFs are float32 unit reflectance (scale factor must be 1.0).")
    mean = np.asarray(entry["mean"], dtype=np.float32)
    std = np.asarray(entry["std"], dtype=np.float32)
    if mean.shape != (3,) or std.shape != (3,) or np.any(~np.isfinite(mean)) or np.any(~np.isfinite(std)) or np.any(std <= 0):
        raise ValueError("Invalid mean/std arrays in FireSR normalization stats.")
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


class FireSRDataset(Dataset):
    """FireSR-native 3-band (B12, B08, B04) PyTorch Dataset adapter."""

    def __init__(
        self,
        data_root: Path | str,
        split_manifest_csv: Path | str,
        split: str,
        mode: str,
        spectral_norm_json: Optional[Path | str] = None,
        terrain_norm_json: Optional[Path | str] = None,
    ) -> None:
        validate_firesr_mode(mode)
        if split not in ("train", "val", "test"):
            raise ValueError(f"Unsupported split={split!r}. Expected 'train', 'val', or 'test'.")

        self.data_root = Path(data_root)
        self.split = split
        self.mode = mode

        df = pd.read_csv(split_manifest_csv)
        df = df[df["split"] == split].copy()
        if "s2_post_available" in df.columns:
            df = df[df["s2_post_available"].astype(bool)]
        if mode in ("firesr_s2_pair_3ch", "firesr_s2_modis_pair", "firesr_s2_pair_with_terrain"):
            if "s2_pre_available" in df.columns:
                df = df[df["s2_pre_available"].astype(bool)]
        if mode == "firesr_s2_pair_with_terrain" and "terrain_available" in df.columns:
            df = df[df["terrain_available"].astype(bool)]

        self.manifest = df.sort_values("event_id").reset_index(drop=True)
        if len(self.manifest) == 0:
            raise ValueError(
                f"No locally available FireSR samples match split={split!r}, mode={mode!r}. "
                "(Full 73.417 GB Zenodo archive exceeds 100 GiB free disk space.)"
            )

        self.s2_mean: Optional[np.ndarray] = None
        self.s2_std: Optional[np.ndarray] = None
        if spectral_norm_json is not None:
            self.s2_mean, self.s2_std, _ = load_firesr_norm_stats(spectral_norm_json)

        self.ter_mean: Optional[np.ndarray] = None
        self.ter_std: Optional[np.ndarray] = None
        if mode == "firesr_s2_pair_with_terrain":
            if terrain_norm_json is None:
                raise ValueError("terrain_norm_json required for mode='firesr_s2_pair_with_terrain'.")
            tmeta = load_json(terrain_norm_json)["firesr_terrain_5band_land_only"]
            if tmeta.get("computed_from_split") != "train_only" or tmeta.get("hybas_id_normalized", True):
                raise ValueError("Invalid FireSR terrain norm config.")
            self.ter_mean = np.asarray(tmeta["mean"], dtype=np.float32)
            self.ter_std = np.asarray(tmeta["std"], dtype=np.float32)
            self.ter_mean[2:4] = 0.0
            self.ter_std[2:4] = 1.0

    def __len__(self) -> int:
        return len(self.manifest)

    def _read_s2(self, p: Path) -> Tuple[np.ndarray, np.ndarray]:
        with rasterio.open(p) as src:
            if src.count != 3:
                raise ValueError(f"Expected 3 bands {FIRESR_S2_3_BANDS} in {p}, got {src.count}.")
            arr = src.read().astype(np.float32)  # unit reflectance
        valid = np.all(np.isfinite(arr), axis=0) & (~np.all(arr == 0.0, axis=0))
        return arr, valid

    def __getitem__(self, idx: int) -> Dict:
        row = self.manifest.iloc[idx]
        eid = str(row["event_id"])
        post_arr, post_vm = self._read_s2(self.data_root / str(row["s2_post_rel_path"]))
        with rasterio.open(self.data_root / str(row["mask_post_rel_path"])) as ms:
            mask_post = ms.read(1)
        vm = post_vm & np.isin(mask_post, (0, 1))
        if self.s2_mean is not None and self.s2_std is not None:
            x_post = _zscore_and_zero_invalid(post_arr, vm, self.s2_mean, self.s2_std)
        else:
            x_post = np.where(vm[None, :, :], post_arr, 0.0).astype(np.float32)

        sample: Dict = {
            "event_id": eid,
            "x_post": torch.from_numpy(x_post),
            "mask": torch.from_numpy((mask_post == 1).astype(np.float32)[None, :, :]),
            "valid_mask": torch.from_numpy(vm),
        }
        if self.mode == "firesr_s2_post_3ch":
            return sample

        pre_arr, pre_vm = self._read_s2(self.data_root / str(row["s2_pre_rel_path"]))
        if pre_arr.shape != post_arr.shape:
            raise ValueError(f"Shape mismatch for {eid}: pre={pre_arr.shape}, post={post_arr.shape}.")
        with rasterio.open(self.data_root / str(row["mask_pre_rel_path"])) as pms:
            mask_pre = pms.read(1)
        vm_pair = vm & pre_vm & np.isin(mask_pre, (0, 1))
        if self.s2_mean is not None and self.s2_std is not None:
            x_pre = _zscore_and_zero_invalid(pre_arr, vm_pair, self.s2_mean, self.s2_std)
            x_post = _zscore_and_zero_invalid(post_arr, vm_pair, self.s2_mean, self.s2_std)
        else:
            x_pre = np.where(vm_pair[None, :, :], pre_arr, 0.0).astype(np.float32)
            x_post = np.where(vm_pair[None, :, :], post_arr, 0.0).astype(np.float32)
        sample["x_pre"] = torch.from_numpy(x_pre)
        sample["x_post"] = torch.from_numpy(x_post)
        sample["mask_pre"] = torch.from_numpy((mask_pre == 1).astype(np.float32)[None, :, :])
        sample["valid_mask"] = torch.from_numpy(vm_pair)

        if self.mode == "firesr_s2_modis_pair":
            with rasterio.open(self.data_root / str(row["modis_rel_path"])) as mds:
                m_arr = mds.read().astype(np.float32)
            m_vm = np.all(np.isfinite(m_arr), axis=0) & (~np.all(m_arr == 0.0, axis=0))
            sample["modis_post"] = torch.from_numpy(np.where(m_vm[None, :, :], m_arr, 0.0).astype(np.float32))
            sample["modis_valid_mask"] = torch.from_numpy(m_vm)

        if self.mode == "firesr_s2_pair_with_terrain":
            assert self.ter_mean is not None and self.ter_std is not None
            tdir = self.data_root / str(row["terrain_rel_dir"])
            with rasterio.open(tdir / "terrain_features.tif") as ts:
                ter = ts.read()
                tnd = float(ts.nodata) if ts.nodata is not None else -9999.0
            with rasterio.open(tdir / "watershed_hybas_l12.tif") as hs:
                ws_ids = hs.read(1)
            with rasterio.open(tdir / "watershed_valid_mask.tif") as ws:
                ws_vm = ws.read(1)
            t_vm = np.all((ter != tnd) & np.isfinite(ter), axis=0)
            sample["x_terrain"] = torch.from_numpy(_zscore_and_zero_invalid(ter, t_vm, self.ter_mean, self.ter_std))
            sample["terrain_valid_mask"] = torch.from_numpy(t_vm)
            sample["watershed_ids"] = torch.from_numpy(ws_ids.astype(np.int64))
            sample["watershed_valid_mask"] = torch.from_numpy(ws_vm.astype(np.uint8))

        return sample
