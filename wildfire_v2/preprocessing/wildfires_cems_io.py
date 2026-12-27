"""Dedicated Wildfires-CEMS (links-ads/wildfires-cems) dataset loader for PyroTerra V2.6+.

IMPORTANT SCIENTIFIC CONTRACT:
  - Wildfires-CEMS provides **POST-FIRE Sentinel-2 L2A imagery ONLY** (no pre-fire imagery).
  - Reflectance values inside `*_S2L2A.tif` are already `float32` unit reflectance (~0.0-1.0+),
    NOT scaled uint16 `reflectance * 10000`. Do NOT multiply by 0.0001!
  - Source 12-band order verified per-scene via `*_S2L2A.json` evalscript:
    (B01, B02, B03, B04, B05, B06, B07, B08, B8A, B09, B11, B12).
  - Canonical 9-band extraction indices: (1, 2, 3, 4, 5, 6, 8, 10, 11) ->
    (B02, B03, B04, B05, B06, B07, B8A, B11, B12) matching FLOGA/CaBuAr/burn2scar.
  - Because NO pre-fire imagery exists, temporal modes (`mtu_temporal`, `siamese`,
    `wst_mtunet`) are EXPLICITLY REFUSED with ValueError. Never duplicate or fabricate
    pre-fire imagery.
  - Supports:
      * `post_only_del`          : x [9, H, W], mask [1, H, W] (DEL binary 0/1), valid_mask [H, W]
      * `post_only_del_gra`      : adds gra [H, W] int64 (0..4; 255 ignore), gra_valid_mask [H, W]
      * `post_only_with_terrain` : adds x_terrain [5, H, W], terrain_valid_mask [H, W],
                                   watershed_ids [H, W] int64 (NEVER normalized!),
                                   watershed_valid_mask [H, W] uint8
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

CEMS_ALL_12_BANDS: Tuple[str, ...] = (
    "B01", "B02", "B03", "B04", "B05", "B06", "B07", "B08", "B8A", "B09", "B11", "B12"
)
# Verified exact 0-based indices selecting CANONICAL_S2_9 from CEMS_ALL_12_BANDS
# (explicitly drops B01=0, B08=7, B09=9; NEVER substitutes B08 for B8A!)
CEMS_TO_CANONICAL_9_INDICES: Tuple[int, ...] = (1, 2, 3, 4, 5, 6, 8, 10, 11)
TERRAIN_5_BANDS: Tuple[str, ...] = (
    "elevation", "slope", "aspect_sin", "aspect_cos", "relative_elevation"
)
GRA_IGNORE_INDEX: int = 255
ALLOWED_MODES: Tuple[str, ...] = ("post_only_del", "post_only_del_gra", "post_only_with_terrain")
REFUSED_TEMPORAL_MODES: Tuple[str, ...] = ("mtu_temporal", "siamese", "wst_mtunet")


def load_cems_norm_stats(
    norm_path: Path | str,
    key: str = "wildfires_cems_s2_l2a_9band",
) -> Tuple[np.ndarray, np.ndarray, Dict]:
    """Load and validate train-only Wildfires-CEMS spectral normalization stats."""
    data = load_json(norm_path)
    if key not in data:
        raise KeyError(f"Key {key!r} missing from {norm_path}.")
    entry = data[key]
    if entry.get("computed_from_split") != "train_only":
        raise ValueError(f"Refusing non-train-only normalization stats: {entry.get('computed_from_split')!r}")
    if entry.get("uses_val_or_test_pixels") is not False:
        raise ValueError("Normalization stats must declare uses_val_or_test_pixels=False.")
    if tuple(entry.get("bands", ())) != CANONICAL_S2_9:
        raise ValueError(f"Expected canonical bands {CANONICAL_S2_9}, got {entry.get('bands')}.")
    mean = np.asarray(entry["mean"], dtype=np.float32)
    std = np.asarray(entry["std"], dtype=np.float32)
    if mean.shape != (9,) or std.shape != (9,) or np.any(~np.isfinite(mean)) or np.any(~np.isfinite(std)) or np.any(std <= 0):
        raise ValueError("Invalid mean/std arrays in Wildfires-CEMS spectral normalization stats.")
    return mean, std, entry


def load_cems_terrain_norm_stats(
    norm_path: Path | str,
    key: str = "wildfires_cems_terrain_5band_land_only",
) -> Tuple[np.ndarray, np.ndarray, Dict]:
    """Load and validate train-only Wildfires-CEMS terrain normalization stats (excludes HYBAS_ID)."""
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
        raise ValueError("Invalid mean/std arrays in Wildfires-CEMS terrain normalization stats.")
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


def build_cems_valid_mask(
    s2_9: np.ndarray,
    cm: Optional[np.ndarray] = None,
    cloud_exclude_values: Tuple[int, ...] = (1, 2, 3),
) -> np.ndarray:
    """Boolean valid-pixel mask for post-fire S2L2A imagery.

    Excludes:
      - non-finite (NaN/Inf) pixels across any canonical band
      - all-zero pixels across all 9 canonical bands (nodata fill)
      - CloudSen12 masked pixels (`cloud_exclude_values`; default `(1, 2, 3)` =
        clouds, light clouds/smoke, shadow; pass `(1,)` to exclude thick clouds only).
    """
    valid = np.all(np.isfinite(s2_9), axis=0)
    valid &= ~np.all(s2_9 == 0.0, axis=0)
    if cm is not None and len(cloud_exclude_values) > 0:
        valid &= ~np.isin(cm, cloud_exclude_values)
    return valid


class WildfiresCEMSDataset(Dataset):
    """PyTorch Dataset adapter for post-fire-only Wildfires-CEMS scenes."""

    def __init__(
        self,
        project_root: Path | str,
        split_manifest_csv: Path | str,
        split: str,
        mode: str,
        spectral_norm_json: Path | str,
        terrain_norm_json: Optional[Path | str] = None,
        cloud_exclude_values: Tuple[int, ...] = (1, 2, 3),
        require_gra: bool = False,
        scale_aspect_trig: bool = False,
    ) -> None:
        if mode in REFUSED_TEMPORAL_MODES:
            raise ValueError(
                f"Mode {mode!r} is NOT supported for Wildfires-CEMS: the dataset contains "
                "POST-FIRE Sentinel-2 imagery ONLY (no pre-fire imagery exists). "
                "Never duplicate or fabricate pre-fire imagery for Siamese/temporal models."
            )
        if mode not in ALLOWED_MODES:
            raise ValueError(f"Unsupported mode={mode!r}. Expected one of {ALLOWED_MODES}.")
        if split not in ("train", "val", "test"):
            raise ValueError(f"Unsupported split={split!r}. Expected 'train', 'val', or 'test'.")

        self.project_root = Path(project_root)
        self.split = split
        self.mode = mode
        self.cloud_exclude_values = tuple(int(v) for v in cloud_exclude_values)
        self.scale_aspect_trig = bool(scale_aspect_trig)

        df = pd.read_csv(split_manifest_csv)
        df = df[df["split"] == split].copy()
        df = df[df["usable_for_post_only"].astype(bool)]

        if require_gra:
            df = df[df["has_gra"].astype(bool)]
        if mode == "post_only_with_terrain":
            df = df[df["terrain_available"].astype(bool)]

        self.manifest = df.sort_values("scene_id").reset_index(drop=True)
        if len(self.manifest) == 0:
            raise ValueError(f"No Wildfires-CEMS scenes match split={split!r}, mode={mode!r}.")

        self.s2_mean, self.s2_std, self.s2_norm_meta = load_cems_norm_stats(spectral_norm_json)
        self.ter_mean: Optional[np.ndarray] = None
        self.ter_std: Optional[np.ndarray] = None
        if mode == "post_only_with_terrain":
            if terrain_norm_json is None:
                raise ValueError("terrain_norm_json is required for mode='post_only_with_terrain'.")
            self.ter_mean, self.ter_std, _ = load_cems_terrain_norm_stats(terrain_norm_json)
            if not self.scale_aspect_trig:
                self.ter_mean = self.ter_mean.copy()
                self.ter_std = self.ter_std.copy()
                self.ter_mean[2:4] = 0.0
                self.ter_std[2:4] = 1.0

    def __len__(self) -> int:
        return len(self.manifest)

    def __getitem__(self, idx: int) -> Dict:
        row = self.manifest.iloc[idx]
        s2_path = self.project_root / str(row["s2_rel_path"])
        del_path = self.project_root / str(row["del_rel_path"])
        cm_path = self.project_root / str(row["cm_rel_path"]) if pd.notna(row.get("cm_rel_path")) and str(row.get("cm_rel_path")) else None

        # Read canonical 9 bands directly from 12-band float32 GeoTIFF (1-based indices)
        b_idx_1 = [i + 1 for i in CEMS_TO_CANONICAL_9_INDICES]
        with rasterio.open(s2_path) as src:
            s2_9 = src.read(b_idx_1).astype(np.float32)  # already unit reflectance [0..1+]

        with rasterio.open(del_path) as dsrc:
            del_mask = dsrc.read(1)

        cm = None
        if cm_path is not None and cm_path.exists():
            with rasterio.open(cm_path) as csrc:
                cm = csrc.read(1)

        valid_mask = build_cems_valid_mask(s2_9, cm, self.cloud_exclude_values)
        valid_mask &= np.isin(del_mask, (0, 1))
        del_bin = (del_mask == 1).astype(np.float32)
        x_post = _zscore_and_zero_invalid(s2_9, valid_mask, self.s2_mean, self.s2_std)

        sample: Dict = {
            "scene_id": str(row["scene_id"]),
            "emsr_id": str(row["emsr_id"]),
            "aoi_id": str(row["aoi_id"]),
            "x": torch.from_numpy(x_post),
            "mask": torch.from_numpy(del_bin[None, :, :]),
            "valid_mask": torch.from_numpy(valid_mask),
        }

        if self.mode == "post_only_del_gra":
            h, w = del_mask.shape
            if bool(row.get("has_gra", False)) and pd.notna(row.get("gra_rel_path")):
                gra_path = self.project_root / str(row["gra_rel_path"])
                with rasterio.open(gra_path) as gsrc:
                    gra_raw = gsrc.read(1)
                gra_ok = valid_mask & np.isin(gra_raw, (0, 1, 2, 3, 4))
                gra_out = np.where(gra_ok, gra_raw, GRA_IGNORE_INDEX).astype(np.int64)
            else:
                gra_ok = np.zeros((h, w), dtype=bool)
                gra_out = np.full((h, w), GRA_IGNORE_INDEX, dtype=np.int64)
            sample["gra"] = torch.from_numpy(gra_out)
            sample["gra_valid_mask"] = torch.from_numpy(gra_ok)
            sample["has_gra"] = bool(row.get("has_gra", False))

        if self.mode == "post_only_with_terrain":
            assert self.ter_mean is not None and self.ter_std is not None
            t_dir = self.project_root / str(row["terrain_rel_dir"])
            with rasterio.open(t_dir / "terrain_features.tif") as ts:
                ter = ts.read()  # [5, H, W] float32
                ter_nd = float(ts.nodata) if ts.nodata is not None else -9999.0
            with rasterio.open(t_dir / "watershed_hybas_l12.tif") as hs:
                ws_ids = hs.read(1)  # [H, W] int64 (categorical!)
            with rasterio.open(t_dir / "watershed_valid_mask.tif") as ms:
                ws_vm = ms.read(1)   # [H, W] uint8
            ter_valid = np.all((ter != ter_nd) & np.isfinite(ter), axis=0)
            ter_z = _zscore_and_zero_invalid(ter, ter_valid, self.ter_mean, self.ter_std)
            sample["x_terrain"] = torch.from_numpy(ter_z)
            sample["terrain_valid_mask"] = torch.from_numpy(ter_valid)
            sample["watershed_ids"] = torch.from_numpy(ws_ids.astype(np.int64))
            sample["watershed_valid_mask"] = torch.from_numpy(ws_vm.astype(np.uint8))

        return sample
