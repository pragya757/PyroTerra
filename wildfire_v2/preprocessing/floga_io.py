"""Clean-room read-only FLOGA GeoTIFF metadata/pointer loader & masking utilities (V2.1).

Design guarantees:
  - Never duplicates or modifies legacy GeoTIFFs or manifests.
  - Refuses access to the locked 'test' split unless allow_test=True is explicitly passed.
  - Loads Sentinel-2 bands strictly BY BAND NAME (never hardcoded indices).
  - Applies valid-pixel masking for nodata, SCL clouds/shadows/cirrus, sea, and label==2.
  - Normalizes with train-only statistics and zeroes invalid/padded pixels AFTER z-scoring.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import rasterio
from rasterio.windows import Window

CANONICAL_S2_9: Tuple[str, ...] = (
    "B02", "B03", "B04", "B05", "B06", "B07", "B8A", "B11", "B12"
)
DEFAULT_SCL_EXCLUDE: Tuple[int, ...] = (0, 1, 3, 8, 9, 10)
DEFAULT_NODATA: int = 65535
REFLECTANCE_SCALE: float = 0.0001


@dataclass(frozen=True)
class FlogaEventPaths:
    """File pointers to one FLOGA V2 Sentinel-2 event (read-only)."""

    event_id: str
    split: str
    collection: str
    folder: Path
    before_path: Path
    after_path: Path
    label_path: Path
    cloud_before_path: Path
    cloud_after_path: Path
    sea_before_path: Path
    sea_after_path: Path
    height: int
    width: int


def load_json(path: Path | str) -> Dict:
    return json.loads(Path(path).read_text())


def resolve_v2_path(config_dir: Path, relative_or_abs: str) -> Path:
    p = Path(relative_or_abs)
    return p if p.is_absolute() else (config_dir / p).resolve()


def load_train_only_norm_stats(norm_stats_path: Path | str, key: str = "floga_s2_l2a_9band") -> Tuple[np.ndarray, np.ndarray, Dict]:
    """Load and validate train-only normalization statistics."""
    stats = load_json(norm_stats_path)
    if key not in stats:
        raise KeyError(f"Normalization key '{key}' missing from {norm_stats_path}.")
    entry = stats[key]
    if entry.get("computed_from_split") != "train_only":
        raise ValueError(
            f"Refusing non-train-only normalization stats: {entry.get('computed_from_split')!r}"
        )
    bands = tuple(entry.get("bands", ()))
    if bands != CANONICAL_S2_9:
        raise ValueError(f"Expected bands {CANONICAL_S2_9}, got {bands}.")
    mean = np.asarray(entry["mean"], dtype=np.float32)
    std = np.asarray(entry["std"], dtype=np.float32)
    if np.any(std <= 0) or not np.all(np.isfinite(mean)) or not np.all(np.isfinite(std)):
        raise ValueError("Invalid mean/std values in norm_stats.")
    return mean, std, entry


def _find_event_folder(floga_root: Path, event_id: str) -> Tuple[Path, str]:
    """Locate local FLOGA event folder without assuming a single directory name."""
    year, fid = event_id.split("/")
    sample_dir = floga_root / f"sample_{year}_{fid}"
    if sample_dir.is_dir():
        return sample_dir, "sen2_60_mod_500"
    for coll in ("sen2_20_mod_500", "sen2_60_mod_500"):
        cand = floga_root / coll / f"event_{year}_{fid}"
        if cand.is_dir():
            return cand, coll
    raise FileNotFoundError(f"FLOGA event '{event_id}' not found under {floga_root}.")


def discover_floga_events(
    dataset_pointers_path: Path | str,
    split: str,
    allow_test: bool = False,
) -> List[FlogaEventPaths]:
    """Return read-only FlogaEventPaths for a single split, guarding the locked test split."""
    if split == "test" and not allow_test:
        raise PermissionError(
            "Access to locked FLOGA 'test' split is forbidden during V2.1 development/selection. "
            "Pass allow_test=True only for final locked evaluation."
        )
    cfg_path = Path(dataset_pointers_path).resolve()
    cfg = load_json(cfg_path)
    cfg_dir = cfg_path.parent
    floga_root = resolve_v2_path(cfg_dir, cfg["datasets"]["floga_raw_root"])
    split_map = cfg["floga_s2_contract"]["locked_split_events"]

    key = "test_locked_do_not_access_for_selection" if split == "test" else split
    if key not in split_map:
        raise ValueError(f"Unknown split '{split}'. Expected 'train', 'val', or 'test'.")

    events: List[FlogaEventPaths] = []
    for event_id in split_map[key]:
        folder, coll = _find_event_folder(floga_root, event_id)
        fid = event_id.split("/")[1]
        gsd = "20" if "20" in coll else "60"
        before_p = folder / f"{fid}_SEN2_2a_{gsd}_before.tiff"
        after_p = folder / f"{fid}_SEN2_2a_{gsd}_after.tiff"
        label_p = folder / f"{fid}_SEN2_2a_{gsd}_label.tiff"
        cld_b = folder / f"{fid}_SEN2_2a_cloud_mask_{gsd}_before.tiff"
        cld_a = folder / f"{fid}_SEN2_2a_cloud_mask_{gsd}_after.tiff"
        sea_b = folder / f"{fid}_SEN2_2a_{gsd}_sea_mask_before.tiff"
        sea_a = folder / f"{fid}_SEN2_2a_{gsd}_sea_mask_after.tiff"
        for p in (before_p, after_p, label_p, cld_b, cld_a, sea_b, sea_a):
            if not p.exists():
                raise FileNotFoundError(f"Missing expected raster for {event_id}: {p}")
        with rasterio.open(label_p) as src:
            h, w = src.height, src.width
        events.append(
            FlogaEventPaths(
                event_id=event_id,
                split=split,
                collection=coll,
                folder=folder,
                before_path=before_p,
                after_path=after_p,
                label_path=label_p,
                cloud_before_path=cld_b,
                cloud_after_path=cld_a,
                sea_before_path=sea_b,
                sea_after_path=sea_a,
                height=h,
                width=w,
            )
        )
    return events


def build_valid_mask(
    pre_refl: np.ndarray,
    post_refl: np.ndarray,
    label: np.ndarray,
    scl_pre: np.ndarray,
    scl_post: np.ndarray,
    sea_pre: np.ndarray,
    sea_post: np.ndarray,
    raw_pre_nodata: Optional[np.ndarray] = None,
    raw_post_nodata: Optional[np.ndarray] = None,
    scl_exclude: Sequence[int] = DEFAULT_SCL_EXCLUDE,
) -> np.ndarray:
    """Compute boolean valid-pixel mask excluding nodata, cloud/shadow, sea, and label==2."""
    valid = np.ones(label.shape, dtype=bool)
    valid &= label != 2
    valid &= (sea_pre == 0) & (sea_post == 0)
    valid &= ~np.isin(scl_pre, scl_exclude)
    valid &= ~np.isin(scl_post, scl_exclude)
    if raw_pre_nodata is not None:
        valid &= ~raw_pre_nodata
    if raw_post_nodata is not None:
        valid &= ~raw_post_nodata
    valid &= np.all(np.isfinite(pre_refl), axis=0) & np.all(np.isfinite(post_refl), axis=0)
    return valid


def read_s2_named_window(
    raster_path: Path,
    band_names: Sequence[str] = CANONICAL_S2_9,
    window: Optional[Window] = None,
    nodata_value: int = DEFAULT_NODATA,
) -> Tuple[np.ndarray, np.ndarray]:
    """Read specified bands BY HEADER NAME from a GeoTIFF window.

    Returns:
      refl_float32: [C, H, W] scaled reflectance (raw * 0.0001)
      nodata_mask : [H, W] bool where True means nodata fill or all-zero pixel
    """
    with rasterio.open(raster_path) as src:
        desc = list(src.descriptions)
        band_indices: List[int] = []
        for b in band_names:
            if b not in desc:
                raise KeyError(f"Band '{b}' not found in {raster_path} descriptions={desc}.")
            band_indices.append(desc.index(b) + 1)  # rasterio is 1-based
        raw = src.read(band_indices, window=window)
    nodata_mask = np.any(raw == nodata_value, axis=0) | np.all(raw == 0, axis=0)
    refl = raw.astype(np.float32) * REFLECTANCE_SCALE
    return refl, nodata_mask


def normalize_and_mask_pair(
    pre_refl: np.ndarray,
    post_refl: np.ndarray,
    valid_mask: np.ndarray,
    mean: np.ndarray,
    std: np.ndarray,
    fill_value: float = 0.0,
) -> np.ndarray:
    """Z-score pre and post reflectance with train-only stats, then fill invalid pixels."""
    m = mean[:, None, None]
    s = std[:, None, None]
    pre_z = (pre_refl - m) / s
    post_z = (post_refl - m) / s
    stacked = np.concatenate([pre_z, post_z], axis=0).astype(np.float32)
    if not np.all(valid_mask):
        stacked[:, ~valid_mask] = fill_value
    return stacked


def read_floga_event_full_masks(ev: FlogaEventPaths) -> Dict[str, np.ndarray]:
    """Read lightweight 2D uint8 label/cloud/sea masks for one event (used to index valid crop anchors)."""
    with rasterio.open(ev.label_path) as src:
        label = src.read(1)
    with rasterio.open(ev.cloud_before_path) as src:
        scl_pre = src.read(1)
    with rasterio.open(ev.cloud_after_path) as src:
        scl_post = src.read(1)
    with rasterio.open(ev.sea_before_path) as src:
        sea_pre = src.read(1)
    with rasterio.open(ev.sea_after_path) as src:
        sea_post = src.read(1)
    return {
        "label": label,
        "scl_pre": scl_pre,
        "scl_post": scl_post,
        "sea_pre": sea_pre,
        "sea_post": sea_post,
    }
