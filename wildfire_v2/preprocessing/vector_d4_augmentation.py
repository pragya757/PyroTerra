"""Vector-aware dihedral D4 augmentation for PyroTerra V2.9+ (train-only).

EXACT ASPECT CONVENTION (verified in `v23_terrain_pipeline.py` lines 284-296,
reused verbatim by `cabuar_pipeline.py`):
  - Row index increases Southward (+y_img), column index increases Eastward (+x_img).
  - Downslope gradient vector in compass (East, North) coordinates:
        e = -dz/dx_east,   n = +dz/dy_south
  - Aspect angle theta is measured CLOCKWISE from North (0 deg):
        North (0 deg)  : aspect_sin =  0, aspect_cos = +1
        East  (90 deg) : aspect_sin = +1, aspect_cos =  0
        South (180 deg): aspect_sin =  0, aspect_cos = -1
        West  (270 deg): aspect_sin = -1, aspect_cos =  0
  - Therefore `aspect_sin` = East component (s) and `aspect_cos` = North component (c).

EXACT VECTOR TRANSFORMATIONS (apply `flip_h` FIRST if True, THEN `rot90` CCW k times):
  1. Optional horizontal flip (`dim=-1`, East <-> West): (s, c) -> (-s, +c)
  2. `k` counter-clockwise 90-degree rotations (`dims=(-2, -1)`):
       k=0: (s, c)
       k=1: (-c, +s)
       k=2: (-s, -c)
       k=3: (+c, -s)

ZERO INTERPOLATION:
  - Uses exact array flips & 90-degree rotations ONLY.
  - Categorical `int64` HydroBASINS IDs and binary masks remain 100% lossless.
  - Augmentation MUST ONLY be applied to `split="train"` samples (enforced!).
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import numpy as np
import torch

ASPECT_SIN_IDX: int = 2
ASPECT_COS_IDX: int = 3


@dataclass(frozen=True)
class D4Op:
    """Single element of the dihedral group D4 (flip_h first, then k*90 deg CCW)."""

    name: str
    op_id: int
    flip_h: bool
    k_ccw: int  # in {0, 1, 2, 3}


D4_OPS: Tuple[D4Op, ...] = (
    D4Op("I", 0, False, 0),        # (s, c)
    D4Op("R90", 1, False, 1),      # (-c, s)
    D4Op("R180", 2, False, 2),     # (-s, -c)
    D4Op("R270", 3, False, 3),     # (c, -s)
    D4Op("FH", 4, True, 0),        # (-s, c)
    D4Op("FH_R90", 5, True, 1),    # (-c, -s)  [anti-diagonal reflection]
    D4Op("FV", 6, True, 2),        # (s, -c)   [vertical flip]
    D4Op("FH_R270", 7, True, 3),   # (c, s)    [main-diagonal reflection / transpose]
)
D4_BY_NAME: Dict[str, D4Op] = {op.name: op for op in D4_OPS}


def get_inverse_d4(op: D4Op) -> D4Op:
    """Return the exact group inverse op^{-1} such that apply(apply(x, op), inv) == x."""
    # Since op = R^k o F^f and F o R^k o F = R^{-k}:
    #   if f == 0: inv = R^{(-k) % 4}
    #   if f == 1: (R^k o F)^{-1} = F o R^{-k} = R^k o F  (all 4 reflections are self-inverse!)
    if not op.flip_h:
        inv_k = (-op.k_ccw) % 4
        return D4_OPS[inv_k]
    return op


def transform_aspect_components(
    a_sin: torch.Tensor | np.ndarray,
    a_cos: torch.Tensor | np.ndarray,
    op: D4Op,
) -> Tuple[torch.Tensor | np.ndarray, torch.Tensor | np.ndarray]:
    """Transform (aspect_sin, aspect_cos) vector components to match `op` exactly."""
    s, c = a_sin, a_cos
    if op.flip_h:
        s = -s
    k = op.k_ccw % 4
    if k == 0:
        return s, c
    if k == 1:
        return -c, s
    if k == 2:
        return -s, -c
    return c, -s  # k == 3


def spatial_d4_tensor(t: torch.Tensor, op: D4Op) -> torch.Tensor:
    """Apply exact interpolation-free spatial D4 transform on last two dims (-2, -1)."""
    out = t
    if op.flip_h:
        out = torch.flip(out, dims=(-1,))
    if op.k_ccw % 4 != 0:
        out = torch.rot90(out, k=op.k_ccw % 4, dims=(-2, -1))
    return out.contiguous()


def spatial_d4_numpy(arr: np.ndarray, op: D4Op) -> np.ndarray:
    """Apply exact interpolation-free spatial D4 transform on last two axes (-2, -1)."""
    out = arr
    if op.flip_h:
        out = np.flip(out, axis=-1)
    if op.k_ccw % 4 != 0:
        out = np.rot90(out, k=op.k_ccw % 4, axes=(-2, -1))
    return np.ascontiguousarray(out)


def apply_d4_terrain_tensor(
    x_terrain: torch.Tensor,
    op: D4Op,
    valid_mask: Optional[torch.Tensor] = None,
    sin_idx: int = ASPECT_SIN_IDX,
    cos_idx: int = ASPECT_COS_IDX,
) -> torch.Tensor:
    """Transform 5-channel terrain tensor [5, H, W] or [B, 5, H, W] with vector-consistent aspect."""
    out = spatial_d4_tensor(x_terrain, op).clone()
    # Copy source slices BEFORE assigning to prevent in-place view aliasing on R90/R270/FH_R90/FH_R270!
    s_src = out[..., sin_idx, :, :].clone()
    c_src = out[..., cos_idx, :, :].clone()
    s_new, c_new = transform_aspect_components(s_src, c_src, op)
    if valid_mask is not None:
        vm = spatial_d4_tensor(valid_mask, op).bool()
        s_new = torch.where(vm, s_new, torch.zeros_like(s_new))
        c_new = torch.where(vm, c_new, torch.zeros_like(c_new))
    out[..., sin_idx, :, :] = s_new
    out[..., cos_idx, :, :] = c_new
    return out


def apply_d4_sample(
    sample: Dict,
    op: D4Op,
    split: str = "train",
    sin_idx: int = ASPECT_SIN_IDX,
    cos_idx: int = ASPECT_COS_IDX,
) -> Dict:
    """Apply vector-aware D4 augmentation consistently across a full CaBuAr sample dict.

    Enforces `split == 'train'` — strictly refuses 'val' or 'test'!
    """
    if split != "train":
        raise ValueError(
            f"D4 augmentation is strictly TRAIN-ONLY, got split={split!r}. "
            "Never augment validation or test data."
        )

    out = dict(sample)
    # Spectral tensors (MTUNet 'x' or Siamese/WST 'x_pre'/'x_post')
    for k in ("x", "x_pre", "x_post", "mask", "valid_mask"):
        if k in out and isinstance(out[k], torch.Tensor):
            out[k] = spatial_d4_tensor(out[k], op)

    # Terrain tensor (vector-aware aspect_sin & aspect_cos transformation!)
    if "x_terrain" in out and isinstance(out["x_terrain"], torch.Tensor):
        tvm = out.get("terrain_valid_mask")
        out["x_terrain"] = apply_d4_terrain_tensor(
            out["x_terrain"], op, valid_mask=tvm, sin_idx=sin_idx, cos_idx=cos_idx
        )
    if "terrain_valid_mask" in out and isinstance(out["terrain_valid_mask"], torch.Tensor):
        out["terrain_valid_mask"] = spatial_d4_tensor(out["terrain_valid_mask"], op)

    # Categorical integer HydroBASINS IDs & mask (exact spatial transform only — NEVER float/interp!)
    if "watershed_ids" in out and isinstance(out["watershed_ids"], torch.Tensor):
        ws = out["watershed_ids"]
        if ws.is_floating_point():
            raise ValueError(f"watershed_ids must be integer categorical tensor, got {ws.dtype}.")
        out["watershed_ids"] = spatial_d4_tensor(ws, op)
    if "watershed_valid_mask" in out and isinstance(out["watershed_valid_mask"], torch.Tensor):
        out["watershed_valid_mask"] = spatial_d4_tensor(out["watershed_valid_mask"], op)

    return out


def random_d4_op(rng: Optional[random.Random] = None) -> D4Op:
    """Uniformly sample one of the 8 D4 group elements."""
    return (rng or random).choice(D4_OPS)
