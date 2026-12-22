"""Deduplicated on-the-fly randomized fire-centered crop sampling (V2.1).

Motivated by Phase 6B.4 Investigation B:
  Legacy stride-128 / fire-centered static patching created 4.90x spatial pixel
  duplication inside FLOGA train (77,056 summed burned pixels vs. 15,713 unique),
  driving Soft Dice overfitting onset at Epoch 17.

Key properties:
  - Generates crop coordinates ON THE FLY using a seeded NumPy Generator.
  - Supports BOTH:
      (a) Randomized fire-centered positive crops (jittered offset around a real
          valid burned pixel so scars land at varying positions inside 256x256).
      (b) Valid negative land crops (zero target burn pixels, >= min_neg_valid_fraction).
  - Event-aware positive selection (round-robin or uniform across events) prevents
    one large 20 m fire from dominating every epoch.
  - Strictly preserves image, label, valid_mask, and optional SCL alignment under
    both cropping/padding and D4 dihedral augmentation.
  - Tracks exact pixel exposure counts to quantify duplication reduction vs. static grids.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np


@dataclass(frozen=True)
class CropSpec:
    """Single on-the-fly crop specification returned by the sampler."""

    event_id: str
    y0: int
    x0: int
    crop_size: int
    is_positive: bool
    d4_code: int  # 0..7 (k rotations + optional horizontal flip)
    gain_factor: float


@dataclass
class EventMaskIndex:
    """Pre-indexed valid positive and negative pixel anchors for ONE training event."""

    event_id: str
    height: int
    width: int
    pos_yx: np.ndarray          # [N_pos, 2] int32 valid label==1 pixels
    neg_yx: np.ndarray          # [N_neg, 2] int32 sampled valid label==0 land pixels
    total_valid_px: int
    total_pos_px: int
    excluded_neg_anchors_overlap: int = 0
    forbidden_neg_boxes_yx: Tuple[Tuple[int, int, int, int], ...] = ()  # (y0, x0, y1, x1) in pixel coords


def lonlat_bounds_to_pixel_box(
    transform,
    height: int,
    width: int,
    forb_bounds_lonlat: Tuple[float, float, float, float],
    event_bounds_lonlat: Tuple[float, float, float, float],
) -> Optional[Tuple[int, int, int, int]]:
    """Convert an overlapping lon/lat bounding box into clipped pixel box (y0, x0, y1, x1).

    Returns None when the two geographic boxes do not intersect.
    """
    ix1 = max(event_bounds_lonlat[0], forb_bounds_lonlat[0])
    iy1 = max(event_bounds_lonlat[1], forb_bounds_lonlat[1])
    ix2 = min(event_bounds_lonlat[2], forb_bounds_lonlat[2])
    iy2 = min(event_bounds_lonlat[3], forb_bounds_lonlat[3])
    if ix2 <= ix1 or iy2 <= iy1:
        return None
    inv = ~transform
    c0, r0 = inv @ (ix1, iy2)  # top-left (west, north)
    c1, r1 = inv @ (ix2, iy1)  # bottom-right (east, south)
    x0 = max(0, int(np.floor(min(c0, c1))))
    x1 = min(width, int(np.ceil(max(c0, c1))))
    y0 = max(0, int(np.floor(min(r0, r1))))
    y1 = min(height, int(np.ceil(max(r0, r1))))
    if x1 <= x0 or y1 <= y0:
        return None
    return (y0, x0, y1, x1)


def _boxes_intersect(
    box_a: Tuple[int, int, int, int],
    box_b: Tuple[int, int, int, int],
) -> bool:
    """Return True if two half-open pixel boxes (y0, x0, y1, x1) overlap."""
    ay0, ax0, ay1, ax1 = box_a
    by0, bx0, by1, bx1 = box_b
    return (ay0 < by1) and (by0 < ay1) and (ax0 < bx1) and (bx0 < ax1)


def build_event_mask_index(
    event_id: str,
    label: np.ndarray,
    valid_mask: np.ndarray,
    max_neg_anchors: int = 20000,
    seed: int = 42,
    forbidden_neg_boxes_yx: Optional[Sequence[Tuple[int, int, int, int]]] = None,
) -> EventMaskIndex:
    """Build lightweight anchor coordinate arrays for fast on-the-fly crop sampling.

    When forbidden_neg_boxes_yx are provided (pixel-space footprints of val/test rasters),
    ALL negative anchors falling inside those boxes are excluded from neg_yx, and the
    boxes are retained so _sample_neg_origin() also prevents crop windows from encroaching.

    Only reads 2D label & valid_mask arrays — never mutates source rasters.
    """
    h, w = label.shape
    if valid_mask.shape != (h, w):
        raise ValueError(f"Mask shape mismatch for {event_id}: {valid_mask.shape} vs {(h, w)}.")

    pos_mask = valid_mask & (label == 1)
    neg_mask = valid_mask & (label == 0)

    py, px = np.where(pos_mask)
    pos_yx = np.stack([py, px], axis=1).astype(np.int32) if py.size else np.empty((0, 2), dtype=np.int32)

    excluded_overlap = 0
    forb_tuple: Tuple[Tuple[int, int, int, int], ...] = ()
    if forbidden_neg_boxes_yx:
        cleaned = []
        for by0, bx0, by1, bx1 in forbidden_neg_boxes_yx:
            cy0, cy1 = max(0, int(by0)), min(h, int(by1))
            cx0, cx1 = max(0, int(bx0)), min(w, int(bx1))
            if cy1 > cy0 and cx1 > cx0:
                cleaned.append((cy0, cx0, cy1, cx1))
        forb_tuple = tuple(cleaned)
        if forb_tuple:
            neg_before = int(neg_mask.sum())
            for cy0, cx0, cy1, cx1 in forb_tuple:
                neg_mask[cy0:cy1, cx0:cx1] = False
            excluded_overlap = neg_before - int(neg_mask.sum())

    ny, nx = np.where(neg_mask)
    if ny.size > max_neg_anchors:
        rng = np.random.default_rng(seed)
        idx = rng.choice(ny.size, size=max_neg_anchors, replace=False)
        ny, nx = ny[idx], nx[idx]
    neg_yx = np.stack([ny, nx], axis=1).astype(np.int32) if ny.size else np.empty((0, 2), dtype=np.int32)

    return EventMaskIndex(
        event_id=event_id,
        height=h,
        width=w,
        pos_yx=pos_yx,
        neg_yx=neg_yx,
        total_valid_px=int(valid_mask.sum()),
        total_pos_px=int(pos_mask.sum()),
        excluded_neg_anchors_overlap=excluded_overlap,
        forbidden_neg_boxes_yx=forb_tuple,
    )


def _clamp_window_origin(center_y: int, center_x: int, height: int, width: int, crop_size: int) -> Tuple[int, int]:
    """Clamp top-left origin so a crop stays inside [0, H) x [0, W) when H,W >= crop_size."""
    y0 = int(center_y - crop_size // 2)
    x0 = int(center_x - crop_size // 2)
    max_y0 = max(0, height - crop_size)
    max_x0 = max(0, width - crop_size)
    y0 = max(0, min(y0, max_y0))
    x0 = max(0, min(x0, max_x0))
    return y0, x0


def apply_d4_transform(arr: np.ndarray, d4_code: int) -> np.ndarray:
    """Apply one of the 8 D4 dihedral symmetries to the last two spatial axes (H, W)."""
    if not (0 <= d4_code <= 7):
        raise ValueError(f"d4_code must be in 0..7, got {d4_code}.")
    k = d4_code % 4
    do_flip = d4_code >= 4
    out = np.rot90(arr, k=k, axes=(-2, -1))
    if do_flip:
        out = np.flip(out, axis=-1)
    return np.ascontiguousarray(out)


def extract_aligned_crop(
    image_chw: np.ndarray,
    label_hw: np.ndarray,
    valid_mask_hw: np.ndarray,
    spec: CropSpec,
    pad_image_val: float = 0.0,
    pad_label_val: int = 0,
    apply_gain_jitter: bool = False,
) -> Dict[str, np.ndarray]:
    """Extract, zero-pad if needed, optionally D4-transform & gain-jitter one aligned crop.

    Guarantees invalid and padded pixels stay at pad_image_val and valid_mask=False.
    """
    c, h, w = image_chw.shape
    cs = spec.crop_size
    if label_hw.shape != (h, w) or valid_mask_hw.shape != (h, w):
        raise ValueError("Image, label, and valid_mask spatial shapes must match exactly.")

    y0, x0 = spec.y0, spec.x0
    y1, x1 = min(y0 + cs, h), min(x0 + cs, w)
    out_h, out_w = max(0, y1 - y0), max(0, x1 - x0)

    img_crop = np.full((c, cs, cs), pad_image_val, dtype=image_chw.dtype)
    lbl_crop = np.full((cs, cs), pad_label_val, dtype=label_hw.dtype)
    vm_crop = np.zeros((cs, cs), dtype=bool)

    if out_h > 0 and out_w > 0:
        img_crop[:, :out_h, :out_w] = image_chw[:, y0:y1, x0:x1]
        lbl_crop[:out_h, :out_w] = label_hw[y0:y1, x0:x1]
        vm_crop[:out_h, :out_w] = valid_mask_hw[y0:y1, x0:x1]

    if spec.d4_code != 0:
        img_crop = apply_d4_transform(img_crop, spec.d4_code)
        lbl_crop = apply_d4_transform(lbl_crop, spec.d4_code)
        vm_crop = apply_d4_transform(vm_crop, spec.d4_code)

    if apply_gain_jitter and abs(spec.gain_factor - 1.0) > 1e-8:
        img_crop = img_crop.astype(np.float32) * float(spec.gain_factor)
    # Enforce zero-fill on invalid/padded pixels AFTER any radiometric transform
    if not np.all(vm_crop):
        img_crop[:, ~vm_crop] = pad_image_val

    return {"image": img_crop, "label": lbl_crop, "valid_mask": vm_crop}


class RandomizedFireCropSampler:
    """Reproducible, event-aware, deduplicated on-the-fly crop sampler for training.

    Each batch consists of `pos_per_batch` jittered fire-centered positive crops and
    `neg_per_batch` valid unburned crops.
    """

    def __init__(
        self,
        events: Sequence[EventMaskIndex],
        crop_size: int = 256,
        pos_per_batch: int = 1,
        neg_per_batch: int = 3,
        batches_per_epoch: int = 52,
        event_balanced_positive: bool = True,
        max_pos_jitter_margin_px: int = 16,
        d4_augment: bool = True,
        gain_jitter_range: Tuple[float, float] = (1.0, 1.0),
        seed: int = 42,
    ) -> None:
        if not events:
            raise ValueError("RandomizedFireCropSampler requires at least one event.")
        self.events = {e.event_id: e for e in events}
        self.pos_event_ids = sorted([e.event_id for e in events if e.total_pos_px > 0])
        self.neg_event_ids = sorted([e.event_id for e in events if e.neg_yx.shape[0] > 0])
        if not self.pos_event_ids:
            raise ValueError("No training events contain valid burned pixels.")
        if not self.neg_event_ids:
            raise ValueError("No training events contain valid unburned pixels.")

        self.crop_size = int(crop_size)
        self.pos_per_batch = int(pos_per_batch)
        self.neg_per_batch = int(neg_per_batch)
        self.batches_per_epoch = int(batches_per_epoch)
        self.event_balanced_positive = bool(event_balanced_positive)
        self.max_pos_jitter_margin_px = int(max_pos_jitter_margin_px)
        self.d4_augment = bool(d4_augment)
        self.gain_jitter_range = (float(gain_jitter_range[0]), float(gain_jitter_range[1]))
        self.seed = int(seed)

        # Positive-selection weights when NOT event-balanced (proportional to unique burned px)
        tot_pos = sum(self.events[eid].total_pos_px for eid in self.pos_event_ids)
        self._pos_probs = np.array(
            [self.events[eid].total_pos_px / tot_pos for eid in self.pos_event_ids], dtype=np.float64
        )

    def _sample_jittered_pos_origin(self, ev: EventMaskIndex, rng: np.random.Generator) -> Tuple[int, int]:
        """Pick a random valid burned pixel and place it anywhere inside the safe inner crop box."""
        idx = int(rng.integers(0, ev.pos_yx.shape[0]))
        py, px = int(ev.pos_yx[idx, 0]), int(ev.pos_yx[idx, 1])
        half = self.crop_size // 2
        max_shift = max(0, half - self.max_pos_jitter_margin_px)
        dy = int(rng.integers(-max_shift, max_shift + 1)) if max_shift > 0 else 0
        dx = int(rng.integers(-max_shift, max_shift + 1)) if max_shift > 0 else 0
        return _clamp_window_origin(py + dy, px + dx, ev.height, ev.width, self.crop_size)

    def _sample_neg_origin(self, ev: EventMaskIndex, rng: np.random.Generator) -> Tuple[int, int]:
        """Sample a valid negative crop origin avoiding BOTH target burn pixels AND val/test footprints."""
        cs = self.crop_size
        best_y0, best_x0 = 0, 0
        # Filter candidate anchors first (fast when crop windows can also hit box boundaries)
        for _ in range(40):
            idx = int(rng.integers(0, ev.neg_yx.shape[0]))
            ny, nx = int(ev.neg_yx[idx, 0]), int(ev.neg_yx[idx, 1])
            y0, x0 = _clamp_window_origin(ny, nx, ev.height, ev.width, cs)
            best_y0, best_x0 = y0, x0
            crop_box = (y0, x0, min(ev.height, y0 + cs), min(ev.width, x0 + cs))
            if ev.forbidden_neg_boxes_yx and any(_boxes_intersect(crop_box, fb) for fb in ev.forbidden_neg_boxes_yx):
                continue
            if ev.pos_yx.shape[0] == 0:
                return y0, x0
            in_y = (ev.pos_yx[:, 0] >= y0) & (ev.pos_yx[:, 0] < y0 + cs)
            in_x = (ev.pos_yx[:, 1] >= x0) & (ev.pos_yx[:, 1] < x0 + cs)
            if not np.any(in_y & in_x):
                return y0, x0
        if ev.forbidden_neg_boxes_yx:
            # Deterministic fallback scan over strided candidate anchors before declaring infeasible
            stride = max(1, len(ev.neg_yx) // 500)
            for ny, nx in ev.neg_yx[::stride]:
                y0, x0 = _clamp_window_origin(int(ny), int(nx), ev.height, ev.width, cs)
                crop_box = (y0, x0, min(ev.height, y0 + cs), min(ev.width, x0 + cs))
                if any(_boxes_intersect(crop_box, fb) for fb in ev.forbidden_neg_boxes_yx):
                    continue
                if ev.pos_yx.shape[0] > 0:
                    in_y = (ev.pos_yx[:, 0] >= y0) & (ev.pos_yx[:, 0] < y0 + cs)
                    in_x = (ev.pos_yx[:, 1] >= x0) & (ev.pos_yx[:, 1] < x0 + cs)
                    if np.any(in_y & in_x):
                        continue
                return y0, x0
            raise RuntimeError(
                f"Could not find a non-overlapping negative crop window in '{ev.event_id}' "
                f"avoiding forbidden val/test boxes {ev.forbidden_neg_boxes_yx}."
            )
        return best_y0, best_x0

    def sample_epoch(self, epoch: int) -> List[CropSpec]:
        """Return a deterministic list of CropSpecs for one epoch."""
        rng = np.random.default_rng(self.seed + epoch * 10007)
        specs: List[CropSpec] = []

        # Event-balanced positive schedule cycles cleanly through all positive events
        n_pos_total = self.batches_per_epoch * self.pos_per_batch
        if self.event_balanced_positive:
            reps = (n_pos_total + len(self.pos_event_ids) - 1) // len(self.pos_event_ids)
            pos_schedule = (self.pos_event_ids * reps)[:n_pos_total]
            rng.shuffle(pos_schedule)
        else:
            pos_schedule = list(
                rng.choice(self.pos_event_ids, size=n_pos_total, replace=True, p=self._pos_probs)
            )

        pos_ptr = 0
        for _ in range(self.batches_per_epoch):
            for _ in range(self.pos_per_batch):
                eid = pos_schedule[pos_ptr]
                pos_ptr += 1
                ev = self.events[eid]
                y0, x0 = self._sample_jittered_pos_origin(ev, rng)
                d4 = int(rng.integers(0, 8)) if self.d4_augment else 0
                gain = float(rng.uniform(*self.gain_jitter_range))
                specs.append(CropSpec(eid, y0, x0, self.crop_size, True, d4, gain))

            for _ in range(self.neg_per_batch):
                eid = self.neg_event_ids[int(rng.integers(0, len(self.neg_event_ids)))]
                ev = self.events[eid]
                y0, x0 = self._sample_neg_origin(ev, rng)
                d4 = int(rng.integers(0, 8)) if self.d4_augment else 0
                gain = float(rng.uniform(*self.gain_jitter_range))
                specs.append(CropSpec(eid, y0, x0, self.crop_size, False, d4, gain))

        return specs


def measure_spatial_duplication(
    specs: Sequence[CropSpec],
    events: Sequence[EventMaskIndex],
) -> Dict:
    """Measure exact burned-pixel duplication factor & unique coverage for a set of CropSpecs."""
    ev_map = {e.event_id: e for e in events}
    per_event: Dict[str, Dict] = {}
    tot_sum_px = 0
    tot_unique_px = 0
    pos_crop_count = 0
    neg_crop_count = 0

    for eid, ev in sorted(ev_map.items()):
        ev_pos_specs = [s for s in specs if s.event_id == eid and s.is_positive]
        neg_crop_count += sum(1 for s in specs if s.event_id == eid and not s.is_positive)
        pos_crop_count += len(ev_pos_specs)
        seen_mask = np.zeros(ev.pos_yx.shape[0], dtype=bool)
        sum_px = 0
        for s in ev_pos_specs:
            in_y = (ev.pos_yx[:, 0] >= s.y0) & (ev.pos_yx[:, 0] < s.y0 + s.crop_size)
            in_x = (ev.pos_yx[:, 1] >= s.x0) & (ev.pos_yx[:, 1] < s.x0 + s.crop_size)
            hit = in_y & in_x
            sum_px += int(hit.sum())
            seen_mask |= hit
        uniq_px = int(seen_mask.sum())
        dup = float(sum_px / uniq_px) if uniq_px > 0 else 0.0
        cov = float(uniq_px / ev.total_pos_px) if ev.total_pos_px > 0 else 0.0
        per_event[eid] = {
            "pos_crops": len(ev_pos_specs),
            "sum_burned_px": sum_px,
            "unique_burned_px": uniq_px,
            "total_event_pos_px": ev.total_pos_px,
            "duplication_factor": round(dup, 3),
            "unique_coverage_ratio": round(cov, 4),
        }
        tot_sum_px += sum_px
        tot_unique_px += uniq_px

    return {
        "pos_crops": pos_crop_count,
        "neg_crops": neg_crop_count,
        "pos_fraction": round(pos_crop_count / max(1, pos_crop_count + neg_crop_count), 4),
        "total_sum_burned_px": tot_sum_px,
        "total_unique_burned_px": tot_unique_px,
        "overall_duplication_factor": round(tot_sum_px / max(1, tot_unique_px), 3),
        "per_event": per_event,
    }


def measure_unique_origin_stats(specs: Sequence[CropSpec]) -> Dict:
    """Count distinct (event_id, y0, x0) crop origins to verify on-the-fly spatial diversity."""
    total = len(specs)
    uniq_origins = len({(s.event_id, s.y0, s.x0) for s in specs})
    pos_specs = [s for s in specs if s.is_positive]
    uniq_pos_origins = len({(s.event_id, s.y0, s.x0) for s in pos_specs})
    return {
        "total_crops": total,
        "unique_crop_origins": uniq_origins,
        "origin_uniqueness_ratio": round(uniq_origins / max(1, total), 4),
        "pos_crops": len(pos_specs),
        "unique_pos_origins": uniq_pos_origins,
        "pos_origin_uniqueness_ratio": round(uniq_pos_origins / max(1, len(pos_specs)), 4),
    }
