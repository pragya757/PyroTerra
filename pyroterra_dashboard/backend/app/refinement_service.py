"""Pure NumPy + Rasterio Burned-Area Boundary Refinement & Evaluation Engine (Module 1).

Scientific safeguards:
- NEVER modifies original prediction GeoTIFFs, reference masks, checkpoints, or source datasets.
- NEVER reads or uses the reference mask during refinement (strictly independent post-processing).
- Preserves exact original CRS, affine transform, dimensions, dtype (uint8), and NoData (255).
- Clearly separates prediction-only statistics from reference-based validation metrics.
"""

from __future__ import annotations

import csv
import json
import time
import uuid
from collections import deque
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import rasterio
from PIL import Image
from rasterio.warp import transform_bounds

from .config import OUTPUTS_DIR, V2_ROOT
from .db import get_conn, get_job, get_project_detail, get_result, get_upload, touch_project, utc_now
from .geo_utils import polygonize_mask_to_wgs84_geojson, sha256_file
from .schemas import RefinementParams

REFINEMENTS_DIR = OUTPUTS_DIR / "_refinements"
REFINEMENTS_DIR.mkdir(parents=True, exist_ok=True)


# ── Exact Pure-NumPy Morphological & Topological Operations ──────────────────
def _disk_offsets(radius: int) -> List[Tuple[int, int]]:
    r2 = radius * radius
    return [(dy, dx) for dy in range(-radius, radius + 1) for dx in range(-radius, radius + 1) if dy * dy + dx * dx <= r2]


def _binary_dilate(mask: np.ndarray, valid: np.ndarray, radius: int) -> np.ndarray:
    if radius <= 0:
        return mask & valid
    h, w = mask.shape
    m = mask & valid
    out = np.zeros_like(m, dtype=bool)
    for dy, dx in _disk_offsets(radius):
        sy0 = max(0, -dy)
        sy1 = min(h, h - dy)
        sx0 = max(0, -dx)
        sx1 = min(w, w - dx)
        out[sy0 + dy : sy1 + dy, sx0 + dx : sx1 + dx] |= m[sy0:sy1, sx0:sx1]
    return out & valid


def _binary_erode(mask: np.ndarray, valid: np.ndarray, radius: int) -> np.ndarray:
    if radius <= 0:
        return mask & valid
    h, w = mask.shape
    # Treat out-of-bounds and invalid pixels as unchanged boundary (don't artificially erode at invalid edges)
    padded_fg = np.where(valid, mask, True)
    out = np.ones((h, w), dtype=bool)
    for dy, dx in _disk_offsets(radius):
        sy0 = max(0, -dy)
        sy1 = min(h, h - dy)
        sx0 = max(0, -dx)
        sx1 = min(w, w - dx)
        layer = np.ones((h, w), dtype=bool)
        layer[sy0 + dy : sy1 + dy, sx0 + dx : sx1 + dx] = padded_fg[sy0:sy1, sx0:sx1]
        out &= layer
    return out & mask & valid


def _count_components(mask: np.ndarray, connectivity: int = 8) -> Tuple[int, List[int]]:
    """Fast iterative connected-component labeling returning (count, component_sizes)."""
    h, w = mask.shape
    visited = np.zeros((h, w), dtype=bool)
    nbrs = [(-1, 0), (1, 0), (0, -1), (0, 1)]
    if connectivity == 8:
        nbrs += [(-1, -1), (-1, 1), (1, -1), (1, 1)]
    ys, xs = np.nonzero(mask)
    sizes: List[int] = []
    for y0, x0 in zip(ys.tolist(), xs.tolist()):
        if visited[y0, x0]:
            continue
        q = deque([(y0, x0)])
        visited[y0, x0] = True
        sz = 0
        while q:
            cy, cx = q.popleft()
            sz += 1
            for dy, dx in nbrs:
                ny, nx = cy + dy, cx + dx
                if 0 <= ny < h and 0 <= nx < w and mask[ny, nx] and not visited[ny, nx]:
                    visited[ny, nx] = True
                    q.append((ny, nx))
        sizes.append(sz)
    return len(sizes), sizes


def _filter_small_components(mask: np.ndarray, valid: np.ndarray, min_px: int, connectivity: int = 8) -> Tuple[np.ndarray, int]:
    """Remove foreground connected components smaller than min_px. Returns (filtered_mask, removed_component_count)."""
    if min_px <= 0:
        return mask & valid, 0
    h, w = mask.shape
    m = mask & valid
    visited = np.zeros((h, w), dtype=bool)
    out = m.copy()
    nbrs = [(-1, 0), (1, 0), (0, -1), (0, 1)]
    if connectivity == 8:
        nbrs += [(-1, -1), (-1, 1), (1, -1), (1, 1)]
    removed = 0
    ys, xs = np.nonzero(m)
    for y0, x0 in zip(ys.tolist(), xs.tolist()):
        if visited[y0, x0]:
            continue
        q = deque([(y0, x0)])
        comp: List[Tuple[int, int]] = []
        visited[y0, x0] = True
        while q:
            cy, cx = q.popleft()
            comp.append((cy, cx))
            for dy, dx in nbrs:
                ny, nx = cy + dy, cx + dx
                if 0 <= ny < h and 0 <= nx < w and m[ny, nx] and not visited[ny, nx]:
                    visited[ny, nx] = True
                    q.append((ny, nx))
        if len(comp) < min_px:
            for py, px in comp:
                out[py, px] = False
            removed += 1
    return out & valid, removed


def _fill_holes(mask: np.ndarray, valid: np.ndarray, max_hole_px: int = 0) -> Tuple[np.ndarray, int]:
    """Fill interior unburned (0) components surrounded by foreground (1) on valid pixels."""
    h, w = mask.shape
    m = mask & valid
    bg = valid & (~m)
    visited = np.zeros((h, w), dtype=bool)
    nbrs = [(-1, 0), (1, 0), (0, -1), (0, 1)]

    # Seed BFS from image border AND any invalid-adjacent valid background pixels (exterior background)
    q: deque[Tuple[int, int]] = deque()
    for y in range(h):
        for x in (0, w - 1):
            if bg[y, x] and not visited[y, x]:
                visited[y, x] = True
                q.append((y, x))
    for x in range(w):
        for y in (0, h - 1):
            if bg[y, x] and not visited[y, x]:
                visited[y, x] = True
                q.append((y, x))
    if not np.all(valid):
        inv = ~valid
        inv_adj = np.zeros((h, w), dtype=bool)
        for dy, dx in nbrs:
            sy0, sy1 = max(0, -dy), min(h, h - dy)
            sx0, sx1 = max(0, -dx), min(w, w - dx)
            inv_adj[sy0 + dy : sy1 + dy, sx0 + dx : sx1 + dx] |= inv[sy0:sy1, sx0:sx1]
        eys, exs = np.nonzero(bg & inv_adj)
        for y0, x0 in zip(eys.tolist(), exs.tolist()):
            if not visited[y0, x0]:
                visited[y0, x0] = True
                q.append((y0, x0))

    while q:
        cy, cx = q.popleft()
        for dy, dx in nbrs:
            ny, nx = cy + dy, cx + dx
            if 0 <= ny < h and 0 <= nx < w and bg[ny, nx] and not visited[ny, nx]:
                visited[ny, nx] = True
                q.append((ny, nx))

    interior = bg & (~visited)
    if not np.any(interior):
        return m, 0

    out = m.copy()
    filled_count = 0
    if max_hole_px <= 0:
        # Count hole components for transparency
        n_holes, _ = _count_components(interior, connectivity=4)
        out[interior] = True
        return out & valid, n_holes

    i_vis = np.zeros((h, w), dtype=bool)
    iys, ixs = np.nonzero(interior)
    for y0, x0 in zip(iys.tolist(), ixs.tolist()):
        if i_vis[y0, x0]:
            continue
        hq = deque([(y0, x0)])
        comp = []
        i_vis[y0, x0] = True
        while hq:
            cy, cx = hq.popleft()
            comp.append((cy, cx))
            for dy, dx in nbrs:
                ny, nx = cy + dy, cx + dx
                if 0 <= ny < h and 0 <= nx < w and interior[ny, nx] and not i_vis[ny, nx]:
                    i_vis[ny, nx] = True
                    hq.append((ny, nx))
        if len(comp) <= max_hole_px:
            for py, px in comp:
                out[py, px] = True
            filled_count += 1
    return out & valid, filled_count


def _smooth_majority(mask: np.ndarray, valid: np.ndarray, radius: int, iterations: int) -> np.ndarray:
    """Iterative valid-masked binary majority filter for gentle boundary smoothing."""
    if radius <= 0 or iterations <= 0:
        return mask & valid
    h, w = mask.shape
    offs = _disk_offsets(radius)
    cur = mask & valid
    for _ in range(iterations):
        fg_sum = np.zeros((h, w), dtype=np.int16)
        val_sum = np.zeros((h, w), dtype=np.int16)
        for dy, dx in offs:
            sy0, sy1 = max(0, -dy), min(h, h - dy)
            sx0, sx1 = max(0, -dx), min(w, w - dx)
            fg_sum[sy0 + dy : sy1 + dy, sx0 + dx : sx1 + dx] += cur[sy0:sy1, sx0:sx1]
            val_sum[sy0 + dy : sy1 + dy, sx0 + dx : sx1 + dx] += valid[sy0:sy1, sx0:sx1]
        # Strict majority: keep center value on exact tie
        nxt = np.where(fg_sum * 2 > val_sum, True, np.where(fg_sum * 2 < val_sum, False, cur))
        cur = nxt & valid
    return cur


def _extract_boundary(mask: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """1-pixel inner morphological boundary (4-connected erosion)."""
    m = mask & valid
    if not np.any(m):
        return np.zeros_like(m, dtype=bool)
    er = _binary_erode(m, valid, radius=1)
    # Use 4-connected erosion for crisp 1px perimeter
    h, w = m.shape
    padded = np.where(valid, m, True)
    e4 = padded.copy()
    for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
        sy0, sy1 = max(0, -dy), min(h, h - dy)
        sx0, sx1 = max(0, -dx), min(w, w - dx)
        layer = np.ones((h, w), dtype=bool)
        layer[sy0 + dy : sy1 + dy, sx0 + dx : sx1 + dx] = padded[sy0:sy1, sx0:sx1]
        e4 &= layer
    return m & (~e4) & valid


def compute_boundary_f1(pred: np.ndarray, ref: np.ndarray, valid: np.ndarray, tolerance_px: int = 2) -> Dict[str, Any]:
    """Exact disk-tolerance Boundary F1 (Csurka et al. 2013) without SciPy."""
    bp = _extract_boundary(pred, valid)
    br = _extract_boundary(ref, valid)
    np_px = int(bp.sum())
    nr_px = int(br.sum())
    if np_px == 0 and nr_px == 0:
        return {"boundary_precision": None, "boundary_recall": None, "boundary_f1": None, "pred_boundary_px": 0, "ref_boundary_px": 0, "tolerance_px": tolerance_px}
    if np_px == 0 or nr_px == 0:
        return {"boundary_precision": 0.0 if np_px > 0 else None, "boundary_recall": 0.0 if nr_px > 0 else None, "boundary_f1": 0.0, "pred_boundary_px": np_px, "ref_boundary_px": nr_px, "tolerance_px": tolerance_px}
    dr = _binary_dilate(br, valid, tolerance_px)
    dp = _binary_dilate(bp, valid, tolerance_px)
    prec = float((bp & dr).sum()) / float(np_px)
    rec = float((br & dp).sum()) / float(nr_px)
    bf1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    return {
        "boundary_precision": round(prec, 6),
        "boundary_recall": round(rec, 6),
        "boundary_f1": round(bf1, 6),
        "pred_boundary_px": np_px,
        "ref_boundary_px": nr_px,
        "tolerance_px": tolerance_px,
    }


def _compute_metrics_pair(pred: np.ndarray, ref: np.ndarray, valid: np.ndarray, tol_px: int) -> Dict[str, Any]:
    tp = int((pred & ref & valid).sum())
    fp = int((pred & (~ref) & valid).sum())
    tn = int(((~pred) & (~ref) & valid).sum())
    fn = int(((~pred) & ref & valid).sum())
    n_pos = tp + fn
    n_neg = tn + fp
    precision = float(tp / (tp + fp)) if (tp + fp) > 0 else (0.0 if n_pos > 0 else None)
    recall = float(tp / n_pos) if n_pos > 0 else None
    dice = float(2 * tp / (2 * tp + fp + fn)) if (2 * tp + fp + fn) > 0 else (0.0 if n_pos > 0 else None)
    iou = float(tp / (tp + fp + fn)) if (tp + fp + fn) > 0 else (0.0 if n_pos > 0 else None)
    fpr = float(fp / n_neg) if n_neg > 0 else None
    bf = compute_boundary_f1(pred, ref, valid, tolerance_px=tol_px)
    r6 = lambda v: round(float(v), 6) if v is not None else None
    return {
        "tp": tp, "fp": fp, "tn": tn, "fn": fn,
        "evaluated_pixels": tp + fp + tn + fn,
        "reference_burned_pixels": n_pos,
        "precision": r6(precision),
        "recall": r6(recall),
        "dice_f1": r6(dice),
        "iou": r6(iou),
        "fp_rate": r6(fpr),
        **bf,
    }


def _load_reference_mask_for_result(res: Dict[str, Any], expected_shape: Tuple[int, int]) -> Tuple[Optional[np.ndarray], Optional[str], Optional[str]]:
    """Recover original reference_mask upload from the source job params (evaluation-only)."""
    job = get_job(res["job_id"])
    if not job:
        return None, None, None
    ref_uid = (job.get("params") or {}).get("reference_mask_upload_id")
    if not ref_uid:
        return None, None, None
    u = get_upload(ref_uid)
    if not u or not Path(u["stored_path"]).exists():
        return None, None, None
    p = Path(u["stored_path"])
    if p.suffix.lower() == ".npz":
        with np.load(p, allow_pickle=False) as z:
            key = "label" if "label" in z.files else ("mask" if "mask" in z.files else z.files[0])
            arr = z[key].squeeze()
            if arr.shape != expected_shape:
                return None, None, None
            return arr, u["original_filename"], sha256_file(p)
    with rasterio.open(p) as sr:
        arr = sr.read(1)
        if arr.shape != expected_shape:
            return None, None, None
        return arr, u["original_filename"], sha256_file(p)


def _save_mask_png(mask: np.ndarray, valid: np.ndarray, out_png: Path, rgba_fg: List[int]) -> None:
    h, w = mask.shape
    scale = min(1.0, 1024.0 / max(h, w, 1))
    oh, ow = max(1, int(round(h * scale))), max(1, int(round(w * scale)))
    im_m = np.array(Image.fromarray((mask.astype(np.uint8) * 255)).resize((ow, oh), Image.NEAREST)) > 127
    im_v = np.array(Image.fromarray((valid.astype(np.uint8) * 255)).resize((ow, oh), Image.NEAREST)) > 127
    rgba = np.zeros((oh, ow, 4), dtype=np.uint8)
    rgba[im_m & im_v] = rgba_fg
    Image.fromarray(rgba, mode="RGBA").save(out_png, format="PNG")


def _save_diff_png(orig: np.ndarray, refi: np.ndarray, valid: np.ndarray, out_png: Path) -> None:
    h, w = orig.shape
    scale = min(1.0, 1024.0 / max(h, w, 1))
    oh, ow = max(1, int(round(h * scale))), max(1, int(round(w * scale)))
    o = np.array(Image.fromarray((orig.astype(np.uint8) * 255)).resize((ow, oh), Image.NEAREST)) > 127
    r = np.array(Image.fromarray((refi.astype(np.uint8) * 255)).resize((ow, oh), Image.NEAREST)) > 127
    v = np.array(Image.fromarray((valid.astype(np.uint8) * 255)).resize((ow, oh), Image.NEAREST)) > 127
    rgba = np.zeros((oh, ow, 4), dtype=np.uint8)
    rgba[o & r & v] = [255, 208, 70, 210]       # Retained: amber/gold
    rgba[o & (~r) & v] = [239, 68, 68, 235]    # Removed: red
    rgba[(~o) & r & v] = [34, 211, 238, 235]   # Added: cyan
    Image.fromarray(rgba, mode="RGBA").save(out_png, format="PNG")


_SPLIT_CACHE: Optional[Dict[str, Dict[str, str]]] = None


def _load_cabuar_split_lookup() -> Dict[str, Dict[str, str]]:
    """Read-only lookup of CaBuAr Harmonized V1 sample_id -> split provenance."""
    global _SPLIT_CACHE
    if _SPLIT_CACHE is not None:
        return _SPLIT_CACHE
    out: Dict[str, Dict[str, str]] = {}
    manifest = V2_ROOT / "data" / "processed" / "cabuar_harmonized_v1" / "metadata" / "cabuar_split_manifest.csv"
    if manifest.exists():
        with manifest.open(newline="") as f:
            for r in csv.DictReader(f):
                sid = (r.get("sample_id") or r.get("patch_id") or "").strip()
                if sid:
                    out[sid] = {
                        "split": (r.get("split") or "unknown").strip().lower(),
                        "sample_id": sid,
                        "event_id": (r.get("event_id") or "").strip() or None,
                    }
    _SPLIT_CACHE = out
    return out


def resolve_result_provenance(result_id: str) -> Dict[str, Any]:
    """Read-only split provenance lookup from upload filename vs. CaBuAr split manifest."""
    res = get_result(result_id)
    if not res:
        return {"split": "unknown", "sample_id": None, "event_id": None, "source_filename": None}
    fname: Optional[str] = None
    job = get_job(res["job_id"]) if res.get("job_id") else None
    params = (job or {}).get("params") or {}
    for key in ("pre_fire_upload_id", "post_fire_upload_id", "reference_mask_upload_id"):
        uid = params.get(key)
        if uid:
            u = get_upload(uid)
            if u and u.get("original_filename"):
                fname = u["original_filename"]
                break
    if not fname:
        return {"split": "unknown", "sample_id": None, "event_id": None, "source_filename": None}
    stem = Path(fname).stem
    hit = _load_cabuar_split_lookup().get(stem)
    if hit:
        return {**hit, "source_filename": fname}
    return {"split": "unknown", "sample_id": stem, "event_id": None, "source_filename": fname}


def list_refinement_sources() -> List[Dict[str, Any]]:
    """Return every persisted project/result with a real existing predicted_mask.tif."""
    sources: List[Dict[str, Any]] = []
    with get_conn() as conn:
        rows = conn.execute(
            """
            SELECT r.*, p.name AS project_name
            FROM results r
            JOIN projects p ON p.id = r.project_id
            ORDER BY r.created_utc DESC
            """
        ).fetchall()
    for row in rows:
        art = json.loads(row["artifacts_json"])
        tif_p = art.get("predicted_mask_tif")
        if not tif_p or not Path(tif_p).exists():
            continue
        with rasterio.open(tif_p) as src:
            crs_str = src.crs.to_string() if src.crs else None
            shape = [int(src.height), int(src.width)]
            res = [abs(float(src.res[0])), abs(float(src.res[1]))]
        sources.append({
            "result_id": row["id"],
            "project_id": row["project_id"],
            "project_name": row["project_name"],
            "model_id": row["model_id"],
            "seed": int(row["seed"]),
            "threshold_used": float(row["threshold_used"]),
            "burned_pixels": int(row["burned_pixels"]),
            "valid_pixels": int(row["valid_pixels"]),
            "burned_area_ha": row["burned_area_ha"],
            "has_reference_mask": bool(row["has_reference_mask"]),
            "crs": crs_str,
            "shape": shape,
            "resolution": res,
            "created_utc": row["created_utc"],
            "original_metrics": json.loads(row["metrics_json"]) if row["metrics_json"] else None,
            "provenance": resolve_result_provenance(row["id"]),
        })
    return sources


def run_boundary_refinement(source_result_id: str, params: RefinementParams, label: Optional[str] = None) -> Dict[str, Any]:
    """Execute independent post-processing refinement on an existing prediction GeoTIFF."""
    t0 = time.time()
    res = get_result(source_result_id)
    if not res:
        raise ValueError(f"Source result '{source_result_id}' not found.")
    art = res["artifacts"]
    orig_tif_str = art.get("predicted_mask_tif")
    if not orig_tif_str or not Path(orig_tif_str).exists():
        raise ValueError("Source result has no georeferenced predicted_mask.tif on disk.")

    orig_tif_path = Path(orig_tif_str)
    orig_sha = sha256_file(orig_tif_path)

    with rasterio.open(orig_tif_path) as src:
        raw = src.read(1)
        prof = src.profile.copy()
        crs = src.crs
        bounds = tuple(src.bounds)
        nodata_val = 255 if src.nodata is None else int(src.nodata)
        rx, ry = abs(float(src.res[0])), abs(float(src.res[1]))
        h, w = int(src.height), int(src.width)

    valid = raw != nodata_val
    orig_fg = (raw == 1) & valid
    orig_n_comp, _ = _count_components(orig_fg, connectivity=params.component_connectivity)

    # ── Strictly independent refinement pipeline (NEVER touches reference mask!) ──
    cur = orig_fg.copy()
    removed_small_comps = 0
    holes_filled = 0

    if params.opening_radius > 0:
        cur = _binary_erode(cur, valid, params.opening_radius)
        cur = _binary_dilate(cur, valid, params.opening_radius)
    if params.closing_radius > 0:
        cur = _binary_dilate(cur, valid, params.closing_radius)
        cur = _binary_erode(cur, valid, params.closing_radius)
    if params.fill_holes:
        cur, holes_filled = _fill_holes(cur, valid, max_hole_px=params.max_hole_pixels)
    if params.min_component_pixels > 0:
        cur, removed_small_comps = _filter_small_components(cur, valid, params.min_component_pixels, connectivity=params.component_connectivity)
    if params.smooth_radius > 0 and params.smooth_iterations > 0:
        cur = _smooth_majority(cur, valid, params.smooth_radius, params.smooth_iterations)

    refi_fg = cur & valid
    refi_n_comp, _ = _count_components(refi_fg, connectivity=params.component_connectivity)

    # Pixel change accounting
    retained_px = int((orig_fg & refi_fg & valid).sum())
    removed_px = int((orig_fg & (~refi_fg) & valid).sum())
    added_px = int(((~orig_fg) & refi_fg & valid).sum())
    orig_px = int(orig_fg.sum())
    refi_px = int(refi_fg.sum())
    valid_px = int(valid.sum())
    nodata_px = int((~valid).sum())

    # Pixel area in hectares
    if crs and crs.is_projected:
        px_ha = (rx * ry) / 10_000.0
    else:
        mid_lat = 0.5 * (bounds[1] + bounds[3])
        m_lat = 111132.92 - 559.82 * np.cos(2 * np.radians(mid_lat))
        m_lon = 111412.84 * np.cos(np.radians(mid_lat))
        px_ha = abs(rx * m_lon * ry * m_lat) / 10_000.0

    stats = {
        "valid_pixels": valid_px,
        "nodata_pixels": nodata_px,
        "original_burned_pixels": orig_px,
        "refined_burned_pixels": refi_px,
        "original_burned_ha": round(orig_px * px_ha, 3),
        "refined_burned_ha": round(refi_px * px_ha, 3),
        "net_change_pixels": refi_px - orig_px,
        "net_change_ha": round((refi_px - orig_px) * px_ha, 3),
        "retained_pixels": retained_px,
        "removed_pixels": removed_px,
        "added_pixels": added_px,
        "original_components": orig_n_comp,
        "refined_components": refi_n_comp,
        "components_removed_by_filter": removed_small_comps,
        "holes_filled_count": holes_filled,
        "reference_used_during_refinement": False,
        "label": label or "",
    }

    # Save versioned non-destructive outputs
    ref_id = f"ref_{uuid.uuid4().hex[:10]}"
    out_dir = REFINEMENTS_DIR / ref_id
    out_dir.mkdir(parents=True, exist_ok=True)

    refined_arr = np.full((h, w), nodata_val, dtype=np.uint8)
    refined_arr[valid] = refi_fg[valid].astype(np.uint8)

    refined_tif = out_dir / "refined_mask.tif"
    out_prof = prof.copy()
    out_prof.update({"count": 1, "dtype": "uint8", "nodata": nodata_val, "compress": "lzw"})
    with rasterio.open(refined_tif, "w", **out_prof) as dst:
        dst.write(refined_arr, 1)

    gj = polygonize_mask_to_wgs84_geojson(refined_tif)
    refined_geojson = out_dir / "refined_burned_polygons.geojson"
    refined_geojson.write_text(json.dumps(gj))
    stats["refined_polygon_count"] = len(gj["features"])

    orig_png = out_dir / "original_mask_overlay.png"
    refi_png = out_dir / "refined_mask_overlay.png"
    diff_png = out_dir / "diff_overlay.png"
    _save_mask_png(orig_fg, valid, orig_png, [56, 189, 248, 225])
    _save_mask_png(refi_fg, valid, refi_png, [255, 86, 26, 225])
    _save_diff_png(orig_fg, refi_fg, valid, diff_png)

    bounds_wgs84 = None
    if crs:
        minx, miny, maxx, maxy = transform_bounds(crs, "EPSG:4326", *bounds, densify_pts=21)
        bounds_wgs84 = [[float(minx), float(maxy)], [float(maxx), float(maxy)], [float(maxx), float(miny)], [float(minx), float(miny)]]

    # Optional evaluation-only comparison against original reference mask
    metrics_payload: Optional[Dict[str, Any]] = None
    ref_filename = ref_sha = None
    ref_arr, ref_filename, ref_sha = _load_reference_mask_for_result(res, (h, w))
    if ref_arr is not None:
        eval_valid = valid & (ref_arr != 255) & (ref_arr != 2)
        ref_fg = (ref_arr == 1) & eval_valid
        if int(eval_valid.sum()) > 0:
            before = _compute_metrics_pair(orig_fg, ref_fg, eval_valid, params.boundary_tolerance_px)
            after = _compute_metrics_pair(refi_fg, ref_fg, eval_valid, params.boundary_tolerance_px)
            deltas = {}
            for k in ("dice_f1", "iou", "precision", "recall", "fp_rate", "boundary_f1", "boundary_precision", "boundary_recall"):
                bv, av = before.get(k), after.get(k)
                deltas[k] = round(float(av) - float(bv), 6) if (bv is not None and av is not None) else None
            metrics_payload = {
                "before": before,
                "after": after,
                "delta_after_minus_before": deltas,
                "reference_filename": ref_filename,
                "reference_sha256_prefix": ref_sha[:16] if ref_sha else None,
            }

    stats["duration_sec"] = round(time.time() - t0, 3)

    metadata_json = out_dir / "refinement_metadata.json"
    meta_content = {
        "refinement_id": ref_id,
        "created_utc": utc_now(),
        "source_result_id": source_result_id,
        "project_id": res["project_id"],
        "model_id": res["model_id"],
        "seed": res["seed"],
        "source_predicted_mask_tif": str(orig_tif_path),
        "source_predicted_mask_sha256": orig_sha,
        "crs": crs.to_string() if crs else None,
        "transform": [float(v) for v in prof["transform"][:6]],
        "shape": [h, w],
        "nodata": nodata_val,
        "parameters": params.model_dump(),
        "statistics": stats,
        "evaluation_metrics": metrics_payload,
        "scientific_safeguard": "Refinement was executed independently of any reference mask. Reference mask (if present) was loaded strictly afterward for evaluation only.",
    }
    metadata_json.write_text(json.dumps(meta_content, indent=2))

    report_csv = out_dir / "refinement_report.csv"
    with report_csv.open("w", newline="") as f:
        wtr = csv.writer(f)
        wtr.writerow(["field", "value"])
        for k, v in [("refinement_id", ref_id), ("source_result_id", source_result_id), ("model_id", res["model_id"]), ("seed", res["seed"])]:
            wtr.writerow([k, v])
        for k, v in params.model_dump().items():
            wtr.writerow([f"param_{k}", v])
        for k, v in stats.items():
            wtr.writerow([f"stat_{k}", v])
        if metrics_payload:
            for grp in ("before", "after", "delta_after_minus_before"):
                for k, v in metrics_payload[grp].items():
                    wtr.writerow([f"metric_{grp}_{k}", v])

    artifacts = {
        "refined_mask_tif": str(refined_tif),
        "refined_mask_geojson": str(refined_geojson),
        "original_mask_png": str(orig_png),
        "refined_mask_png": str(refi_png),
        "diff_overlay_png": str(diff_png),
        "metadata_json": str(metadata_json),
        "report_csv": str(report_csv),
        "pre_fire_preview_url": art.get("pre_fire_preview_url"),
        "post_fire_preview_url": art.get("post_fire_preview_url"),
        "pre_fire_corners_wgs84": art.get("pre_fire_corners_wgs84"),
        "reference_mask_png": f"/api/v1/results/{source_result_id}/asset/reference_mask_png" if art.get("reference_mask_png") else None,
    }

    now = utc_now()
    with get_conn() as conn:
        conn.execute(
            """
            INSERT INTO refinements (
                id, project_id, source_result_id, model_id, seed,
                params_json, stats_json, metrics_json, artifacts_json,
                bounds_wgs84_json, has_reference_mask, created_utc
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                ref_id, res["project_id"], source_result_id, res["model_id"], int(res["seed"]),
                json.dumps(params.model_dump()), json.dumps(stats),
                json.dumps(metrics_payload) if metrics_payload else None,
                json.dumps(artifacts),
                json.dumps(bounds_wgs84) if bounds_wgs84 else None,
                1 if metrics_payload else 0, now,
            ),
        )
    touch_project(res["project_id"])
    return {
        "id": ref_id,
        "project_id": res["project_id"],
        "source_result_id": source_result_id,
        "model_id": res["model_id"],
        "seed": int(res["seed"]),
        "params": params.model_dump(),
        "stats": stats,
        "metrics": metrics_payload,
        "artifacts": artifacts,
        "bounds_wgs84": bounds_wgs84,
        "has_reference_mask": metrics_payload is not None,
        "created_utc": now,
    }
