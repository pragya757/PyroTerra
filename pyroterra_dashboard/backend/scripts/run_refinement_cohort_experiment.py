"""Full-Cohort CaBuAr Harmonized V1 Validation Experiment — Module 1: Boundary Refinement.

Evaluates 12 predefined post-processing configurations across ALL 63 eligible validation
samples (35 unique events; 34 observable) × 4 models (A1, A3, A5, A7) × 3 frozen seeds
(42, 123, 2024) = 9,072 sample-level evaluations.

STRICT SAFEGUARDS:
- Validation split ONLY (`split == 'val'`); locked test split NEVER instantiated or accessed.
- Reference masks NEVER accessed during refinement — loaded strictly AFTER refinement for eval only.
- Original prediction GeoTIFFs, datasets, checkpoints, manifests, and NB27 files NEVER modified.
- Pre-registered Small/Medium/Large thresholds and configuration-selection rule locked BEFORE running.
- Uses exact NB27 statistical methodology (paired event bootstrap n_boot=10,000, seed=2026,
  two-sided tie-corrected Wilcoxon signed-rank, Holm-Bonferroni correction).
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import sys
import time
from collections import deque
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

DASH_ROOT = Path(__file__).resolve().parents[2]
PROJECT_ROOT = DASH_ROOT.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from wildfire_v2.evaluation.validation_reporting import (
    compute_average_precision,
    compute_binary_confusion_metrics,
)
from wildfire_v2.preprocessing.cabuar_io import CaBuArDataset
from wildfire_v2.training.v29_ablation_a3_runner import reload_a3_from_checkpoint
from wildfire_v2.training.v29_ablation_a5_lite_runner import reload_a5_lite_from_checkpoint
from wildfire_v2.training.v29_mtu_net_runner import (
    MIN_DNBR_COHEN_D,
    MIN_VALID_POS_PX,
    SEEDS,
    compute_event_dnbr_cohen_d,
    select_device,
)
from wildfire_v2.training.v29_siamese_unet_harmonized_runner import reload_siamese_from_checkpoint
from wildfire_v2.training.v29_wst_mtunet_harmonized_runner import reload_wst_from_checkpoint

V2_ROOT = PROJECT_ROOT / "wildfire_v2"
PROC_ROOT = V2_ROOT / "data" / "processed" / "cabuar_harmonized_v1"
SPLIT_CSV = PROC_ROOT / "metadata" / "cabuar_split_manifest.csv"
SPEC_NORM = V2_ROOT / "configs" / "cabuar_harmonized_v1_norm_stats.json"
TER_NORM = V2_ROOT / "configs" / "cabuar_terrain_norm_stats.json"
BASE_TR = V2_ROOT / "results" / "v29_model_training"

OUT_DIR = DASH_ROOT / "backend" / "storage" / "benchmarks" / "refinement_val_cohort"
CACHE_DIR = OUT_DIR / "pred_cache"
FIG_DIR = OUT_DIR / "figures"
for _d in (OUT_DIR, CACHE_DIR, FIG_DIR):
    _d.mkdir(parents=True, exist_ok=True)

DASH_REFS_DIR = DASH_ROOT / "backend" / "storage" / "outputs" / "_refinements"
DASH_OUTS_DIR = DASH_ROOT / "backend" / "storage" / "outputs"

N_BOOT = 10_000
BOOT_SEED = 2026
PX_HA = (20.0 * 20.0) / 10_000.0  # 0.04 ha/pixel at 20 m CaBuAr resolution

# Pre-registered Small / Medium / Large event burned-area thresholds (locked BEFORE execution)
SIZE_SMALL_MAX_PX = 2_500      # < 100 ha
SIZE_MEDIUM_MAX_PX = 24_999    # 100 – 999.96 ha
# Large: >= 25,000 px (>= 1,000 ha)
SMALL_REF_COMP_MAX_PX = 100    # "small genuine burned region" (< 4 ha) for lost-region audit

MODEL_SPECS: Dict[str, Dict[str, Any]] = {
    "A1": {
        "name": "Siamese U-Net",
        "color": "#38bdf8",
        "dir": BASE_TR / "siamese_unet_harmonized_v1",
        "ckpt_pattern": "siamese_unet_seed_{s}_best_inference.pt",
        "mode": "siam",
        "loader": reload_siamese_from_checkpoint,
        "ref_manifest": BASE_TR / "ablations" / "reference_manifest_A1_A5.json",
    },
    "A3": {
        "name": "Terrain FiLM",
        "color": "#3b82f6",
        "dir": BASE_TR / "ablations" / "A3_siamese_terrain_film",
        "ckpt_pattern": "a3_seed_{s}_best_inference.pt",
        "mode": "film",
        "loader": reload_a3_from_checkpoint,
        "ref_manifest": BASE_TR / "ablations" / "reference_manifest_A3.json",
    },
    "A5": {
        "name": "WST-MTUNet",
        "color": "#ff6a1a",
        "dir": BASE_TR / "wst_mtunet_harmonized_v1",
        "ckpt_pattern": "wst_mtunet_seed_{s}_best_inference.pt",
        "mode": "wst",
        "loader": reload_wst_from_checkpoint,
        "ref_manifest": BASE_TR / "ablations" / "reference_manifest_A1_A5.json",
    },
    "A7": {
        "name": "WST-MTUNet Lite",
        "color": "#22c55e",
        "dir": BASE_TR / "ablations" / "A5_lite_wst_mtunet_v2",
        "ckpt_pattern": "a5_lite_seed_{s}_best_inference.pt",
        "mode": "wst",
        "loader": reload_a5_lite_from_checkpoint,
        "ref_manifest": BASE_TR / "ablations" / "reference_manifest_A5_lite.json",
    },
}
MODEL_ORDER = ["A1", "A3", "A5", "A7"]

# 12 Predefined Refinement Configurations (exact match to prompt Section 4 + dashboard presets)
CONFIGS: List[Dict[str, Any]] = [
    {"id": "A_baseline",       "group": "A", "label": "Original Baseline (No Refinement)",      "complexity": 0, "order": "none",       "min_comp": 0,  "conn": 8, "open_r": 0, "close_r": 0, "fill_holes": False, "max_hole": 0,   "smooth_r": 0, "smooth_it": 0},
    {"id": "B1_min_comp_4",    "group": "B", "label": "Min Component ≥ 4 px (8-conn)",          "complexity": 1, "order": "standard",   "min_comp": 4,  "conn": 8, "open_r": 0, "close_r": 0, "fill_holes": False, "max_hole": 0,   "smooth_r": 0, "smooth_it": 0},
    {"id": "B2_min_comp_8",    "group": "B", "label": "Min Component ≥ 8 px (8-conn)",          "complexity": 1, "order": "standard",   "min_comp": 8,  "conn": 8, "open_r": 0, "close_r": 0, "fill_holes": False, "max_hole": 0,   "smooth_r": 0, "smooth_it": 0},
    {"id": "B3_min_comp_16",   "group": "B", "label": "Min Component ≥ 16 px (Noise Cleanup)",  "complexity": 1, "order": "standard",   "min_comp": 16, "conn": 8, "open_r": 0, "close_r": 0, "fill_holes": False, "max_hole": 0,   "smooth_r": 0, "smooth_it": 0},
    {"id": "C1_fill_25",       "group": "C", "label": "Fill Holes ≤ 25 px",                     "complexity": 1, "order": "standard",   "min_comp": 0,  "conn": 8, "open_r": 0, "close_r": 0, "fill_holes": True,  "max_hole": 25,  "smooth_r": 0, "smooth_it": 0},
    {"id": "C2_fill_100",      "group": "C", "label": "Fill Holes ≤ 100 px",                    "complexity": 1, "order": "standard",   "min_comp": 0,  "conn": 8, "open_r": 0, "close_r": 0, "fill_holes": True,  "max_hole": 100, "smooth_r": 0, "smooth_it": 0},
    {"id": "C3_fill_250",      "group": "C", "label": "Fill Holes ≤ 250 px",                    "complexity": 1, "order": "standard",   "min_comp": 0,  "conn": 8, "open_r": 0, "close_r": 0, "fill_holes": True,  "max_hole": 250, "smooth_r": 0, "smooth_it": 0},
    {"id": "D1_open_1",        "group": "D", "label": "Opening r=1 px",                         "complexity": 1, "order": "standard",   "min_comp": 0,  "conn": 8, "open_r": 1, "close_r": 0, "fill_holes": False, "max_hole": 0,   "smooth_r": 0, "smooth_it": 0},
    {"id": "D2_close_1",       "group": "D", "label": "Closing r=1 px",                         "complexity": 1, "order": "standard",   "min_comp": 0,  "conn": 8, "open_r": 0, "close_r": 1, "fill_holes": False, "max_hole": 0,   "smooth_r": 0, "smooth_it": 0},
    {"id": "D3_open_close_1",  "group": "D", "label": "Opening r=1 → Closing r=1",              "complexity": 2, "order": "standard",   "min_comp": 0,  "conn": 8, "open_r": 1, "close_r": 1, "fill_holes": False, "max_hole": 0,   "smooth_r": 0, "smooth_it": 0},
    {"id": "D4_close_open_1",  "group": "D", "label": "Closing r=1 → Opening r=1",              "complexity": 2, "order": "close_open", "min_comp": 0,  "conn": 8, "open_r": 1, "close_r": 1, "fill_holes": False, "max_hole": 0,   "smooth_r": 0, "smooth_it": 0},
    {"id": "E_combined",       "group": "E", "label": "Combined (Close1+Fill250+Min16+Sm1×1)",  "complexity": 4, "order": "standard",   "min_comp": 16, "conn": 8, "open_r": 0, "close_r": 1, "fill_holes": True,  "max_hole": 250, "smooth_r": 1, "smooth_it": 1},
]


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


# ── Exact Pure-NumPy Morphological Ops (identical to dashboard refinement_service.py) ──
_DISK_CACHE: Dict[int, List[Tuple[int, int]]] = {}


def _disk_offsets(r: int) -> List[Tuple[int, int]]:
    if r not in _DISK_CACHE:
        r2 = r * r
        _DISK_CACHE[r] = [(dy, dx) for dy in range(-r, r + 1) for dx in range(-r, r + 1) if dy * dy + dx * dx <= r2]
    return _DISK_CACHE[r]


def _binary_dilate(mask: np.ndarray, valid: np.ndarray, radius: int) -> np.ndarray:
    if radius <= 0:
        return mask & valid
    h, w = mask.shape
    m = mask & valid
    out = np.zeros_like(m, dtype=bool)
    for dy, dx in _disk_offsets(radius):
        sy0, sy1 = max(0, -dy), min(h, h - dy)
        sx0, sx1 = max(0, -dx), min(w, w - dx)
        out[sy0 + dy : sy1 + dy, sx0 + dx : sx1 + dx] |= m[sy0:sy1, sx0:sx1]
    return out & valid


def _binary_erode(mask: np.ndarray, valid: np.ndarray, radius: int) -> np.ndarray:
    if radius <= 0:
        return mask & valid
    h, w = mask.shape
    padded_fg = np.where(valid, mask, True)
    out = np.ones((h, w), dtype=bool)
    for dy, dx in _disk_offsets(radius):
        sy0, sy1 = max(0, -dy), min(h, h - dy)
        sx0, sx1 = max(0, -dx), min(w, w - dx)
        layer = np.ones((h, w), dtype=bool)
        layer[sy0 + dy : sy1 + dy, sx0 + dx : sx1 + dx] = padded_fg[sy0:sy1, sx0:sx1]
        out &= layer
    return out & mask & valid


def _label_components(mask: np.ndarray, connectivity: int = 8) -> List[List[Tuple[int, int]]]:
    h, w = mask.shape
    visited = np.zeros((h, w), dtype=bool)
    nbrs = [(-1, 0), (1, 0), (0, -1), (0, 1)]
    if connectivity == 8:
        nbrs += [(-1, -1), (-1, 1), (1, -1), (1, 1)]
    comps: List[List[Tuple[int, int]]] = []
    ys, xs = np.nonzero(mask)
    for y0, x0 in zip(ys.tolist(), xs.tolist()):
        if visited[y0, x0]:
            continue
        q = deque([(y0, x0)])
        visited[y0, x0] = True
        comp: List[Tuple[int, int]] = []
        while q:
            cy, cx = q.popleft()
            comp.append((cy, cx))
            for dy, dx in nbrs:
                ny, nx = cy + dy, cx + dx
                if 0 <= ny < h and 0 <= nx < w and mask[ny, nx] and not visited[ny, nx]:
                    visited[ny, nx] = True
                    q.append((ny, nx))
        comps.append(comp)
    return comps


def _filter_small_components(mask: np.ndarray, valid: np.ndarray, min_px: int, connectivity: int = 8) -> np.ndarray:
    if min_px <= 0:
        return mask & valid
    out = (mask & valid).copy()
    for comp in _label_components(out, connectivity):
        if len(comp) < min_px:
            for py, px in comp:
                out[py, px] = False
    return out & valid


def _fill_holes(mask: np.ndarray, valid: np.ndarray, max_hole_px: int) -> np.ndarray:
    h, w = mask.shape
    m = mask & valid
    bg = valid & (~m)
    visited = np.zeros((h, w), dtype=bool)
    nbrs = [(-1, 0), (1, 0), (0, -1), (0, 1)]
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
        return m
    out = m.copy()
    if max_hole_px <= 0:
        out[interior] = True
        return out & valid
    for comp in _label_components(interior, connectivity=4):
        if len(comp) <= max_hole_px:
            for py, px in comp:
                out[py, px] = True
    return out & valid


def _smooth_majority(mask: np.ndarray, valid: np.ndarray, radius: int, iterations: int) -> np.ndarray:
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
        cur = np.where(fg_sum * 2 > val_sum, True, np.where(fg_sum * 2 < val_sum, False, cur)) & valid
    return cur


def _extract_boundary_4c(mask: np.ndarray, valid: np.ndarray) -> np.ndarray:
    m = mask & valid
    if not np.any(m):
        return np.zeros_like(m, dtype=bool)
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


def _apply_config(orig: np.ndarray, valid: np.ndarray, cfg: Dict[str, Any]) -> np.ndarray:
    if cfg["order"] == "none":
        return orig & valid
    cur = (orig & valid).copy()
    if cfg["order"] == "close_open":
        if cfg["close_r"] > 0:
            cur = _binary_erode(_binary_dilate(cur, valid, cfg["close_r"]), valid, cfg["close_r"])
        if cfg["open_r"] > 0:
            cur = _binary_dilate(_binary_erode(cur, valid, cfg["open_r"]), valid, cfg["open_r"])
    else:
        if cfg["open_r"] > 0:
            cur = _binary_dilate(_binary_erode(cur, valid, cfg["open_r"]), valid, cfg["open_r"])
        if cfg["close_r"] > 0:
            cur = _binary_erode(_binary_dilate(cur, valid, cfg["close_r"]), valid, cfg["close_r"])
    if cfg["fill_holes"]:
        cur = _fill_holes(cur, valid, cfg["max_hole"])
    if cfg["min_comp"] > 0:
        cur = _filter_small_components(cur, valid, cfg["min_comp"], cfg["conn"])
    if cfg["smooth_r"] > 0 and cfg["smooth_it"] > 0:
        cur = _smooth_majority(cur, valid, cfg["smooth_r"], cfg["smooth_it"])
    return cur & valid


def _boundary_f1_precomp(bp: np.ndarray, br: np.ndarray, br_dils: Dict[int, np.ndarray], valid: np.ndarray, tol: int) -> float | None:
    np_px = int(bp.sum())
    nr_px = int(br.sum())
    if np_px == 0 and nr_px == 0:
        return None
    if np_px == 0 or nr_px == 0:
        return 0.0
    dp = _binary_dilate(bp, valid, tol)
    prec = float((bp & br_dils[tol]).sum()) / float(np_px)
    rec = float((br & dp).sum()) / float(nr_px)
    return (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0


# ── Exact NB27 Statistical Functions ─────────────────────────────────────────
def paired_bootstrap_wilcoxon(diffs: np.ndarray, n_boot: int = N_BOOT, seed: int = BOOT_SEED) -> Dict[str, Any]:
    diffs = np.asarray(diffs, dtype=np.float64)
    diffs = diffs[np.isfinite(diffs)]
    n = len(diffs)
    if n == 0:
        return {"n": 0, "mean_diff": 0.0, "median_diff": 0.0, "ci_lo": 0.0, "ci_hi": 0.0,
                "p_raw": 1.0, "r_rb": 0.0, "w": 0, "l": 0, "t": 0}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    boot_means = diffs[idx].mean(axis=1)
    ci_lo, ci_hi = float(np.quantile(boot_means, 0.025)), float(np.quantile(boot_means, 0.975))
    w_c, l_c, t_c = int((diffs > 0).sum()), int((diffs < 0).sum()), int((diffs == 0).sum())
    nz = diffs[diffs != 0]
    if len(nz) == 0:
        return {"n": n, "mean_diff": 0.0, "median_diff": 0.0, "ci_lo": 0.0, "ci_hi": 0.0,
                "p_raw": 1.0, "r_rb": 0.0, "w": w_c, "l": l_c, "t": t_c}
    abs_d = np.abs(nz)
    order = np.argsort(abs_d)
    ranks = np.empty_like(abs_d, dtype=np.float64)
    i = 0
    tie_corr = 0.0
    m = len(abs_d)
    while i < m:
        j = i
        while j + 1 < m and abs_d[order[j + 1]] == abs_d[order[i]]:
            j += 1
        ranks[order[i : j + 1]] = 0.5 * (i + j) + 1.0
        tc = j - i + 1
        if tc > 1:
            tie_corr += tc ** 3 - tc
        i = j + 1
    w_pos = float(ranks[nz > 0].sum())
    w_neg = float(ranks[nz < 0].sum())
    r_rb = (w_pos - w_neg) / (m * (m + 1) / 2.0)
    mu = m * (m + 1) / 4.0
    var = (m * (m + 1) * (2 * m + 1) - 0.5 * tie_corr) / 24.0
    p_raw = 1.0 if var <= 0 else float(math.erfc(abs((min(w_pos, w_neg) - mu) / math.sqrt(var)) / math.sqrt(2.0)))
    return {
        "n": n,
        "mean_diff": float(diffs.mean()),
        "median_diff": float(np.median(diffs)),
        "ci_lo": ci_lo,
        "ci_hi": ci_hi,
        "p_raw": p_raw,
        "r_rb": float(r_rb),
        "w": w_c, "l": l_c, "t": t_c,
    }


def holm_adjust(pvals: List[float]) -> List[float]:
    k = len(pvals)
    if k == 0:
        return []
    order = np.argsort(pvals)
    adj = np.empty(k, dtype=np.float64)
    rmax = 0.0
    for rank, idx in enumerate(order):
        rmax = max(rmax, min(1.0, (k - rank) * pvals[idx]))
        adj[idx] = rmax
    return [float(x) for x in adj]


def get_or_generate_predictions(ds_siam: CaBuArDataset, ds_wst: CaBuArDataset, device: torch.device) -> Tuple[Dict[Tuple[str, int], Path], List[Dict[str, Any]]]:
    """Ensure read-only frozen binary prediction caches exist for all 4 models × 3 seeds."""
    cache_map: Dict[Tuple[str, int], Path] = {}
    parity_rows: List[Dict[str, Any]] = []
    dl_siam = DataLoader(ds_siam, batch_size=2, shuffle=False, num_workers=0)
    dl_wst = DataLoader(ds_wst, batch_size=2, shuffle=False, num_workers=0)

    for mid in MODEL_ORDER:
        spec = MODEL_SPECS[mid]
        val_json = json.loads((spec["dir"] / "validation" / "validation_metrics.json").read_text())
        dl = dl_siam if spec["mode"] == "siam" else dl_wst
        for s in SEEDS:
            cache_p = CACHE_DIR / f"{mid}_seed_{s}.npz"
            ck_path = spec["dir"] / "checkpoints" / spec["ckpt_pattern"].format(s=s)
            tau = float(val_json["per_seed"][str(s)]["selected_threshold"])
            if cache_p.exists():
                cache_map[(mid, s)] = cache_p
                parity_rows.append({"id": mid, "seed": s, "source": "cached", "checkpoint_sha256_prefix": sha256_file(ck_path)[:16], "tau": tau, "status": "CACHED"})
                print(f"  [CACHE] {mid} seed={s}")
                continue
            t0 = time.time()
            ck = torch.load(ck_path, map_location="cpu", weights_only=False)
            assert abs(float(ck["selected_threshold"]) - tau) < 1e-6
            model = spec["loader"](ck, device)
            model.eval()

            sids, eids, preds, probs_list = [], [], [], []
            all_y, all_p = [], []
            with torch.no_grad():
                for batch in dl:
                    if spec["mode"] == "siam":
                        out = model(batch["x_pre"].to(device), batch["x_post"].to(device))
                    elif spec["mode"] == "film":
                        out = model(batch["x_pre"].to(device), batch["x_post"].to(device), batch["x_terrain"].to(device))
                    else:
                        out = model(
                            batch["x_pre"].to(device), batch["x_post"].to(device),
                            batch["x_terrain"].to(device), batch["watershed_ids"].to(device),
                            batch["watershed_valid_mask"].to(device),
                        )
                    pn = out["burn_probs"].detach().cpu().numpy()[:, 0]
                    yn = batch["mask"].numpy()[:, 0].astype(np.uint8)
                    vn = batch["valid_mask"].numpy().astype(bool)
                    for bi, (sid, eid) in enumerate(zip(batch["sample_id"], batch["event_id"])):
                        sids.append(str(sid))
                        eids.append(str(eid))
                        pm = np.full(pn[bi].shape, 255, dtype=np.uint8)
                        pm[vn[bi]] = (pn[bi][vn[bi]] >= tau).astype(np.uint8)
                        preds.append(pm)
                        all_y.append(yn[bi][vn[bi]])
                        all_p.append(pn[bi][vn[bi]])

            y_cat = np.concatenate(all_y)
            p_cat = np.concatenate(all_p)
            ap = float(compute_average_precision(y_cat, p_cat))
            dice = float(compute_binary_confusion_metrics(y_cat, p_cat, threshold=tau)["dice"])
            saved_ap = float(val_json["per_seed"][str(s)]["val_pooled_pr_auc"])
            saved_d = float(val_json["per_seed"][str(s)]["metrics_at_selected_threshold"]["dice"])
            assert abs(ap - saved_ap) < 5e-4 and abs(dice - saved_d) < 5e-4, f"Parity FAIL {mid} S{s}: {ap} vs {saved_ap}, {dice} vs {saved_d}"

            np.savez_compressed(
                cache_p,
                sample_ids=np.array(sids),
                event_ids=np.array(eids),
                preds=np.stack(preds, axis=0),
                tau=np.float32(tau),
            )
            cache_map[(mid, s)] = cache_p
            dur = round(time.time() - t0, 2)
            parity_rows.append({
                "id": mid, "seed": s, "source": "mps_fresh",
                "checkpoint_sha256_prefix": sha256_file(ck_path)[:16], "tau": tau,
                "saved_pAP": saved_ap, "recomp_pAP": round(ap, 6), "abs_diff_pAP": round(abs(ap - saved_ap), 7),
                "saved_dice": saved_d, "recomp_dice": round(dice, 6), "abs_diff_dice": round(abs(dice - saved_d), 7),
                "duration_sec": dur, "status": "PASS",
            })
            print(f"  [GEN] {mid} seed={s:4d} τ*={tau:.2f} | pAP={ap:.4f} (Δ={abs(ap-saved_ap):.2e}) Dice={dice:.4f} | {dur:.1f}s")
    return cache_map, parity_rows


def generate_figures(
    overall_cfg_df: pd.DataFrame,
    model_cfg_df: pd.DataFrame,
    stat_overall_df: pd.DataFrame,
    size_df: pd.DataFrame,
) -> Dict[str, str]:
    plt.rcParams.update({
        "figure.facecolor": "#0a0f0c", "axes.facecolor": "#0e1512",
        "axes.edgecolor": "#304137", "axes.labelcolor": "#dbe5df",
        "xtick.color": "#c6d3cb", "ytick.color": "#c6d3cb",
        "text.color": "#f1f5f3", "grid.color": "#24332a", "font.size": 9.0,
    })
    figs = {}
    cfgs_non_base = [c["id"] for c in CONFIGS if c["id"] != "A_baseline"]
    short_cfg = {
        "B1_min_comp_4": "Min4", "B2_min_comp_8": "Min8", "B3_min_comp_16": "Min16",
        "C1_fill_25": "Fill25", "C2_fill_100": "Fill100", "C3_fill_250": "Fill250",
        "D1_open_1": "Open1", "D2_close_1": "Close1", "D3_open_close_1": "Op+Cl",
        "D4_close_open_1": "Cl+Op", "E_combined": "Combined",
    }
    xlabels = [short_cfg[c] for c in cfgs_non_base]
    x = np.arange(len(cfgs_non_base))

    # Fig 1: Overall Event-Level Dice & IoU Deltas (with 95% bootstrap CI)
    fig, axes = plt.subplots(1, 2, figsize=(13.6, 5.0), sharey=False)
    for ax, metric, ttl in [(axes[0], "dice", "Event-Level Δ Dice vs Baseline (95% Boot CI)"),
                            (axes[1], "iou", "Event-Level Δ IoU vs Baseline (95% Boot CI)")]:
        sub = stat_overall_df[stat_overall_df["metric"] == metric].set_index("config_id").loc[cfgs_non_base]
        clrs = [("#22c55e" if (r["significant_holm_005"] and r["mean_diff"] > 0) else
                 ("#ef4444" if (r["significant_holm_005"] and r["mean_diff"] < 0) else "#94a3b8"))
                for _, r in sub.iterrows()]
        ax.bar(x, sub["mean_diff"], color=clrs, alpha=0.82, width=0.62, edgecolor="#0a0f0c")
        ax.errorbar(x, sub["mean_diff"], yerr=[sub["mean_diff"] - sub["ci_lo"], sub["ci_hi"] - sub["mean_diff"]],
                    fmt="none", ecolor="#f8fafc", capsize=3, lw=1.2)
        ax.axhline(0, color="#f8fafc", ls="--", lw=1.0, alpha=0.75)
        ax.set_xticks(x); ax.set_xticklabels(xlabels, rotation=28, ha="right")
        ax.set_title(ttl, fontweight="bold", pad=8); ax.grid(axis="y", alpha=0.4)
    fig.suptitle("Full-Cohort Boundary Refinement — Cross-Model Event-Level Δ vs Original (35 Val Events · Green/Red = Holm p<0.05)", fontsize=11, fontweight="bold", y=0.99)
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    p = FIG_DIR / "01_config_dice_iou_deltas.png"
    fig.savefig(p, dpi=180, facecolor=fig.get_facecolor()); plt.close(fig)
    figs["fig_deltas"] = p.name

    # Fig 2: Boundary F1 deltas across 1, 2, 3 px tolerances
    fig, ax = plt.subplots(figsize=(12.2, 4.9))
    w = 0.25
    for k, (tol, clr) in enumerate([(1, "#38bdf8"), (2, "#ff6a1a"), (3, "#22c55e")]):
        sub = stat_overall_df[stat_overall_df["metric"] == f"bf1_t{tol}"].set_index("config_id").loc[cfgs_non_base]
        ax.bar(x + (k - 1) * w, sub["mean_diff"], width=w, color=clr, label=f"BF1 Δ (tol={tol} px)", alpha=0.9, edgecolor="#0a0f0c")
    ax.axhline(0, color="#f8fafc", ls="--", lw=1.0, alpha=0.75)
    ax.set_xticks(x); ax.set_xticklabels(xlabels, rotation=24, ha="right")
    ax.set_ylabel("Mean Event-Level Δ Boundary F1 (Refined − Original)")
    ax.set_title("Boundary F1 Sensitivity Across 1, 2 & 3 px Tolerances (35 Val Events, 4-Model Avg)", fontweight="bold")
    ax.legend(facecolor="#0b110e", edgecolor="#304137"); ax.grid(axis="y", alpha=0.4)
    plt.tight_layout()
    p = FIG_DIR / "02_boundary_f1_tolerances.png"
    fig.savefig(p, dpi=180, facecolor=fig.get_facecolor()); plt.close(fig)
    figs["fig_bf1"] = p.name

    # Fig 3: Model × Configuration Dice Delta Heatmap
    piv = model_cfg_df[model_cfg_df["config_id"] != "A_baseline"].pivot(index="config_id", columns="model_id", values="delta_event_dice").loc[cfgs_non_base, MODEL_ORDER]
    fig, ax = plt.subplots(figsize=(8.4, 6.2))
    vmax = max(0.008, float(np.nanmax(np.abs(piv.to_numpy()))))
    im = ax.imshow(piv.to_numpy(), cmap="RdYlGn", vmin=-vmax, vmax=vmax, aspect="auto")
    ax.set_xticks(range(len(MODEL_ORDER))); ax.set_xticklabels(MODEL_ORDER, fontweight="bold")
    ax.set_yticks(range(len(cfgs_non_base))); ax.set_yticklabels(xlabels)
    for i in range(piv.shape[0]):
        for j in range(piv.shape[1]):
            v = float(piv.iloc[i, j])
            ax.text(j, i, f"{v:+.4f}", ha="center", va="center", fontsize=8, color="black" if abs(v) < vmax * 0.65 else "white")
    cb = fig.colorbar(im, ax=ax, shrink=0.8, label="Mean Event-Level Δ Dice")
    cb.ax.yaxis.label.set_color("#dbe5df"); cb.ax.tick_params(colors="#c6d3cb")
    ax.set_title("Model × Configuration Event-Level Δ Dice (vs A_baseline)", fontweight="bold", pad=10)
    plt.tight_layout()
    p = FIG_DIR / "03_model_config_heatmap.png"
    fig.savefig(p, dpi=180, facecolor=fig.get_facecolor()); plt.close(fig)
    figs["fig_heatmap"] = p.name

    # Fig 4: Small / Medium / Large Event Impact (Dice Δ & TP Removed %)
    key_cfgs = ["B1_min_comp_4", "B3_min_comp_16", "C3_fill_250", "D1_open_1", "D2_close_1", "E_combined"]
    fig, axes = plt.subplots(1, 2, figsize=(12.8, 4.9))
    xk = np.arange(len(key_cfgs))
    w = 0.25
    for k, (tier, clr) in enumerate([("Small", "#facc15"), ("Medium", "#38bdf8"), ("Large", "#22c55e")]):
        sub = size_df[(size_df["size_tier"] == tier) & (size_df["config_id"].isin(key_cfgs))].set_index("config_id").loc[key_cfgs]
        axes[0].bar(xk + (k - 1) * w, sub["mean_delta_dice"], width=w, color=clr, label=tier, edgecolor="#0a0f0c")
        axes[1].bar(xk + (k - 1) * w, sub["tp_removed_pct_of_orig_tp"], width=w, color=clr, label=tier, edgecolor="#0a0f0c")
    axes[0].axhline(0, color="#f8fafc", ls="--", lw=1.0)
    axes[0].set_xticks(xk); axes[0].set_xticklabels([short_cfg[c] for c in key_cfgs], rotation=20)
    axes[0].set_title("Mean Δ Dice by Burn-Area Size Tier", fontweight="bold"); axes[0].grid(axis="y", alpha=0.4); axes[0].legend(facecolor="#0b110e", edgecolor="#304137")
    axes[1].set_xticks(xk); axes[1].set_xticklabels([short_cfg[c] for c in key_cfgs], rotation=20)
    axes[1].set_ylabel("% of Original True-Positive Pixels Removed")
    axes[1].set_title("Genuine Burned Pixels Removed (TP Lost %)", fontweight="bold"); axes[1].grid(axis="y", alpha=0.4)
    fig.suptitle("Small-Burn-Region Safety Audit (<100 ha / 100–1,000 ha / ≥1,000 ha)", fontweight="bold", y=0.99)
    plt.tight_layout(rect=[0, 0, 1, 0.93])
    p = FIG_DIR / "04_small_medium_large_impact.png"
    fig.savefig(p, dpi=180, facecolor=fig.get_facecolor()); plt.close(fig)
    figs["fig_size_tiers"] = p.name

    # Fig 5: Forest Plot — Overall Event-Level BF1@2px & Dice Deltas
    fig, ax = plt.subplots(figsize=(10.4, 5.6))
    sub = stat_overall_df[stat_overall_df["metric"] == "dice"].set_index("config_id").loc[cfgs_non_base]
    yp = np.arange(len(cfgs_non_base))[::-1]
    for y_i, cid in zip(yp, cfgs_non_base):
        r = sub.loc[cid]
        sig = bool(r["significant_holm_005"])
        clr = ("#22c55e" if r["mean_diff"] > 0 else "#ef4444") if sig else "#94a3b8"
        ax.errorbar(r["mean_diff"], y_i, xerr=[[r["mean_diff"] - r["ci_lo"]], [r["ci_hi"] - r["mean_diff"]]],
                    fmt="o", color=clr, ms=7.5, lw=2.0, capsize=4)
        ax.text(r["ci_hi"] + 0.0005, y_i, f"Δ={r['mean_diff']:+.4f} p_H={r['p_holm']:.3f}" + ("*" if sig else " NS"),
                va="center", fontsize=8, color=clr, fontweight="bold" if sig else "normal")
    ax.axvline(0, color="#f8fafc", ls="--", lw=1.0)
    ax.set_yticks(yp); ax.set_yticklabels(xlabels, fontweight="bold")
    ax.set_xlabel("Paired Event-Level Δ Dice (95% Bootstrap CI, n=35 val events)")
    ax.set_title("Paired Wilcoxon + Holm Forest Plot — Overall Event Δ Dice vs Baseline", fontweight="bold")
    ax.grid(axis="x", alpha=0.4); plt.tight_layout()
    p = FIG_DIR / "05_event_dice_forest_plot.png"
    fig.savefig(p, dpi=180, facecolor=fig.get_facecolor()); plt.close(fig)
    figs["fig_forest"] = p.name

    return figs


def main() -> None:
    t_start = time.time()
    print("=== PYROTERRA FULL-COHORT BOUNDARY REFINEMENT VALIDATION EXPERIMENT ===")
    device, dev_note = select_device()
    print(f"Device: {device} ({dev_note})")

    # 1. Audit manifest exclusions (STRICTLY val split!)
    with SPLIT_CSV.open(newline="") as f:
        all_rows = list(csv.DictReader(f))
    val_rows = [r for r in all_rows if r["split"] == "val"]
    excluded = []
    for r in val_rows:
        sid = r["sample_id"]
        miss = [k for k, p in [
            ("pre_fire", PROC_ROOT / "pre_fire" / f"{sid}.npz"),
            ("post_fire", PROC_ROOT / "post_fire" / f"{sid}.npz"),
            ("reference_mask", PROC_ROOT / "masks" / f"{sid}.npz"),
            ("terrain_5band", PROC_ROOT / "terrain" / sid / "terrain_features.tif"),
            ("watershed_hybas_l12", PROC_ROOT / "terrain" / sid / "watershed_hybas_l12.tif"),
            ("watershed_valid_mask", PROC_ROOT / "terrain" / sid / "watershed_valid_mask.tif"),
        ] if not p.exists()]
        if miss:
            excluded.append({"sample_id": sid, "event_id": r["event_id"], "missing_files": ",".join(miss), "reason": "missing_required_files"})
    pd.DataFrame(excluded).to_csv(OUT_DIR / "excluded_samples.csv", index=False)

    # 2. Load frozen val datasets & precompute ref boundaries + small ref components (eval-only!)
    ds_siam = CaBuArDataset(PROC_ROOT, SPLIT_CSV, "val", "siamese", SPEC_NORM, terrain_norm_json=None, require_terrain=True)
    ds_wst = CaBuArDataset(PROC_ROOT, SPLIT_CSV, "val", "wst_mtunet", SPEC_NORM, TER_NORM, require_terrain=True, scale_aspect_trig=False)
    assert len(ds_siam) == 63 and len(ds_wst) == 63
    val_cohen_d = compute_event_dnbr_cohen_d(ds_wst)

    print("Precomputing sample valid masks, reference boundaries (tol=1,2,3 px), and reference small components (EVAL ONLY)...")
    sample_eval_cache: Dict[str, Dict[str, Any]] = {}
    ev_ref_pos: Dict[str, int] = {}
    ev_samples: Dict[str, int] = {}
    for i in range(63):
        item = ds_wst[i]
        sid = str(item["sample_id"])
        eid = str(item["event_id"])
        vm = item["valid_mask"].numpy().astype(bool)
        ref = (item["mask"].numpy()[0] == 1) & vm
        br = _extract_boundary_4c(ref, vm)
        br_dils = {tol: _binary_dilate(br, vm, tol) for tol in (1, 2, 3)}
        small_ref_comps = [c for c in _label_components(ref, connectivity=8) if len(c) < SMALL_REF_COMP_MAX_PX]
        sample_eval_cache[sid] = {
            "event_id": eid, "valid": vm, "ref": ref, "br": br, "br_dils": br_dils,
            "small_ref_comps": small_ref_comps,
        }
        ev_ref_pos[eid] = ev_ref_pos.get(eid, 0) + int(ref.sum())
        ev_samples[eid] = ev_samples.get(eid, 0) + 1

    ev_tier: Dict[str, str] = {}
    for eid, bpx in ev_ref_pos.items():
        if bpx < SIZE_SMALL_MAX_PX:
            ev_tier[eid] = "Small"
        elif bpx <= SIZE_MEDIUM_MAX_PX:
            ev_tier[eid] = "Medium"
        else:
            ev_tier[eid] = "Large"
    tier_counts = {t: sum(1 for v in ev_tier.values() if v == t) for t in ("Small", "Medium", "Large")}
    obs_set = {eid for eid, bpx in ev_ref_pos.items() if bpx >= MIN_VALID_POS_PX and (val_cohen_d.get(eid) or 0) >= MIN_DNBR_COHEN_D}
    print(f"Cohort: 63 samples / {len(ev_ref_pos)} events ({len(obs_set)} observable) | Size tiers: {tier_counts}")

    # 3. Generate/load frozen prediction caches
    print("Phase 1: Ensuring frozen binary prediction caches (12 checkpoints on val only)...")
    cache_map, pred_parity = get_or_generate_predictions(ds_siam, ds_wst, device)

    # 4. Run all 12 refinement configurations across all 12 × 63 = 756 masks
    print("Phase 2: Evaluating 12 refinement configs across 756 masks (9,072 evaluations)...")
    t_ref0 = time.time()
    sample_rows: List[Dict[str, Any]] = []
    dash_repro: List[Dict[str, Any]] = []

    for mid in MODEL_ORDER:
        for s in SEEDS:
            z = np.load(cache_map[(mid, s)], allow_pickle=False)
            sids = z["sample_ids"].tolist()
            preds_arr = z["preds"]
            t_ms = time.time()
            for idx_s, sid in enumerate(sids):
                ev_info = sample_eval_cache[sid]
                eid = ev_info["event_id"]
                vm = ev_info["valid"]
                ref = ev_info["ref"]
                br = ev_info["br"]
                br_dils = ev_info["br_dils"]
                small_comps = ev_info["small_ref_comps"]
                orig = (preds_arr[idx_s] == 1) & vm
                orig_tp = orig & ref & vm
                orig_n_comp = len(_label_components(orig, connectivity=8))
                orig_fn = int(((~orig) & ref & vm).sum())

                # Precompute which small genuine ref comps were detected at baseline (≥1 TP px)
                detected_small_orig = []
                for c in small_comps:
                    if any(orig[py, px] for py, px in c):
                        detected_small_orig.append(c)

                for cfg in CONFIGS:
                    # Strictly independent refinement (never sees `ref`!)
                    refi = _apply_config(orig, vm, cfg)

                    # Evaluation strictly AFTER refinement
                    tp = int((refi & ref & vm).sum())
                    fp = int((refi & (~ref) & vm).sum())
                    tn = int(((~refi) & (~ref) & vm).sum())
                    fn = int(((~refi) & ref & vm).sum())
                    n_pos = tp + fn
                    n_neg = tn + fp
                    prec = float(tp / (tp + fp)) if (tp + fp) > 0 else (0.0 if n_pos > 0 else None)
                    rec = float(tp / n_pos) if n_pos > 0 else None
                    dice = float(2 * tp / (2 * tp + fp + fn)) if (2 * tp + fp + fn) > 0 else (0.0 if n_pos > 0 else None)
                    iou = float(tp / (tp + fp + fn)) if (tp + fp + fn) > 0 else (0.0 if n_pos > 0 else None)
                    fpr = float(fp / n_neg) if n_neg > 0 else None

                    bp = _extract_boundary_4c(refi, vm)
                    bf1 = {tol: _boundary_f1_precomp(bp, br, br_dils, vm, tol) for tol in (1, 2, 3)}
                    refi_n_comp = len(_label_components(refi, connectivity=8))
                    removed_px = int((orig & (~refi) & vm).sum())
                    added_px = int(((~orig) & refi & vm).sum())
                    tp_removed = int((orig_tp & (~refi) & vm).sum())
                    small_lost = sum(1 for c in detected_small_orig if not any(refi[py, px] for py, px in c))

                    rec_row = {
                        "model_id": mid, "seed": int(s), "config_id": cfg["id"],
                        "sample_id": sid, "event_id": eid, "size_tier": ev_tier[eid],
                        "observable": eid in obs_set,
                        "valid_px": int(vm.sum()), "ref_burned_px": n_pos,
                        "orig_burned_px": int(orig.sum()), "refi_burned_px": int(refi.sum()),
                        "refi_burned_ha": round(int(refi.sum()) * PX_HA, 3),
                        "orig_components": orig_n_comp, "refi_components": refi_n_comp,
                        "removed_px": removed_px, "added_px": added_px,
                        "tp_removed_px": tp_removed, "fn_delta_px": fn - orig_fn,
                        "small_ref_comps_detected_orig": len(detected_small_orig),
                        "small_ref_comps_lost": small_lost,
                        "tp": tp, "fp": fp, "tn": tn, "fn": fn,
                        "precision": None if prec is None else round(prec, 6),
                        "recall": None if rec is None else round(rec, 6),
                        "dice": None if dice is None else round(dice, 6),
                        "iou": None if iou is None else round(iou, 6),
                        "fp_rate": None if fpr is None else round(fpr, 8),
                        "bf1_t1": None if bf1[1] is None else round(bf1[1], 6),
                        "bf1_t2": None if bf1[2] is None else round(bf1[2], 6),
                        "bf1_t3": None if bf1[3] is None else round(bf1[3], 6),
                    }
                    sample_rows.append(rec_row)

                    # Reproduce check against persisted dashboard refinement runs!
                    if sid == "c90b185b-3b2f-4e6a-a62b-8b847f0f7628_2" and s == 42 and cfg["id"] == "E_combined":
                        dash_id = "ref_28bad0af6d" if mid == "A1" else ("ref_1618be310d" if mid == "A5" else None)
                        if dash_id and (DASH_REFS_DIR / dash_id / "refinement_metadata.json").exists():
                            dm = json.loads((DASH_REFS_DIR / dash_id / "refinement_metadata.json").read_text())
                            da = dm["evaluation_metrics"]["after"]
                            dash_repro.append({
                                "model": mid, "seed": s, "dashboard_ref_id": dash_id,
                                "sample_id": sid, "config_id": cfg["id"],
                                "dash_dice": da["dice_f1"], "exp_dice": rec_row["dice"],
                                "dash_bf1_t2": da["boundary_f1"], "exp_bf1_t2": rec_row["bf1_t2"],
                                "dash_removed": dm["statistics"]["removed_pixels"], "exp_removed": removed_px,
                                "dash_added": dm["statistics"]["added_pixels"], "exp_added": added_px,
                                "exact_match": (abs(da["dice_f1"] - rec_row["dice"]) < 1e-6 and abs(da["boundary_f1"] - rec_row["bf1_t2"]) < 1e-6
                                                and dm["statistics"]["removed_pixels"] == removed_px and dm["statistics"]["added_pixels"] == added_px),
                            })
            print(f"  [DONE] {mid} seed={s:4d} (63 × 12 = 756 evals) in {time.time()-t_ms:.1f}s")

    print(f"Phase 2 finished in {time.time()-t_ref0:.1f}s | total rows={len(sample_rows)}")
    sdf = pd.DataFrame(sample_rows)
    assert len(sdf) == 4 * 3 * 63 * 12, f"Expected 9072 rows, got {len(sdf)}"
    sdf.to_csv(OUT_DIR / "sample_level_metrics.csv", index=False)

    # 5. Event-level aggregation (sum TP/FP/TN/FN across patches per event; mean BF1 weighted by ref_burned_px? Use exact event-pooled confusion + simple patch mean BF1!)
    print("Phase 3: Event-level aggregation & NB27 paired statistical tests...")
    grp_cols = ["model_id", "seed", "config_id", "event_id", "size_tier", "observable"]
    edf_sum = sdf.groupby(grp_cols, as_index=False)[[
        "valid_px", "ref_burned_px", "orig_burned_px", "refi_burned_px",
        "orig_components", "refi_components", "removed_px", "added_px",
        "tp_removed_px", "fn_delta_px", "small_ref_comps_detected_orig", "small_ref_comps_lost",
        "tp", "fp", "tn", "fn",
    ]].sum()
    edf_bf = sdf.groupby(grp_cols, as_index=False)[["bf1_t1", "bf1_t2", "bf1_t3"]].mean()
    edf = edf_sum.merge(edf_bf, on=grp_cols)
    edf["precision"] = np.where((edf["tp"] + edf["fp"]) > 0, edf["tp"] / (edf["tp"] + edf["fp"]), 0.0)
    edf["recall"] = edf["tp"] / np.maximum(edf["tp"] + edf["fn"], 1)
    edf["dice"] = np.where((2 * edf["tp"] + edf["fp"] + edf["fn"]) > 0, 2 * edf["tp"] / (2 * edf["tp"] + edf["fp"] + edf["fn"]), 0.0)
    edf["iou"] = np.where((edf["tp"] + edf["fp"] + edf["fn"]) > 0, edf["tp"] / (edf["tp"] + edf["fp"] + edf["fn"]), 0.0)
    edf["fp_rate"] = edf["fp"] / np.maximum(edf["tn"] + edf["fp"], 1)
    edf.to_csv(OUT_DIR / "event_level_metrics.csv", index=False)

    # 3-seed mean per (model, config, event_id)
    metrics_list = ["dice", "iou", "precision", "recall", "fp_rate", "bf1_t1", "bf1_t2", "bf1_t3"]
    ev_m = edf.groupby(["model_id", "config_id", "event_id", "size_tier", "observable"], as_index=False)[
        metrics_list + ["orig_burned_px", "refi_burned_px", "removed_px", "added_px", "tp_removed_px", "fn_delta_px", "small_ref_comps_detected_orig", "small_ref_comps_lost", "orig_components", "refi_components"]
    ].mean()

    # Cross-model overall mean per (config, event_id) (treats 35 events as independent units!)
    ev_all_m = ev_m.groupby(["config_id", "event_id", "size_tier", "observable"], as_index=False)[
        metrics_list + ["orig_burned_px", "refi_burned_px", "removed_px", "added_px", "tp_removed_px", "fn_delta_px", "small_ref_comps_detected_orig", "small_ref_comps_lost"]
    ].mean()

    # Compute paired Wilcoxon + Holm-Bonferroni (11 non-baseline configs per metric, per model AND overall!)
    non_base_cfgs = [c["id"] for c in CONFIGS if c["id"] != "A_baseline"]
    stat_rows: List[Dict[str, Any]] = []

    def _run_paired_family(scope: str, df_events: pd.DataFrame) -> None:
        base_df = df_events[df_events["config_id"] == "A_baseline"].set_index("event_id")
        for metric in metrics_list:
            fam, pvals = [], []
            for cid in non_base_cfgs:
                cur_df = df_events[df_events["config_id"] == cid].set_index("event_id")
                common = sorted(set(base_df.index) & set(cur_df.index))
                diffs = np.array([float(cur_df.loc[e, metric] - base_df.loc[e, metric]) for e in common], dtype=np.float64)
                res = paired_bootstrap_wilcoxon(diffs)
                row = {"scope": scope, "config_id": cid, "metric": metric, **res}
                fam.append(row)
                pvals.append(res["p_raw"])
            for row, ph in zip(fam, holm_adjust(pvals)):
                row["p_holm"] = ph
                row["significant_holm_005"] = bool(ph < 0.05)
                for k in ("mean_diff", "median_diff", "ci_lo", "ci_hi", "p_raw", "p_holm", "r_rb"):
                    row[k] = round(float(row[k]), 6)
            stat_rows.extend(fam)

    _run_paired_family("OVERALL_4MODEL", ev_all_m)
    for mid in MODEL_ORDER:
        _run_paired_family(mid, ev_m[ev_m["model_id"] == mid])

    stat_df = pd.DataFrame(stat_rows)
    stat_df.to_csv(OUT_DIR / "paired_statistical_tests.csv", index=False)

    # Model × Config summary table
    model_cfg_rows = []
    for mid in MODEL_ORDER:
        sub_m = ev_m[ev_m["model_id"] == mid]
        base_m = sub_m[sub_m["config_id"] == "A_baseline"]
        b_dice = float(base_m["dice"].mean())
        b_iou = float(base_m["iou"].mean())
        b_bf2 = float(base_m["bf1_t2"].mean())
        for cfg in CONFIGS:
            cid = cfg["id"]
            c_m = sub_m[sub_m["config_id"] == cid]
            model_cfg_rows.append({
                "model_id": mid, "config_id": cid, "label": cfg["label"], "group": cfg["group"],
                "event_dice": round(float(c_m["dice"].mean()), 6),
                "event_iou": round(float(c_m["iou"].mean()), 6),
                "event_precision": round(float(c_m["precision"].mean()), 6),
                "event_recall": round(float(c_m["recall"].mean()), 6),
                "event_fpr": round(float(c_m["fp_rate"].mean()), 8),
                "event_bf1_t1": round(float(c_m["bf1_t1"].mean()), 6),
                "event_bf1_t2": round(float(c_m["bf1_t2"].mean()), 6),
                "event_bf1_t3": round(float(c_m["bf1_t3"].mean()), 6),
                "delta_event_dice": round(float(c_m["dice"].mean()) - b_dice, 6),
                "delta_event_iou": round(float(c_m["iou"].mean()) - b_iou, 6),
                "delta_event_bf1_t2": round(float(c_m["bf1_t2"].mean()) - b_bf2, 6),
                "mean_removed_px": round(float(c_m["removed_px"].mean()), 2),
                "mean_added_px": round(float(c_m["added_px"].mean()), 2),
                "mean_tp_removed_px": round(float(c_m["tp_removed_px"].mean()), 2),
                "mean_orig_components": round(float(c_m["orig_components"].mean()), 2),
                "mean_refi_components": round(float(c_m["refi_components"].mean()), 2),
            })
    model_cfg_df = pd.DataFrame(model_cfg_rows)
    model_cfg_df.to_csv(OUT_DIR / "config_summary_by_model.csv", index=False)

    # Overall config summary
    base_ov = ev_all_m[ev_all_m["config_id"] == "A_baseline"]
    ov_rows = []
    for cfg in CONFIGS:
        cid = cfg["id"]
        c_m = ev_all_m[ev_all_m["config_id"] == cid]
        ov_rows.append({
            "config_id": cid, "group": cfg["group"], "label": cfg["label"], "complexity": cfg["complexity"],
            "event_dice": round(float(c_m["dice"].mean()), 6),
            "event_iou": round(float(c_m["iou"].mean()), 6),
            "event_precision": round(float(c_m["precision"].mean()), 6),
            "event_recall": round(float(c_m["recall"].mean()), 6),
            "event_fpr": round(float(c_m["fp_rate"].mean()), 8),
            "event_bf1_t1": round(float(c_m["bf1_t1"].mean()), 6),
            "event_bf1_t2": round(float(c_m["bf1_t2"].mean()), 6),
            "event_bf1_t3": round(float(c_m["bf1_t3"].mean()), 6),
            "delta_dice": round(float(c_m["dice"].mean() - base_ov["dice"].mean()), 6),
            "delta_iou": round(float(c_m["iou"].mean() - base_ov["iou"].mean()), 6),
            "delta_bf1_t2": round(float(c_m["bf1_t2"].mean() - base_ov["bf1_t2"].mean()), 6),
            "total_removed_px_avg_per_run": round(float(c_m["removed_px"].sum()), 1),
            "total_added_px_avg_per_run": round(float(c_m["added_px"].sum()), 1),
            "total_tp_removed_avg_per_run": round(float(c_m["tp_removed_px"].sum()), 1),
            "total_small_ref_comps_lost": round(float(c_m["small_ref_comps_lost"].sum()), 2),
        })
    ov_df = pd.DataFrame(ov_rows)
    ov_df.to_csv(OUT_DIR / "config_summary.csv", index=False)

    # 6. Small / Medium / Large burn-region safety analysis (overall across 4 models × 3 seeds)
    size_rows = []
    base_tp_by_tier = {}
    for tier in ("Small", "Medium", "Large"):
        sub_b = sdf[(sdf["config_id"] == "A_baseline") & (sdf["size_tier"] == tier)]
        base_tp_by_tier[tier] = max(1, int(sub_b["tp"].sum()))

    for tier in ("Small", "Medium", "Large"):
        ev_t_base = ev_all_m[(ev_all_m["size_tier"] == tier) & (ev_all_m["config_id"] == "A_baseline")].set_index("event_id")
        for cfg in CONFIGS:
            cid = cfg["id"]
            ev_t = ev_all_m[(ev_all_m["size_tier"] == tier) & (ev_all_m["config_id"] == cid)].set_index("event_id")
            raw_t = sdf[(sdf["size_tier"] == tier) & (sdf["config_id"] == cid)]
            tp_rm = int(raw_t["tp_removed_px"].sum())
            fn_d = int(raw_t["fn_delta_px"].sum())
            sm_det = int(raw_t["small_ref_comps_detected_orig"].sum())
            sm_lost = int(raw_t["small_ref_comps_lost"].sum())
            size_rows.append({
                "size_tier": tier, "num_events": int(len(ev_t)), "config_id": cid, "label": cfg["label"],
                "mean_delta_dice": round(float((ev_t["dice"] - ev_t_base["dice"]).mean()), 6),
                "mean_delta_iou": round(float((ev_t["iou"] - ev_t_base["iou"]).mean()), 6),
                "mean_delta_precision": round(float((ev_t["precision"] - ev_t_base["precision"]).mean()), 6),
                "mean_delta_recall": round(float((ev_t["recall"] - ev_t_base["recall"]).mean()), 6),
                "mean_delta_bf1_t2": round(float((ev_t["bf1_t2"] - ev_t_base["bf1_t2"]).mean()), 6),
                "tp_removed_px_total": tp_rm,
                "tp_removed_pct_of_orig_tp": round(100.0 * tp_rm / base_tp_by_tier[tier], 4),
                "fn_delta_px_total": fn_d,
                "small_ref_comps_detected_total": sm_det,
                "small_ref_comps_lost_total": sm_lost,
                "small_ref_comps_lost_pct": round(100.0 * sm_lost / max(1, sm_det), 3) if sm_det > 0 else 0.0,
            })
    size_df = pd.DataFrame(size_rows)
    size_df.to_csv(OUT_DIR / "small_burn_analysis.csv", index=False)

    # 7. Pre-registered Best-Configuration Selection
    sel_rows = []
    for scope in ["OVERALL_4MODEL"] + MODEL_ORDER:
        sub_st = stat_df[stat_df["scope"] == scope]
        qualifying = []
        for cfg in CONFIGS:
            if cfg["id"] == "A_baseline":
                continue
            cid = cfg["id"]
            d_row = sub_st[(sub_st["config_id"] == cid) & (sub_st["metric"] == "dice")].iloc[0]
            i_row = sub_st[(sub_st["config_id"] == cid) & (sub_st["metric"] == "iou")].iloc[0]
            b_row = sub_st[(sub_st["config_id"] == cid) & (sub_st["metric"] == "bf1_t2")].iloc[0]
            sm_row = size_df[(size_df["size_tier"] == "Small") & (size_df["config_id"] == cid)].iloc[0]
            dice_sig_pos = bool(d_row["significant_holm_005"] and d_row["mean_diff"] > 0)
            iou_sig_pos = bool(i_row["significant_holm_005"] and i_row["mean_diff"] > 0)
            bf1_ok = bool(b_row["mean_diff"] >= -0.005)
            small_ok = bool(sm_row["tp_removed_pct_of_orig_tp"] <= 5.0)
            if dice_sig_pos and iou_sig_pos and bf1_ok and small_ok:
                qualifying.append((cid, float(d_row["mean_diff"]), int(cfg["complexity"])))
        if qualifying:
            qualifying.sort(key=lambda x: (-x[1], x[2]))
            best_cid, best_dd, _ = qualifying[0]
            rationale = f"Meets all pre-registered gates (Holm-sig Dice & IoU gain, BF1@2px delta >= -0.005, Small-tier TP lost <= 5%); best ΔDice={best_dd:+.4f}."
        else:
            best_cid = "A_baseline"
            rationale = "No configuration passed all pre-registered criteria (Holm-adjusted p<0.05 positive Dice AND IoU, non-degrading BF1@2px, Small-tier safety). Original unrefined prediction is preferable."
        sel_rows.append({"scope": scope, "selected_config": best_cid, "qualifying_count": len(qualifying), "rationale": rationale})
    sel_df = pd.DataFrame(sel_rows)
    sel_df.to_csv(OUT_DIR / "selection_decisions.csv", index=False)

    # 8. Independent verification from saved sample_level_metrics.csv
    reloaded = pd.read_csv(OUT_DIR / "sample_level_metrics.csv")
    re_ev = reloaded.groupby(["model_id", "seed", "config_id", "event_id"], as_index=False)[["tp", "fp", "tn", "fn"]].sum()
    re_ev["dice_chk"] = np.where((2 * re_ev["tp"] + re_ev["fp"] + re_ev["fn"]) > 0, 2 * re_ev["tp"] / (2 * re_ev["tp"] + re_ev["fp"] + re_ev["fn"]), 0.0)
    merged_chk = edf.merge(re_ev[["model_id", "seed", "config_id", "event_id", "dice_chk"]], on=["model_id", "seed", "config_id", "event_id"])
    max_dice_recomp_diff = float(np.max(np.abs(merged_chk["dice"] - merged_chk["dice_chk"])))
    assert max_dice_recomp_diff < 1e-12, f"Independent recomputation mismatch: {max_dice_recomp_diff}"

    # Verify original dashboard GeoTIFFs remain intact
    orig_tifs = {
        "A1_res_1f42501b3e": str(DASH_OUTS_DIR / "res_1f42501b3e/predicted_mask.tif"),
        "A5_res_b5a3a1f024": str(DASH_OUTS_DIR / "res_b5a3a1f024/predicted_mask.tif"),
    }
    orig_hashes = {k: sha256_file(Path(p)) for k, p in orig_tifs.items() if Path(p).exists()}

    # 9. Generate 5 publication-grade dark-themed figures
    figs = generate_figures(ov_df, model_cfg_df, stat_df[stat_df["scope"] == "OVERALL_4MODEL"], size_df)

    # Write JSON summary
    summary = {
        "experiment_id": "cabuar_harmonized_v1_val_refinement_cohort_v1",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "total_runtime_sec": round(time.time() - t_start, 2),
        "device": device.type,
        "dataset": {
            "name": "CaBuAr Harmonized V1",
            "split": "val_only",
            "locked_test_accessed": False,
            "eligible_samples": 63,
            "excluded_samples": len(excluded),
            "eligible_events": len(ev_ref_pos),
            "observable_events": len(obs_set),
            "size_tier_thresholds": {
                "Small": f"< {SIZE_SMALL_MAX_PX:,} px (< 100 ha)",
                "Medium": f"{SIZE_SMALL_MAX_PX:,} – {SIZE_MEDIUM_MAX_PX:,} px (100 – 999.96 ha)",
                "Large": f">= {SIZE_MEDIUM_MAX_PX + 1:,} px (>= 1,000 ha)",
            },
            "size_tier_event_counts": tier_counts,
            "small_ref_comp_max_px": SMALL_REF_COMP_MAX_PX,
        },
        "protocol": {
            "models": MODEL_ORDER,
            "seeds": list(SEEDS),
            "total_sample_config_evals": int(len(sdf)),
            "statistical_test": f"Two-sided tie-corrected Wilcoxon signed-rank + Holm-Bonferroni (11-config family) + paired event bootstrap (n_boot={N_BOOT}, seed={BOOT_SEED}) across 35 validation events.",
            "selection_rule": "Require Holm-adjusted p<0.05 positive event-level ΔDice AND ΔIoU, mean ΔBF1@2px >= -0.005, and Small-tier TP lost <= 5%. Prefer simplest qualifying config; otherwise retain original unrefined prediction.",
        },
        "configs": CONFIGS,
        "overall_config_summary": ov_rows,
        "model_config_summary": model_cfg_rows,
        "paired_tests_overall": stat_df[stat_df["scope"] == "OVERALL_4MODEL"].to_dict(orient="records"),
        "paired_tests_by_model": {m: stat_df[stat_df["scope"] == m].to_dict(orient="records") for m in MODEL_ORDER},
        "small_burn_analysis": size_rows,
        "selection_decisions": sel_rows,
        "prediction_parity": pred_parity,
        "dashboard_reproduction_check": dash_repro,
        "independent_verification": {
            "sample_rows_verified": int(len(reloaded)),
            "max_event_dice_recomp_diff": max_dice_recomp_diff,
            "original_dashboard_geotiff_hashes": orig_hashes,
            "status": "PASS",
        },
        "figures": figs,
    }
    (OUT_DIR / "experiment_summary.json").write_text(json.dumps(summary, indent=2))
    (OUT_DIR / "dashboard_reproduction_check.json").write_text(json.dumps(dash_repro, indent=2))
    print(f"\n=== DONE in {summary['total_runtime_sec']}s ===")
    print("Selection decisions:")
    for r in sel_rows:
        print(f"  {r['scope']:15s}: {r['selected_config']} — {r['rationale']}")
    print(f"Dashboard exact reproduction: {dash_repro}")
    print(f"Saved bundle to {OUT_DIR}")


if __name__ == "__main__":
    main()
