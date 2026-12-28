"""Unified read-only frozen model inference worker supporting GeoTIFF AND dataset-aware NPZ inputs.

Executed via `wildfire_project/.venv/bin/python backend/app/inference_worker.py <config.json>`.
NEVER modifies any frozen checkpoint, dataset, or normalization file.
NEVER invents CRS/transform/georeferenced exports when spatial metadata is unavailable.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np
import rasterio
from PIL import Image
from rasterio.crs import CRS
from rasterio.transform import Affine
from rasterio.warp import transform_bounds
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from wildfire_v2.evaluation.validation_reporting import (
    compute_average_precision,
    compute_binary_confusion_metrics,
)
from wildfire_v2.models.mtu_net import MTUNet
from wildfire_v2.training.v29_siamese_unet_harmonized_runner import reload_siamese_from_checkpoint
from wildfire_v2.training.v29_wst_mtunet_harmonized_runner import reload_wst_from_checkpoint

CANONICAL_S2_9 = ("B02", "B03", "B04", "B05", "B06", "B07", "B8A", "B11", "B12")


def _select_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def _load_spectral_input(desc: Dict[str, Any], role: str, req_mode: str, allow_fallback: bool):
    path = Path(desc["path"])
    fmt_type = desc.get("format_type", "geotiff")
    det_fmt = desc.get("detected_format")

    if fmt_type == "npz":
        with np.load(path, allow_pickle=False) as z:
            keys = set(z.files)
            if det_fmt in ("floga_s2_paired_patch", "similipal_s2_paired_patch"):
                arr = z["pre"] if role == "pre_fire" else z["post"]
                vm = z["valid_mask"].astype(bool)
                bnames = [
                    {"B2": "B02", "B3": "B03", "B4": "B04", "B5": "B05", "B6": "B06", "B7": "B07"}.get(str(b).upper(), str(b).upper())
                    for b in z["band_names"].tolist()
                ]
                idxs = [bnames.index(b) for b in CANONICAL_S2_9]
                arr = arr[idxs].astype(np.float32)
                if det_fmt == "floga_s2_paired_patch" and req_mode in ("auto_from_metadata", "floga_legacy_float_minus_0100"):
                    arr = arr - 0.1000
                    refl_note = f"{det_fmt}_minus_0.1000_pb0500_offset"
                else:
                    refl_note = f"{det_fmt}_float_as_stored"
                valid = vm & np.all(np.isfinite(arr), axis=0)
                map_note = f"npz:{det_fmt}:{role}:matched_by_band_names"
            elif det_fmt == "cabuar_harmonized_v1_single":
                if req_mode in ("s2_uint16_no_offset", "s2_uint16_pb0400_0500_offset", "floga_legacy_float_minus_0100"):
                    raise ValueError("Refusing double correction on cabuar_harmonized_v1_single.")
                arr = z["image"].astype(np.float32)
                vm = z["valid_mask"].astype(bool)
                valid = vm & np.all(np.isfinite(arr), axis=0)
                refl_note = "cabuar_harmonized_v1_float32_already_harmonized"
                map_note = "npz:cabuar_harmonized_v1:canonical_9"
            elif det_fmt == "cabuar_raw_uint16_single":
                raw = z["image"]
                vm = z["valid_mask"].astype(bool)
                bl = str(desc.get("pre_baseline" if role == "pre_fire" else "post_baseline") or "").upper()
                apply_off = (req_mode == "s2_uint16_pb0400_0500_offset") or (req_mode == "auto_from_metadata" and bl >= "N0400")
                raw_f = raw.astype(np.float64)
                arr = ((raw_f - 1000.0) / 10000.0).astype(np.float32) if apply_off else (raw_f / 10000.0).astype(np.float32)
                valid = vm & np.all(np.isfinite(arr), axis=0) & (~np.all(raw == 0, axis=0)) & (~np.any(raw == 65535, axis=0))
                refl_note = f"cabuar_raw_uint16_offset={'-1000' if apply_off else '0'}(bl={bl or 'unknown'})"
                map_note = "npz:cabuar_raw_uint16:canonical_9"
            else:
                raise ValueError(f"Unsupported NPZ spectral format: {det_fmt} (keys={sorted(keys)})")

        crs = CRS.from_user_input(desc["crs"]) if (desc.get("georef_recovered") and desc.get("crs")) else None
        tf_list = desc.get("transform")
        tf = Affine(tf_list[0], tf_list[1], tf_list[2], tf_list[3], tf_list[4], tf_list[5]) if (crs and tf_list and len(tf_list) == 6) else None
        res = (abs(float(tf.a)), abs(float(tf.e))) if tf else None
        bounds = None
        if tf:
            h, w = arr.shape[1], arr.shape[2]
            x1, y1 = tf * (0, 0)
            x2, y2 = tf * (w, h)
            bounds = (min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2))
        prof = {"driver": "GTiff", "height": arr.shape[1], "width": arr.shape[2], "crs": crs, "transform": tf} if (crs and tf) else None
        return arr, valid, prof, crs, tf, bounds, res, map_note, refl_note

    # GeoTIFF path (normalizes B2->B02..B7->B07 aliases used by GEE/Similipal exports)
    alias = {"B2": "B02", "B3": "B03", "B4": "B04", "B5": "B05", "B6": "B06", "B7": "B07", "B8": "B08"}
    with rasterio.open(path) as src:
        dnames = [alias.get(str(d).upper().strip(), str(d).upper().strip()) if d else "" for d in src.descriptions]
        if all(b in dnames for b in CANONICAL_S2_9):
            idxs = [dnames.index(b) + 1 for b in CANONICAL_S2_9]
            map_note = "geotiff:matched_by_header_name"
        elif src.count == 9 and allow_fallback:
            idxs = list(range(1, 10))
            map_note = "geotiff:positional_9band_fallback"
        else:
            raise ValueError(f"Cannot map canonical 9 S2 bands from {path.name} (count={src.count}, desc={src.descriptions}).")
        raw = src.read(idxs)
        nd = src.nodata
        prof = src.profile.copy()
        crs = src.crs
        tf = src.transform
        bounds = (float(src.bounds.left), float(src.bounds.bottom), float(src.bounds.right), float(src.bounds.top))
        res = (abs(float(src.res[0])), abs(float(src.res[1])))

    raw_f = raw.astype(np.float64)
    invalid = ~np.all(np.isfinite(raw_f), axis=0)
    if nd is not None and np.isfinite(nd):
        invalid |= np.any(raw == nd, axis=0)
    eff_mode = req_mode
    if eff_mode == "auto_from_metadata":
        eff_mode = "float_reflectance" if np.issubdtype(raw.dtype, np.floating) else "s2_uint16_no_offset"
    if eff_mode == "s2_uint16_pb0400_0500_offset":
        if np.issubdtype(raw.dtype, np.floating):
            raise ValueError("Refusing N0400/N0500 offset on float raster.")
        invalid |= np.all(raw == 0, axis=0) | np.any(raw == 65535, axis=0)
        arr = ((raw_f - 1000.0) / 10000.0).astype(np.float32)
        refl_note = "geotiff_uint16_pb0400_0500_minus_1000"
    elif eff_mode == "s2_uint16_no_offset":
        if np.issubdtype(raw.dtype, np.floating):
            raise ValueError("Refusing uint16 scale on float raster.")
        invalid |= np.all(raw == 0, axis=0) | np.any(raw == 65535, axis=0)
        arr = (raw_f / 10000.0).astype(np.float32)
        refl_note = "geotiff_uint16_div_10000"
    else:
        arr = raw.astype(np.float32)
        refl_note = "geotiff_float_reflectance"
    return arr, ~invalid, prof, crs, tf, bounds, res, map_note, refl_note


def _load_reference_mask(desc: Dict[str, Any]) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    path = Path(desc["path"])
    if desc.get("format_type") == "npz":
        with np.load(path, allow_pickle=False) as z:
            key = "label" if "label" in z.files else "mask"
            arr = z[key]
            vm = z["valid_mask"].astype(bool) if "valid_mask" in z.files else None
            return arr, vm
    with rasterio.open(path) as sr:
        return sr.read(1), None


def _write_geotiff(path: Path, arr: np.ndarray, prof: dict, dtype: str, nodata) -> None:
    p = prof.copy()
    p.update({"count": 1, "dtype": dtype, "nodata": nodata, "compress": "lzw"})
    with rasterio.open(path, "w", **p) as dst:
        dst.write(arr.astype(dtype), 1)


def _save_rgba_overlay(arr_2d: np.ndarray, valid: np.ndarray, out_png: Path, mode: str, crs, bounds) -> Optional[list]:
    h, w = arr_2d.shape
    scale = min(1.0, 1024.0 / max(h, w, 1))
    oh, ow = max(1, int(round(h * scale))), max(1, int(round(w * scale)))
    im_v = np.array(Image.fromarray(arr_2d.astype(np.float32)).resize((ow, oh), Image.NEAREST))
    im_m = np.array(Image.fromarray((valid.astype(np.uint8) * 255)).resize((ow, oh), Image.NEAREST)) > 127
    rgba = np.zeros((oh, ow, 4), dtype=np.uint8)
    if mode == "mask":
        rgba[(im_v == 1) & im_m] = [255, 86, 26, 225]
    elif mode == "ref":
        rgba[(im_v == 1) & im_m] = [54, 181, 201, 210]
    elif mode == "confidence":
        p = np.clip(im_v, 0.0, 1.0)
        show = im_m & (p >= 0.15)
        rgba[show, 0] = np.clip(180 + 75 * p[show], 0, 255).astype(np.uint8)
        rgba[show, 1] = np.clip(190 * (1.0 - 0.65 * p[show]), 0, 255).astype(np.uint8)
        rgba[show, 2] = np.clip(40 * (1.0 - p[show]), 0, 255).astype(np.uint8)
        rgba[show, 3] = np.clip(40 + 195 * p[show], 0, 255).astype(np.uint8)
    Image.fromarray(rgba, mode="RGBA").save(out_png, format="PNG")
    if crs and bounds:
        minx, miny, maxx, maxy = transform_bounds(crs, "EPSG:4326", *bounds, densify_pts=21)
        return [[float(minx), float(maxy)], [float(maxx), float(maxy)], [float(maxx), float(miny)], [float(minx), float(miny)]]
    return None


def _pad_to(arr: np.ndarray, size: int = 512, fill: float = 0.0) -> np.ndarray:
    if arr.ndim == 2:
        h, w = arr.shape
        out = np.full((size, size), fill, dtype=arr.dtype)
        out[:h, :w] = arr
        return out
    c, h, w = arr.shape
    out = np.full((c, size, size), fill, dtype=arr.dtype)
    out[:, :h, :w] = arr
    return out


def main() -> None:
    cfg = json.loads(Path(sys.argv[1]).read_text())
    t0 = time.time()
    out_dir = Path(cfg["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    device = _select_device()
    model_id = cfg["model_id"]
    spec_stats = json.loads(Path(cfg["spec_norm_path"]).read_text())["cabuar_s2_l2a_9band"]
    spec_mean = np.asarray(spec_stats["mean"], dtype=np.float32)
    spec_std = np.asarray(spec_stats["std"], dtype=np.float32)

    pre_r, pre_v, prof, crs, tf, bounds, res, map_pre, refl_pre = _load_spectral_input(
        cfg["pre_fire"], "pre_fire", cfg["reflectance_mode"], bool(cfg.get("allow_band_order_fallback", False))
    )
    post_r, post_v, _, crs2, _, _, _, map_post, refl_post = _load_spectral_input(
        cfg["post_fire"], "post_fire", cfg["reflectance_mode"], bool(cfg.get("allow_band_order_fallback", False))
    )
    if pre_r.shape != post_r.shape:
        raise ValueError(f"Pre-fire shape {pre_r.shape} != post-fire shape {post_r.shape}.")
    if crs and crs2 and crs != crs2:
        raise ValueError(f"Pre-fire CRS {crs} != post-fire CRS {crs2}.")

    valid = pre_v & post_v
    h_full, w_full = int(pre_r.shape[1]), int(pre_r.shape[2])
    is_georef = bool(prof is not None and crs is not None and tf is not None and bounds is not None)

    ter_z = hyb_arr = wvm_arr = None
    if model_id == "wst_mtunet":
        ter_stats = json.loads(Path(cfg["ter_norm_path"]).read_text())["cabuar_terrain_5band_land_only"]
        t_mean = np.asarray(ter_stats["mean"], dtype=np.float32)
        t_std = np.asarray(ter_stats["std"], dtype=np.float32)
        with rasterio.open(cfg["terrain_path"]) as st:
            t_raw = st.read().astype(np.float32)
        if t_raw.shape != (5, h_full, w_full):
            raise ValueError(f"Terrain shape {t_raw.shape} must equal (5, {h_full}, {w_full}).")
        t_val = np.all(np.isfinite(t_raw), axis=0) & np.all(t_raw > -9000.0, axis=0)
        ter_z = np.zeros_like(t_raw, dtype=np.float32)
        for ch in (0, 1, 4):
            ter_z[ch] = np.where(t_val, (t_raw[ch] - t_mean[ch]) / t_std[ch], 0.0)
        for ch in (2, 3):
            ter_z[ch] = np.where(t_val, np.clip(t_raw[ch], -1.0, 1.0), 0.0)
        with rasterio.open(cfg["hybas_path"]) as sh:
            hyb_arr = sh.read(1).astype(np.int64)
        if hyb_arr.shape != (h_full, w_full):
            raise ValueError(f"HydroBASINS shape {hyb_arr.shape} must equal ({h_full}, {w_full}).")
        if cfg.get("watershed_valid_path"):
            with rasterio.open(cfg["watershed_valid_path"]) as sw:
                wvm_arr = (sw.read(1) > 0).astype(np.uint8)
        else:
            wvm_arr = (hyb_arr > 0).astype(np.uint8)

    pre_z = (pre_r - spec_mean[:, None, None]) / spec_std[:, None, None]
    post_z = (post_r - spec_mean[:, None, None]) / spec_std[:, None, None]
    pre_z[:, ~valid] = 0.0
    post_z[:, ~valid] = 0.0

    ck = torch.load(Path(cfg["checkpoint_path"]), map_location="cpu", weights_only=False)
    threshold = float(cfg["threshold_override"]) if cfg.get("threshold_override") is not None else float(ck["selected_threshold"])
    if model_id == "mtu_net":
        mc = ck["model_config"]
        model = MTUNet(
            dataset_mode=str(mc["dataset_mode"]), base_filters=int(mc["base_filters"]), norm=str(mc["norm"]),
            bottleneck_dropout=float(mc["bottleneck_dropout"]), enable_scar_age=bool(mc["enable_scar_age"]), decoder_mode=str(mc["decoder_mode"]),
        ).to(device)
        model.load_state_dict(ck["model_state_dict"])
    elif model_id == "siamese_unet":
        model = reload_siamese_from_checkpoint(ck, device)
    else:
        model = reload_wst_from_checkpoint(ck, device)
    model.eval()

    tile_size = 512
    stride = int(cfg.get("tile_stride") or tile_size)
    if stride <= 0 or stride > tile_size:
        stride = tile_size
    if stride < tile_size:
        # Smooth 2D cosine/Hann weight window to eliminate tile-boundary seams
        w1 = np.hanning(tile_size).astype(np.float32)
        w1 = np.clip(w1, 0.05, 1.0)
        win_w = np.outer(w1, w1)
        acc = np.zeros((h_full, w_full), dtype=np.float32)
        wt = np.zeros((h_full, w_full), dtype=np.float32)
        ys = sorted(set(list(range(0, max(1, h_full - tile_size + 1), stride)) + [max(0, h_full - tile_size)]))
        xs = sorted(set(list(range(0, max(1, w_full - tile_size + 1), stride)) + [max(0, w_full - tile_size)]))
        with torch.no_grad():
            for y0 in ys:
                for x0 in xs:
                    th, tw = min(tile_size, h_full - y0), min(tile_size, w_full - x0)
                    sl = (slice(y0, y0 + th), slice(x0, x0 + tw))
                    if not valid[sl].any():
                        continue
                    xp = torch.from_numpy(_pad_to(pre_z[:, sl[0], sl[1]], tile_size, 0.0)[None]).to(device)
                    xq = torch.from_numpy(_pad_to(post_z[:, sl[0], sl[1]], tile_size, 0.0)[None]).to(device)
                    if model_id == "mtu_net":
                        out = model(torch.cat([xp, xq], dim=1))
                    elif model_id == "siamese_unet":
                        out = model(xp, xq)
                    else:
                        xt = torch.from_numpy(_pad_to(ter_z[:, sl[0], sl[1]], tile_size, 0.0)[None]).to(device)
                        wi = torch.from_numpy(_pad_to(hyb_arr[sl[0], sl[1]], tile_size, 0)[None]).to(device)
                        wv = torch.from_numpy(_pad_to(wvm_arr[sl[0], sl[1]], tile_size, 0)[None]).to(device)
                        out = model(xp, xq, xt, wi, wv)
                    pr_tile = out["burn_probs"].detach().cpu().numpy()[0, 0, :th, :tw]
                    lw = win_w[:th, :tw] * valid[sl].astype(np.float32)
                    acc[sl] += pr_tile * lw
                    wt[sl] += lw
        prob_full = np.where((wt > 0) & valid, acc / np.maximum(wt, 1e-8), np.nan).astype(np.float32)
    else:
        prob_full = np.full((h_full, w_full), np.nan, dtype=np.float32)
        with torch.no_grad():
            for y0 in range(0, h_full, tile_size):
                for x0 in range(0, w_full, tile_size):
                    th, tw = min(tile_size, h_full - y0), min(tile_size, w_full - x0)
                    sl = (slice(y0, y0 + th), slice(x0, x0 + tw))
                    if not valid[sl].any():
                        continue
                    xp = torch.from_numpy(_pad_to(pre_z[:, sl[0], sl[1]], tile_size, 0.0)[None]).to(device)
                    xq = torch.from_numpy(_pad_to(post_z[:, sl[0], sl[1]], tile_size, 0.0)[None]).to(device)
                    if model_id == "mtu_net":
                        out = model(torch.cat([xp, xq], dim=1))
                    elif model_id == "siamese_unet":
                        out = model(xp, xq)
                    else:
                        xt = torch.from_numpy(_pad_to(ter_z[:, sl[0], sl[1]], tile_size, 0.0)[None]).to(device)
                        wi = torch.from_numpy(_pad_to(hyb_arr[sl[0], sl[1]], tile_size, 0)[None]).to(device)
                        wv = torch.from_numpy(_pad_to(wvm_arr[sl[0], sl[1]], tile_size, 0)[None]).to(device)
                        out = model(xp, xq, xt, wi, wv)
                    prob_full[sl] = np.where(valid[sl], out["burn_probs"].detach().cpu().numpy()[0, 0, :th, :tw], np.nan)

    pred_mask = np.full((h_full, w_full), 255, dtype=np.uint8)
    pred_mask[valid] = (prob_full[valid] >= threshold).astype(np.uint8)

    mask_tif = prob_tif = None
    if is_georef and prof is not None:
        mask_tif = out_dir / "predicted_mask.tif"
        prob_tif = out_dir / "probability_map.tif"
        _write_geotiff(mask_tif, pred_mask, prof, "uint8", 255)
        _write_geotiff(prob_tif, np.where(valid, prob_full, np.nan), prof, "float32", np.nan)

    mask_png = out_dir / "predicted_mask_overlay.png"
    conf_png = out_dir / "confidence_overlay.png"
    corners = _save_rgba_overlay(pred_mask, valid, mask_png, "mask", crs if is_georef else None, bounds if is_georef else None)
    _save_rgba_overlay(np.where(valid, prob_full, 0.0), valid, conf_png, "confidence", crs if is_georef else None, bounds if is_georef else None)

    valid_px = int(valid.sum())
    burned_px = int((pred_mask == 1).sum())
    burned_pct = round(burned_px / valid_px * 100.0, 4) if valid_px > 0 else 0.0
    burned_ha = None
    if is_georef and crs and res:
        if crs.is_projected:
            burned_ha = round(burned_px * abs(res[0] * res[1]) / 10_000.0, 3)
        else:
            mid_lat = 0.5 * (bounds[1] + bounds[3])
            m_lat = 111132.92 - 559.82 * np.cos(2 * np.radians(mid_lat))
            m_lon = 111412.84 * np.cos(np.radians(mid_lat))
            burned_ha = round(burned_px * abs(res[0] * m_lon * res[1] * m_lat) / 10_000.0, 3)

    metrics = None
    ref_png_path = None
    if cfg.get("reference_mask"):
        ref, ref_vm = _load_reference_mask(cfg["reference_mask"])
        if ref.shape == (h_full, w_full):
            rv = valid & (ref != 255) & (ref != 2)
            if ref_vm is not None:
                rv &= ref_vm
            yt = (ref[rv] == 1).astype(np.uint8)
            pt = prob_full[rv]
            if yt.size > 0:
                cm = compute_binary_confusion_metrics(yt, pt, threshold=threshold)
                ap = compute_average_precision(yt, pt) if (0 < int(yt.sum()) < int(yt.size)) else None
                _r6 = lambda v: round(float(v), 6) if v is not None else None
                metrics = {
                    "precision": _r6(cm["precision"]),
                    "recall": _r6(cm["recall"]),
                    "dice_f1": _r6(cm["dice"]),
                    "iou": _r6(cm["iou"]),
                    "fp_rate": _r6(cm["fp_rate"]),
                    "pr_auc": _r6(ap),
                    "tp": int(cm["tp"]), "fp": int(cm["fp"]), "tn": int(cm["tn"]), "fn": int(cm["fn"]),
                    "evaluated_pixels": int(yt.size), "reference_burned_pixels": int(yt.sum()),
                }
                ref_png_path = out_dir / "reference_mask_overlay.png"
                _save_rgba_overlay((ref == 1).astype(np.uint8), rv, ref_png_path, "ref", crs if is_georef else None, bounds if is_georef else None)

    Path(cfg["summary_json_path"]).write_text(json.dumps({
        "device": device.type,
        "duration_sec": round(time.time() - t0, 2),
        "threshold_used": threshold,
        "georeferenced": is_georef,
        "band_mapping_pre": map_pre,
        "band_mapping_post": map_post,
        "reflectance_applied": f"pre={refl_pre}; post={refl_post}",
        "valid_pixels": valid_px,
        "burned_pixels": burned_px,
        "burned_pct_of_valid": burned_pct,
        "burned_area_ha": burned_ha,
        "corners_wgs84": corners,
        "has_reference_mask": metrics is not None,
        "metrics": metrics,
        "files": {
            "predicted_mask_tif": str(mask_tif) if mask_tif else None,
            "probability_map_tif": str(prob_tif) if prob_tif else None,
            "predicted_mask_png": str(mask_png),
            "confidence_png": str(conf_png),
            "reference_mask_png": str(ref_png_path) if ref_png_path else None,
        },
    }, indent=2))


if __name__ == "__main__":
    main()
