from __future__ import annotations

import json
import subprocess
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional

from .config import (
    CANONICAL_S2_9,
    OUTPUTS_DIR,
    RESEARCH_PYTHON,
    SPEC_NORM_PATH,
    TER_NORM_PATH,
    WORKER_SCRIPT,
)
from .db import get_conn, get_upload, touch_project, update_job, utc_now
from .geo_utils import polygonize_mask_to_wgs84_geojson
from .model_registry import MODEL_REGISTRY
from .schemas import CompatibilityRequest, InferenceRequest

INCOMPATIBLE_NPZ_REASONS = {
    "burn2scar_single_patch": "burn2scar is post-fire-only L1C TOA with scar-age labels; incompatible with paired pre/post L2A CaBuAr-trained checkpoints.",
    "similipal_landsat_paired_patch": "Landsat 6-band (SR_B2..SR_B7) patch is incompatible with 9-band Sentinel-2 L2A PyroTerra models.",
    "similipal_modis_paired_scene": "MODIS 7-band 500m scene is incompatible with 9-band Sentinel-2 L2A PyroTerra models.",
    "similipal_terrain_ancillary": "Ancillary terrain NPZ is not satellite imagery (and lacks 5th TPI channel + HydroBASINS L12 IDs).",
    "model_prediction_archive": "Stored prediction archive cannot be used as satellite model input.",
}

PAIRED_NPZ_FORMATS = {"floga_s2_paired_patch", "similipal_s2_paired_patch"}


def _check_spectral_upload(
    label: str,
    upload: Optional[Dict[str, Any]],
    issues: List[str],
    warnings: List[str],
    allow_fallback: bool = False,
) -> None:
    if upload is None:
        issues.append(f"Missing required {label} upload (.tif/.tiff or compatible .npz).")
        return
    meta = upload["metadata"]
    fmt = meta.get("detected_format")
    if fmt in INCOMPATIBLE_NPZ_REASONS:
        issues.append(f"{label} ({upload['original_filename']}): {INCOMPATIBLE_NPZ_REASONS[fmt]}")
        return
    if fmt == "cabuar_binary_mask":
        issues.append(f"{label} ({upload['original_filename']}) is a binary mask NPZ, not spectral imagery.")
        return

    is_npz = meta.get("format_type") == "npz"
    if (not is_npz) and (not upload["is_georeferenced"]):
        issues.append(f"{label} ({upload['original_filename']}) is NOT georeferenced (missing CRS or transform).")
    elif is_npz and (not meta.get("georef_recovered")):
        warnings.append(
            f"{label} ({upload['original_filename']}) has no recovered affine transform; inference can run on array pixels, "
            "but map overlay & georeferenced GeoTIFF export will be disabled."
        )

    if fmt == "floga_s2_paired_patch":
        warnings.append(
            f"{label} is a legacy unharmonized Phase 5B FLOGA S2 NPZ (retains PB N0500 +0.1000 ρ offset). "
            "With reflectance_mode='auto_from_metadata' or 'floga_legacy_float_minus_0100', -0.1000 ρ will be applied automatically."
        )
    if fmt == "similipal_s2_paired_patch":
        warnings.append(f"{label} is an unlabeled Similipal inference-only S2 patch (no validation metrics available).")

    count = int(meta.get("band_count") or 0)
    names = [str(b).upper() if b else "" for b in (meta.get("band_names") or [])]
    has_all_9 = all(b in names for b in CANONICAL_S2_9)
    if not has_all_9:
        if count == 9 and allow_fallback:
            warnings.append(f"{label} uses positional 9-band fallback; confirm order {','.join(CANONICAL_S2_9)}.")
        elif count == 9:
            issues.append(f"{label} has 9 bands without canonical names ({','.join(CANONICAL_S2_9)}). Enable positional band-order confirmation only if verified.")
        else:
            issues.append(f"{label} has {count} bands; expected 9 canonical Sentinel-2 L2A bands ({','.join(CANONICAL_S2_9)}).")


def evaluate_compatibility(req: CompatibilityRequest, allow_fallback: bool = False) -> Dict[str, Any]:
    spec = MODEL_REGISTRY[req.model_id]
    issues: List[str] = []
    warnings: List[str] = []

    if not RESEARCH_PYTHON.exists():
        issues.append(f"Frozen PyTorch runtime not found at {RESEARCH_PYTHON}.")
    ck = spec["checkpoints"][int(req.seed)]
    if not ck["path"].exists():
        issues.append(f"Frozen checkpoint missing: {ck['path'].name}")
    if not SPEC_NORM_PATH.exists():
        issues.append("Frozen CaBuAr spectral normalization config missing.")

    pre_u = get_upload(req.pre_fire_upload_id) if req.pre_fire_upload_id else None
    post_u = get_upload(req.post_fire_upload_id) if req.post_fire_upload_id else None
    # Allow selecting a single paired NPZ for pre_fire and leaving post_fire blank (or selecting same file)
    if pre_u and (post_u is None) and pre_u["metadata"].get("detected_format") in PAIRED_NPZ_FORMATS:
        post_u = pre_u

    ter_u = get_upload(req.terrain_upload_id) if req.terrain_upload_id else None
    hyb_u = get_upload(req.hybas_upload_id) if req.hybas_upload_id else None
    ref_u = get_upload(req.reference_mask_upload_id) if req.reference_mask_upload_id else None

    _check_spectral_upload("pre_fire", pre_u, issues, warnings, allow_fallback=allow_fallback)
    _check_spectral_upload("post_fire", post_u, issues, warnings, allow_fallback=allow_fallback)

    if pre_u and post_u and pre_u["id"] != post_u["id"]:
        pm, qm = pre_u["metadata"], post_u["metadata"]
        if pm.get("crs") and qm.get("crs") and pm.get("crs") != qm.get("crs"):
            issues.append(f"Pre-fire CRS ({pm.get('crs')}) does not match post-fire CRS ({qm.get('crs')}).")
        if (pm.get("width"), pm.get("height")) != (qm.get("width"), qm.get("height")):
            issues.append(f"Pre-fire dimensions ({pm.get('width')}x{pm.get('height')}) differ from post-fire ({qm.get('width')}x{qm.get('height')}).")

    # Guard against double-correction on already harmonized CaBuAr NPZ
    if pre_u and pre_u["metadata"].get("detected_format") == "cabuar_harmonized_v1_single":
        if req.reflectance_mode in ("s2_uint16_no_offset", "s2_uint16_pb0400_0500_offset", "floga_legacy_float_minus_0100"):
            issues.append(f"Refusing double correction: pre_fire is already harmonized float32 CaBuAr v1 reflectance. Use reflectance_mode='auto_from_metadata' or 'float_reflectance'.")
    elif pre_u and req.reflectance_mode in ("s2_uint16_no_offset", "s2_uint16_pb0400_0500_offset"):
        if "float" in str(pre_u["metadata"].get("dtype", "")).lower():
            issues.append(f"reflectance_mode='{req.reflectance_mode}' expects integer DN, but pre-fire dtype is {pre_u['metadata'].get('dtype')}.")

    if spec["requires_terrain"]:
        if not TER_NORM_PATH.exists():
            issues.append("Frozen terrain normalization stats missing.")
        if ter_u is None:
            issues.append("WST-MTUNet requires a 5-channel terrain GeoTIFF (elevation, slope, aspect_sin, aspect_cos, relative_elevation).")
        elif ter_u["metadata"].get("detected_format") == "similipal_terrain_ancillary":
            issues.append("Similipal terrain NPZ only has 4/5 channels (missing relative_elevation TPI) and no HydroBASINS L12 IDs.")
        elif int(ter_u["metadata"].get("band_count") or 0) != 5:
            issues.append(f"Terrain input has {ter_u['metadata'].get('band_count')} bands; WST-MTUNet requires exactly 5.")
    if spec["requires_watershed"]:
        if hyb_u is None:
            issues.append("WST-MTUNet requires a HydroBASINS L12 integer watershed GeoTIFF.")

    if ref_u is not None and pre_u is not None:
        rm, pm = ref_u["metadata"], pre_u["metadata"]
        if (rm.get("width"), rm.get("height")) != (pm.get("width"), pm.get("height")):
            warnings.append("Reference mask dimensions differ from pre-fire image; evaluation metrics will be skipped.")

    return {
        "compatible": len(issues) == 0,
        "model_id": req.model_id,
        "model_name": spec["name"],
        "seed": int(req.seed),
        "locked_threshold": ck["locked_threshold"],
        "issues": issues,
        "warnings": warnings,
    }


def _upload_descriptor(u: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    if not u:
        return None
    m = u["metadata"]
    return {
        "path": u["stored_path"],
        "format_type": m.get("format_type", "geotiff"),
        "detected_format": m.get("detected_format"),
        "crs": m.get("crs"),
        "transform": m.get("transform"),
        "resolution": m.get("resolution"),
        "bounds_native": m.get("bounds_native"),
        "bounds_wgs84": m.get("bounds_wgs84"),
        "corners_wgs84": m.get("corners_wgs84"),
        "georef_recovered": bool(m.get("georef_recovered", u["is_georeferenced"])),
        "pre_baseline": m.get("pre_baseline"),
        "post_baseline": m.get("post_baseline"),
    }


def _run_inference_job(job_id: str, project_id: str, req: InferenceRequest) -> None:
    t0 = time.time()
    update_job(job_id, status="running", progress=10, message="Validating inputs & frozen checkpoint...", started_utc=utc_now())
    try:
        compat = evaluate_compatibility(req, allow_fallback=req.allow_band_order_fallback)
        if not compat["compatible"]:
            raise RuntimeError("Incompatible inputs: " + " | ".join(compat["issues"]))

        spec = MODEL_REGISTRY[req.model_id]
        ck = spec["checkpoints"][int(req.seed)]
        result_id = f"res_{uuid.uuid4().hex[:10]}"
        out_dir = OUTPUTS_DIR / result_id
        out_dir.mkdir(parents=True, exist_ok=True)
        cfg_path = out_dir / "worker_config.json"
        summary_path = out_dir / "worker_summary.json"

        pre_u = get_upload(req.pre_fire_upload_id) if req.pre_fire_upload_id else None
        post_u = get_upload(req.post_fire_upload_id) if req.post_fire_upload_id else None
        if pre_u and (post_u is None) and pre_u["metadata"].get("detected_format") in PAIRED_NPZ_FORMATS:
            post_u = pre_u
        ter_u = get_upload(req.terrain_upload_id) if req.terrain_upload_id else None
        hyb_u = get_upload(req.hybas_upload_id) if req.hybas_upload_id else None
        wvm_u = get_upload(req.watershed_valid_upload_id) if req.watershed_valid_upload_id else None
        ref_u = get_upload(req.reference_mask_upload_id) if req.reference_mask_upload_id else None
        # Allow paired FLOGA NPZ to provide embedded reference mask if none selected separately
        if ref_u is None and pre_u and pre_u["metadata"].get("detected_format") == "floga_s2_paired_patch":
            ref_u = pre_u

        worker_cfg = {
            "model_id": req.model_id,
            "checkpoint_path": str(ck["path"]),
            "spec_norm_path": str(SPEC_NORM_PATH),
            "ter_norm_path": str(TER_NORM_PATH),
            "pre_fire": _upload_descriptor(pre_u),
            "post_fire": _upload_descriptor(post_u),
            "terrain_path": ter_u["stored_path"] if ter_u else None,
            "hybas_path": hyb_u["stored_path"] if hyb_u else None,
            "watershed_valid_path": wvm_u["stored_path"] if wvm_u else None,
            "reference_mask": _upload_descriptor(ref_u),
            "reflectance_mode": req.reflectance_mode,
            "allow_band_order_fallback": req.allow_band_order_fallback,
            "threshold_override": req.threshold_override,
            "output_dir": str(out_dir),
            "summary_json_path": str(summary_path),
        }
        cfg_path.write_text(json.dumps(worker_cfg, indent=2))

        update_job(job_id, progress=35, message=f"Running frozen {spec['name']} (seed {req.seed}) inference...")
        proc = subprocess.run(
            [str(RESEARCH_PYTHON), str(WORKER_SCRIPT), str(cfg_path)],
            capture_output=True,
            text=True,
            timeout=900,
        )
        if proc.returncode != 0:
            err_tail = (proc.stderr or proc.stdout or "Inference worker exited with error.")[-1500:]
            raise RuntimeError(err_tail)

        update_job(job_id, progress=85, message="Finalizing outputs & optional WGS84 polygons...")
        summary = json.loads(summary_path.read_text())
        mask_geojson_path = out_dir / "predicted_burned_polygons.geojson"
        poly_count = 0
        if summary.get("georeferenced") and summary["files"].get("predicted_mask_tif"):
            gj = polygonize_mask_to_wgs84_geojson(Path(summary["files"]["predicted_mask_tif"]))
            mask_geojson_path.write_text(json.dumps(gj))
            poly_count = len(gj["features"])
        else:
            mask_geojson_path = None  # Never emit fake georeferenced GeoJSON without CRS+transform!

        artifacts = {
            "predicted_mask_tif": summary["files"].get("predicted_mask_tif"),
            "probability_map_tif": summary["files"].get("probability_map_tif"),
            "predicted_mask_png": summary["files"].get("predicted_mask_png"),
            "confidence_png": summary["files"].get("confidence_png"),
            "reference_mask_png": summary["files"].get("reference_mask_png"),
            "predicted_mask_geojson": str(mask_geojson_path) if mask_geojson_path else None,
            "worker_summary_json": str(summary_path),
            "pre_fire_preview_url": f"/api/v1/uploads/{pre_u['id']}/preview" if pre_u and pre_u.get("preview_path") else None,
            "post_fire_preview_url": f"/api/v1/uploads/{post_u['id']}/preview" if post_u and post_u.get("preview_path") else None,
            "pre_fire_corners_wgs84": pre_u["metadata"].get("corners_wgs84") if pre_u else None,
            "georeferenced": bool(summary.get("georeferenced")),
            "device": summary["device"],
            "polygon_count": poly_count,
            "band_mapping_pre": summary.get("band_mapping_pre"),
            "band_mapping_post": summary.get("band_mapping_post"),
            "reflectance_applied": summary.get("reflectance_applied"),
        }
        with get_conn() as conn:
            conn.execute(
                """
                INSERT INTO results (
                    id, project_id, job_id, model_id, seed, threshold_used,
                    burned_pixels, valid_pixels, burned_pct_of_valid, burned_area_ha,
                    has_reference_mask, metrics_json, artifacts_json, bounds_wgs84_json, created_utc
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    result_id, project_id, job_id, req.model_id, int(req.seed), float(summary["threshold_used"]),
                    int(summary["burned_pixels"]), int(summary["valid_pixels"]), float(summary["burned_pct_of_valid"]),
                    summary["burned_area_ha"], int(bool(summary["has_reference_mask"])),
                    json.dumps(summary["metrics"]) if summary["metrics"] is not None else None,
                    json.dumps(artifacts),
                    json.dumps(summary["corners_wgs84"]) if summary.get("corners_wgs84") else None,
                    utc_now(),
                ),
            )
        touch_project(project_id)
        update_job(
            job_id,
            status="completed",
            progress=100,
            message=f"Completed ({summary['burned_pixels']:,} burned px on {summary['device']}, georef={summary.get('georeferenced')}).",
            output={"result_id": result_id, "summary": summary},
            finished_utc=utc_now(),
            duration_sec=round(time.time() - t0, 2),
        )
    except Exception as exc:
        update_job(
            job_id,
            status="failed",
            progress=100,
            message="Inference job failed.",
            error_detail=str(exc),
            finished_utc=utc_now(),
            duration_sec=round(time.time() - t0, 2),
        )


def start_inference_job(project_id: str, req: InferenceRequest) -> str:
    job_id = f"job_{uuid.uuid4().hex[:10]}"
    with get_conn() as conn:
        conn.execute(
            """
            INSERT INTO jobs (id, project_id, job_type, status, progress, message, params_json, created_utc)
            VALUES (?, ?, 'inference', 'queued', 0, 'Queued for frozen model inference...', ?, ?)
            """,
            (job_id, project_id, json.dumps(req.model_dump()), utc_now()),
        )
    touch_project(project_id)
    t = threading.Thread(target=_run_inference_job, args=(job_id, project_id, req), daemon=True)
    t.start()
    return job_id
