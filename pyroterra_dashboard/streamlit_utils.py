"""Shared backend bridge, visualization helpers, and real inference runner for PyroTerra Streamlit.

Strictly reuses existing verified modules from ``backend/app/`` and ``wildfire_v2/``:
- ZERO duplicate model architectures or dummy predictions.
- ZERO modification to frozen checkpoints, datasets, or thresholds.
- Gracefully reports unavailable datasets/checkpoints on hosted environments (e.g., Streamlit Cloud).
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import folium
import httpx
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from PIL import Image

DASHBOARD_DIR = Path(__file__).resolve().parent
BACKEND_DIR = DASHBOARD_DIR / "backend"
PROJECT_ROOT = DASHBOARD_DIR.parent
DEMO_DATA_DIR = DASHBOARD_DIR / "demo_data"
DEMO_METADATA_PATH = DEMO_DATA_DIR / "demo_metadata.json"

for _p in (str(BACKEND_DIR), str(PROJECT_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

BRAND_LOGO_PATH = DASHBOARD_DIR / "public" / "brand" / "pyroterra-logo-mark.png"
_DEFAULT_STORAGE_DIR = Path(os.environ.get("PYROTERRA_STORAGE_DIR", str(BACKEND_DIR / "storage")))
BENCHMARKS_DIR = _DEFAULT_STORAGE_DIR / "benchmarks"
OUTPUTS_DIR = _DEFAULT_STORAGE_DIR / "outputs"
V2_ROOT = Path(os.environ.get("PYROTERRA_V2_ROOT", str(PROJECT_ROOT / "wildfire_v2")))
_DEFAULT_CHECKPOINTS_DIR = Path(
    os.environ.get("PYROTERRA_CHECKPOINTS_DIR", str(V2_ROOT / "results" / "v29_model_training"))
)

CANONICAL_S2_9: List[str] = ["B02", "B03", "B04", "B05", "B06", "B07", "B8A", "B11", "B12"]
RESEARCH_PYTHON = Path(os.environ.get("PYROTERRA_RESEARCH_PYTHON", ""))
SPEC_NORM_PATH = V2_ROOT / "data" / "processed" / "cabuar_harmonized_v1" / "normalization_stats.json"
TER_NORM_PATH = V2_ROOT / "data" / "processed" / "cabuar_harmonized_v1" / "terrain_normalization_stats.json"
WORKER_SCRIPT = BACKEND_DIR / "app" / "inference_worker.py"

PHASE2_DIR = OUTPUTS_DIR / "phase2_scientific_data" / "prepared"
S2_PHASE2_DIR = (
    PHASE2_DIR / "s2_temporal_expansion" / "downloads" / "PyroTerra_Similipal_Phase2_S2_Core20m"
)
FIRMS_DIR = PHASE2_DIR / "firms_viirs"
GLOBFIRE_2023_DIR = PHASE2_DIR / "globfire_2023"
TERRAIN_5BAND_PATH = PHASE2_DIR / "terrain_watershed" / "terrain_5band_core_20m.tif"
WATERSHED_PATH = PHASE2_DIR / "terrain_watershed" / "watershed_hybas_l12_core_20m.tif"

# Verified NON-LOCKED CaBuAr Harmonized V1 validation sample (NEVER locked test split!)
CABUAR_VAL_SAMPLE_ID = "c90b185b-3b2f-4e6a-a62b-8b847f0f7628_2"
CABUAR_ROOT = V2_ROOT / "data" / "processed" / "cabuar_harmonized_v1"
CABUAR_VAL_TERRAIN_DIR = CABUAR_ROOT / "terrain" / CABUAR_VAL_SAMPLE_ID


def is_demo_mode() -> bool:
    """Return True when running in read-only Public Research Demo mode (no torch, rasterio, or SQLite).

    - ``PYROTERRA_DEMO_MODE=true/1/yes/on`` forces demo mode.
    - ``PYROTERRA_DEMO_MODE=false/0/no/off`` forces normal local/Docker live mode.
    - When unset, auto-enables ONLY when no explicit ``PYROTERRA_INFERENCE_API_URL`` is set,
      no local frozen ``*.pt`` checkpoints are present, and ``demo_data/demo_metadata.json`` exists.
    """
    raw = os.environ.get("PYROTERRA_DEMO_MODE", "").strip().lower()
    if raw in ("1", "true", "yes", "on"):
        return True
    if raw in ("0", "false", "no", "off"):
        return False
    if os.environ.get("PYROTERRA_INFERENCE_API_URL", "").strip():
        return False
    if _DEFAULT_CHECKPOINTS_DIR.exists() and any(_DEFAULT_CHECKPOINTS_DIR.glob("*_harmonized_v1/checkpoints/*.pt")):
        return False
    return DEMO_METADATA_PATH.exists()


def _load_demo_metadata() -> Dict[str, Any]:
    if not DEMO_METADATA_PATH.exists():
        return {}
    return json.loads(DEMO_METADATA_PATH.read_text(encoding="utf-8"))


def _build_demo_model_registry(meta: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    raw_models = meta.get("models") or {}
    out: Dict[str, Dict[str, Any]] = {}
    for mid, spec in raw_models.items():
        cks: Dict[int, Dict[str, Any]] = {}
        for seed_str, cinfo in (spec.get("checkpoints") or {}).items():
            cks[int(seed_str)] = {
                "path": Path(cinfo["filename"]),
                "locked_threshold": cinfo["locked_threshold"],
                "reference_size_mb": cinfo.get("reference_size_mb"),
            }
        out[mid] = {
            "id": spec["id"],
            "name": spec["name"],
            "architecture": spec["architecture"],
            "description": spec.get("description", ""),
            "input_channels": spec["input_channels"],
            "requires_terrain": bool(spec.get("requires_terrain")),
            "requires_watershed": bool(spec.get("requires_watershed")),
            "required_bands": list(spec.get("required_bands") or CANONICAL_S2_9),
            "checkpoints": cks,
        }
    return out


# Lazily load heavy backend modules (app.db, rasterio, pyproj, shapely) ONLY outside demo mode.
DEMO_MODE = is_demo_mode()
_DEMO_META = _load_demo_metadata() if DEMO_MODE else {}

MODEL_REGISTRY: Dict[str, Dict[str, Any]]
REFERENCE_LABEL_AUDIT: Dict[str, Any]
SCIENTIFIC_DISCLAIMER: str
SEVERITY_CLASSES: List[Dict[str, Any]]
THRESHOLD_PRESETS: Dict[str, Dict[str, Any]]
SENSOR_ADAPTERS: Dict[str, Dict[str, Any]] = {}
CHANGE_CLASSES: List[Dict[str, Any]] = []

if DEMO_MODE:
    CANONICAL_S2_9 = list(_DEMO_META.get("canonical_s2_9") or CANONICAL_S2_9)
    MODEL_REGISTRY = _build_demo_model_registry(_DEMO_META)
    SCIENTIFIC_DISCLAIMER = str(
        _DEMO_META.get(
            "scientific_disclaimer",
            "Spectral dNBR severity classes are unvalidated initial reference indicators — NOT field-measured CBI.",
        )
    )
    REFERENCE_LABEL_AUDIT = dict(_DEMO_META.get("reference_label_audit") or {"datasets": []})
    SEVERITY_CLASSES = list(_DEMO_META.get("severity_classes") or [])
    THRESHOLD_PRESETS = dict(_DEMO_META.get("threshold_presets") or {})

    def _rewrite_paths(obj: Any) -> Any:
        return obj

    def list_models_public() -> List[Dict[str, Any]]:
        out = []
        for mid, spec in MODEL_REGISTRY.items():
            ck_list = [
                {
                    "seed": seed,
                    "filename": ck["path"].name,
                    "exists": False,
                    "size_mb": ck.get("reference_size_mb"),
                    "locked_threshold": ck["locked_threshold"],
                }
                for seed, ck in spec["checkpoints"].items()
            ]
            out.append(
                {
                    "id": mid,
                    "name": spec["name"],
                    "architecture": spec["architecture"],
                    "description": spec["description"],
                    "input_channels": spec["input_channels"],
                    "requires_terrain": spec["requires_terrain"],
                    "requires_watershed": spec["requires_watershed"],
                    "checkpoints": ck_list,
                }
            )
        return out

    def build_local_catalog() -> List[Dict[str, Any]]:
        return []

    def build_severity_catalog() -> List[Dict[str, Any]]:
        return []

    def polygonize_mask_to_wgs84_geojson(*_args: Any, **_kwargs: Any) -> Dict[str, Any]:
        raise RuntimeError("polygonize_mask_to_wgs84_geojson is unavailable in PYROTERRA_DEMO_MODE.")

    def decode_qa_mask(*_args: Any, **_kwargs: Any) -> Tuple[np.ndarray, Dict[str, Any]]:
        raise RuntimeError("decode_qa_mask is unavailable in PYROTERRA_DEMO_MODE.")

    def normalized_diff(*_args: Any, **_kwargs: Any) -> Tuple[np.ndarray, np.ndarray]:
        raise RuntimeError("normalized_diff is unavailable in PYROTERRA_DEMO_MODE.")
else:
    from app.config import (  # noqa: E402
        BENCHMARKS_DIR as _CFG_BENCHMARKS_DIR,
        CANONICAL_S2_9 as _CFG_CANONICAL_S2_9,
        OUTPUTS_DIR as _CFG_OUTPUTS_DIR,
        RESEARCH_PYTHON as _CFG_RESEARCH_PYTHON,
        SPEC_NORM_PATH as _CFG_SPEC_NORM_PATH,
        TER_NORM_PATH as _CFG_TER_NORM_PATH,
        V2_ROOT as _CFG_V2_ROOT,
        WORKER_SCRIPT as _CFG_WORKER_SCRIPT,
    )
    from portable_paths import (  # noqa: E402
        resolve_checkpoint_path,
        rewrite_paths_recursive as _rewrite_paths,
    )
    from app.db import (  # noqa: E402
        list_severity_analyses,
        list_similipal_workflows,
        list_veg_analyses,
    )
    from app.geo_utils import polygonize_mask_to_wgs84_geojson  # noqa: E402
    from app.model_registry import MODEL_REGISTRY as _CFG_MODEL_REGISTRY, list_models_public  # noqa: E402
    from app.vegetation_change_service import (  # noqa: E402
        CHANGE_CLASSES,
        SENSOR_ADAPTERS,
        build_local_catalog,
        decode_qa_mask,
        normalized_diff,
    )
    from app.burn_severity_service import (  # noqa: E402
        REFERENCE_LABEL_AUDIT,
        SCIENTIFIC_DISCLAIMER,
        SEVERITY_CLASSES,
        THRESHOLD_PRESETS,
        build_severity_catalog,
    )

    BENCHMARKS_DIR = _CFG_BENCHMARKS_DIR
    OUTPUTS_DIR = _CFG_OUTPUTS_DIR
    V2_ROOT = _CFG_V2_ROOT
    CANONICAL_S2_9 = list(_CFG_CANONICAL_S2_9)
    RESEARCH_PYTHON = _CFG_RESEARCH_PYTHON
    SPEC_NORM_PATH = _CFG_SPEC_NORM_PATH
    TER_NORM_PATH = _CFG_TER_NORM_PATH
    WORKER_SCRIPT = _CFG_WORKER_SCRIPT
    MODEL_REGISTRY = _CFG_MODEL_REGISTRY

    PHASE2_DIR = OUTPUTS_DIR / "phase2_scientific_data" / "prepared"
    S2_PHASE2_DIR = (
        PHASE2_DIR / "s2_temporal_expansion" / "downloads" / "PyroTerra_Similipal_Phase2_S2_Core20m"
    )
    FIRMS_DIR = PHASE2_DIR / "firms_viirs"
    GLOBFIRE_2023_DIR = PHASE2_DIR / "globfire_2023"
    TERRAIN_5BAND_PATH = PHASE2_DIR / "terrain_watershed" / "terrain_5band_core_20m.tif"
    WATERSHED_PATH = PHASE2_DIR / "terrain_watershed" / "watershed_hybas_l12_core_20m.tif"
    CABUAR_ROOT = V2_ROOT / "data" / "processed" / "cabuar_harmonized_v1"
    CABUAR_VAL_TERRAIN_DIR = CABUAR_ROOT / "terrain" / CABUAR_VAL_SAMPLE_ID


def get_backend_api_url() -> str:
    """Return configured FastAPI backend URL (empty in demo mode unless explicitly set)."""
    if DEMO_MODE:
        return os.environ.get("PYROTERRA_INFERENCE_API_URL", "").rstrip("/")
    return os.environ.get("PYROTERRA_INFERENCE_API_URL", "http://127.0.0.1:8000").rstrip("/")


def get_backend_api_token() -> str:
    return os.environ.get("PYROTERRA_API_TOKEN", "").strip()


def _auth_headers(token: Optional[str] = None) -> Dict[str, str]:
    tok = (token if token is not None else get_backend_api_token()).strip()
    return {"Authorization": f"Bearer {tok}"} if tok else {}


def check_backend_api_health(api_url: Optional[str] = None, token: Optional[str] = None) -> Dict[str, Any]:
    """Perform a real HTTP GET /api/v1/health check. Never fakes online status; skips in demo mode."""
    if DEMO_MODE and api_url is None:
        return {
            "online": False,
            "url": "",
            "status": "DEMO_MODE",
            "detail": "Disabled in Public Research Demo mode (no live API probe).",
        }
    base = (api_url or get_backend_api_url()).rstrip("/")
    if not base:
        return {"online": False, "url": base, "status": "UNCONFIGURED", "detail": "PYROTERRA_INFERENCE_API_URL is empty."}
    try:
        with httpx.Client(timeout=4.0) as client:
            r = client.get(f"{base}/api/v1/health", headers=_auth_headers(token))
        if r.status_code == 200:
            data = r.json()
            return {
                "online": True,
                "url": base,
                "status": "ONLINE",
                "auth_enabled": bool(data.get("auth_enabled")),
                "read_only": bool(data.get("read_only")),
                "models": data.get("frozen_models", []),
                "research_python_available": bool(data.get("research_python_available")),
                "detail": "Connected",
            }
        return {"online": False, "url": base, "status": f"HTTP_{r.status_code}", "detail": f"Backend returned HTTP {r.status_code}"}
    except httpx.TimeoutException:
        return {"online": False, "url": base, "status": "TIMEOUT", "detail": f"Timed out connecting to {base}"}
    except Exception as exc:
        return {"online": False, "url": base, "status": "OFFLINE", "detail": f"Cannot reach {base}: {exc.__class__.__name__}"}


def run_api_dl_inference(
    *,
    api_url: str,
    token: str = "",
    model_id: str,
    seed: int,
    pre_path: Path,
    post_path: Path,
    reflectance_mode: str,
    allow_band_order_fallback: bool = False,
    threshold_override: Optional[float] = None,
    terrain_path: Optional[str] = None,
    hybas_path: Optional[str] = None,
    watershed_valid_path: Optional[str] = None,
    ref_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Execute genuine inference via the FastAPI backend API (never fabricates results on failure)."""
    base = api_url.rstrip("/")
    headers = _auth_headers(token)
    health = check_backend_api_health(base, token)
    if not health["online"]:
        raise RuntimeError(f"FastAPI backend offline at {base} ({health['detail']}). Inference aborted.")

    def _upload(client: httpx.Client, pid: str, fpath: Path, role: str) -> str:
        with fpath.open("rb") as fh:
            r = client.post(
                f"{base}/api/v1/projects/{pid}/uploads",
                files={"file": (fpath.name, fh, "application/octet-stream")},
                data={"role": role},
                headers=headers,
            )
        if r.status_code >= 400:
            raise RuntimeError(f"Upload failed ({role}, HTTP {r.status_code}): {r.text[:300]}")
        return str(r.json()["id"])

    t0 = time.time()
    with httpx.Client(timeout=120.0) as client:
        rp = client.post(
            f"{base}/api/v1/projects",
            json={"name": f"Streamlit {model_id} s{seed}", "description": "Created by PyroTerra Streamlit client"},
            headers=headers,
        )
        if rp.status_code >= 400:
            raise RuntimeError(f"Create project failed (HTTP {rp.status_code}): {rp.text[:300]}")
        pid = rp.json()["id"]

        pre_id = _upload(client, pid, pre_path, "pre_fire")
        post_id = pre_id if post_path.resolve() == pre_path.resolve() else _upload(client, pid, post_path, "post_fire")
        ter_id = _upload(client, pid, Path(terrain_path), "terrain_5band") if terrain_path else None
        hyb_id = _upload(client, pid, Path(hybas_path), "watershed_hybas_l12") if hybas_path else None
        wvm_id = _upload(client, pid, Path(watershed_valid_path), "watershed_valid_mask") if watershed_valid_path else None
        ref_id = _upload(client, pid, ref_path, "reference_mask") if ref_path else None

        payload = {
            "model_id": model_id,
            "seed": int(seed),
            "pre_fire_upload_id": pre_id,
            "post_fire_upload_id": post_id,
            "terrain_upload_id": ter_id,
            "hybas_upload_id": hyb_id,
            "watershed_valid_upload_id": wvm_id,
            "reference_mask_upload_id": ref_id,
            "reflectance_mode": reflectance_mode,
            "threshold_override": threshold_override,
            "allow_band_order_fallback": allow_band_order_fallback,
            "clip_to_study_area": False,
        }
        rc = client.post(
            f"{base}/api/v1/projects/{pid}/check-compatibility?allow_band_order_fallback={str(allow_band_order_fallback).lower()}",
            json=payload,
            headers=headers,
        )
        if rc.status_code >= 400:
            raise RuntimeError(f"Compatibility check failed (HTTP {rc.status_code}): {rc.text[:300]}")
        compat = rc.json()
        if not compat.get("compatible"):
            raise ValueError("Incompatible inputs: " + " | ".join(compat.get("issues", [])))

        rj = client.post(f"{base}/api/v1/projects/{pid}/inference", json=payload, headers=headers)
        if rj.status_code >= 400:
            raise RuntimeError(f"Inference submission failed (HTTP {rj.status_code}): {rj.text[:300]}")
        job_id = rj.json()["id"]

        job = None
        for _ in range(300):
            rpoll = client.get(f"{base}/api/v1/jobs/{job_id}", headers=headers)
            if rpoll.status_code >= 400:
                raise RuntimeError(f"Job poll failed (HTTP {rpoll.status_code}): {rpoll.text[:300]}")
            job = rpoll.json()
            if job["status"] in ("completed", "failed"):
                break
            time.sleep(0.5)
        if not job or job["status"] != "completed":
            raise RuntimeError(f"Inference job {job_id} did not complete: {(job or {}).get('error_detail') or 'timeout'}")

        res_id = job["output"]["result_id"]
        rres = client.get(f"{base}/api/v1/results/{res_id}", headers=headers)
        if rres.status_code >= 400:
            raise RuntimeError(f"Result retrieval failed (HTTP {rres.status_code}): {rres.text[:300]}")
        res = rres.json()

        # Download generated artifacts locally for Streamlit display & download buttons
        out_dir = Path(tempfile.gettempdir()) / "pyroterra_streamlit_api_runs" / res_id
        out_dir.mkdir(parents=True, exist_ok=True)
        local_files: Dict[str, Optional[str]] = {}
        url_map = {
            "predicted_mask_tif": "predicted_mask_tif_url",
            "probability_map_tif": "probability_map_tif_url",
            "predicted_mask_png": "predicted_mask_png_url",
            "confidence_png": "confidence_png_url",
            "reference_mask_png": "reference_mask_png_url",
            "predicted_mask_geojson": "predicted_mask_geojson_url",
        }
        urls_dict = res.get("urls") or res.get("artifacts") or {}
        for lkey, ukey in url_map.items():
            rel_u = urls_dict.get(ukey) or urls_dict.get(lkey)
            if isinstance(rel_u, str) and rel_u.startswith("/api/"):
                rf = client.get(f"{base}{rel_u}", headers=headers)
                if rf.status_code == 200:
                    ext = ".tif" if "tif" in lkey else (".geojson" if "geojson" in lkey else ".png")
                    dst = out_dir / f"{lkey}{ext}"
                    dst.write_bytes(rf.content)
                    local_files[lkey] = str(dst)
                else:
                    local_files[lkey] = None
            elif isinstance(rel_u, str) and Path(rel_u).exists():
                local_files[lkey] = rel_u
            else:
                local_files[lkey] = None

    return {
        "run_id": res_id,
        "execution_mode": f"fastapi_api ({base})",
        "model_id": model_id,
        "model_name": MODEL_REGISTRY[model_id]["name"],
        "seed": int(seed),
        "device": (res.get("artifacts") or {}).get("device", "api"),
        "duration_sec": round(time.time() - t0, 2),
        "threshold_used": res["threshold_used"],
        "georeferenced": bool((res.get("artifacts") or {}).get("georeferenced")),
        "valid_pixels": res["valid_pixels"],
        "burned_pixels": res["burned_pixels"],
        "burned_pct_of_valid": res["burned_pct_of_valid"],
        "burned_area_ha": res.get("burned_area_ha"),
        "corners_wgs84": res.get("bounds_wgs84"),
        "polygon_count": int((res.get("artifacts") or {}).get("polygon_count") or 0),
        "has_reference_mask": bool(res.get("has_reference_mask")),
        "metrics": res.get("metrics"),
        "files": local_files,
    }

# Esri public basemap URLs (consistent with src/config/basemapConfig.ts; watermark-free)
ESRI_TOPO_URL = "https://server.arcgisonline.com/ArcGIS/rest/services/World_Topo_Map/MapServer/tile/{z}/{y}/{x}"
ESRI_TOPO_ATTR = "Tiles &copy; Esri &mdash; Esri, USGS, FAO, NPS, GeoBase, GIS User Community"
ESRI_STREET_URL = "https://server.arcgisonline.com/ArcGIS/rest/services/World_Street_Map/MapServer/tile/{z}/{y}/{x}"
ESRI_STREET_ATTR = "Tiles &copy; Esri &mdash; Esri, USGS, TomTom, FAO, GIS User Community"

# Verified Phase 2 Sentinel-2 temporal expansion scenes (6 dates per season, 20 m EPSG:32645)
PHASE2_S2_TIMELINE: Dict[str, List[Dict[str, str]]] = {
    "2021": [
        {"date": "2021-01-17", "stage": "Pre-fire (early)", "key": "20210117_early_pre"},
        {"date": "2021-02-01", "stage": "Pre-fire", "key": "20210201_pre"},
        {"date": "2021-02-21", "stage": "During fire (early)", "key": "20210221_early_fire"},
        {"date": "2021-03-03", "stage": "During fire (peak)", "key": "20210303_peak_fire"},
        {"date": "2021-04-17", "stage": "Post-fire (mid)", "key": "20210417_mid_post"},
        {"date": "2021-05-12", "stage": "Post-fire (late)", "key": "20210512_late_post"},
    ],
    "2023": [
        {"date": "2023-01-12", "stage": "Pre-fire (early)", "key": "20230112_early_pre"},
        {"date": "2023-02-11", "stage": "Pre-fire (late)", "key": "20230211_late_pre"},
        {"date": "2023-02-21", "stage": "During fire (early)", "key": "20230221_early_fire"},
        {"date": "2023-03-03", "stage": "During fire (peak)", "key": "20230303_peak_fire"},
        {"date": "2023-04-12", "stage": "Post-fire (mid)", "key": "20230412_mid_post"},
        {"date": "2023-05-07", "stage": "Post-fire (late)", "key": "20230507_late_post"},
    ],
}


def resolve_inference_python() -> Tuple[Optional[Path], str]:
    """Return a Python executable capable of importing PyTorch + rasterio for ``inference_worker.py``."""
    env_py = os.environ.get("PYROTERRA_RESEARCH_PYTHON")
    candidates = []
    if env_py:
        candidates.append(("env:PYROTERRA_RESEARCH_PYTHON", Path(env_py)))
    candidates.append(("research_venv", RESEARCH_PYTHON))
    candidates.append(("current_python", Path(sys.executable)))
    probe = (
        "import importlib.util as u, importlib.metadata as m; "
        "assert u.find_spec('torch') and u.find_spec('rasterio'); "
        "print(m.version('torch'))"
    )
    for label, p in candidates:
        if not p.exists():
            continue
        try:
            chk = subprocess.run(
                [str(p), "-c", probe],
                capture_output=True,
                text=True,
                timeout=30,
            )
            if chk.returncode == 0:
                return p, f"{label} (torch {chk.stdout.strip()})"
        except Exception:
            continue
    return None, "unavailable"


def get_runtime_status() -> Dict[str, Any]:
    """Inspect real local/hosted capabilities without fabricating anything."""
    models = list_models_public()
    ck_total = sum(len(m["checkpoints"]) for m in models)
    demo_wf_ready = (
        (DEMO_DATA_DIR / "similipal_2021" / "assessment_manifest.json").exists()
        and (DEMO_DATA_DIR / "similipal_2023" / "assessment_manifest.json").exists()
    )
    if DEMO_MODE:
        return {
            "demo_mode": True,
            "demo_workflows_ready": demo_wf_ready,
            "inference_python": None,
            "inference_python_desc": "Disabled (Public Demo Mode)",
            "models": models,
            "checkpoints_ready": 0,
            "checkpoints_total": ck_total,
            "spec_norm_ready": False,
            "ter_norm_ready": False,
            "cabuar_val_sample_ready": False,
            "cabuar_val_a5_ready": False,
            "phase2_s2_ready": False,
            "phase2_terrain_ready": False,
            "firms_2021_ready": False,
            "firms_2023_ready": False,
            "globfire_2023_ready": False,
            "bench_summary_ready": (BENCHMARKS_DIR / "cabuar_val_a1_a3_a5_a7" / "benchmark_summary.json").exists(),
        }
    py_path, py_desc = resolve_inference_python()
    ck_ready = sum(sum(1 for c in m["checkpoints"] if c["exists"]) for m in models)
    val_pre = CABUAR_ROOT / "pre_fire" / f"{CABUAR_VAL_SAMPLE_ID}.npz"
    val_post = CABUAR_ROOT / "post_fire" / f"{CABUAR_VAL_SAMPLE_ID}.npz"
    val_mask = CABUAR_ROOT / "masks" / f"{CABUAR_VAL_SAMPLE_ID}.npz"
    a5_ready = (
        (CABUAR_VAL_TERRAIN_DIR / "terrain_features.tif").exists()
        and (CABUAR_VAL_TERRAIN_DIR / "watershed_hybas_l12.tif").exists()
        and (CABUAR_VAL_TERRAIN_DIR / "watershed_valid_mask.tif").exists()
    )
    return {
        "demo_mode": False,
        "demo_workflows_ready": demo_wf_ready,
        "inference_python": str(py_path) if py_path else None,
        "inference_python_desc": py_desc,
        "models": models,
        "checkpoints_ready": ck_ready,
        "checkpoints_total": ck_total,
        "spec_norm_ready": SPEC_NORM_PATH.exists(),
        "ter_norm_ready": TER_NORM_PATH.exists(),
        "cabuar_val_sample_ready": val_pre.exists() and val_post.exists() and val_mask.exists(),
        "cabuar_val_a5_ready": a5_ready,
        "phase2_s2_ready": S2_PHASE2_DIR.exists() and any(S2_PHASE2_DIR.glob("*.tif")),
        "phase2_terrain_ready": TERRAIN_5BAND_PATH.exists() and WATERSHED_PATH.exists(),
        "firms_2021_ready": (FIRMS_DIR / "firms_viirs_sp_2021_merged.csv").exists(),
        "firms_2023_ready": (FIRMS_DIR / "firms_viirs_sp_2023_merged.csv").exists(),
        "globfire_2023_ready": (GLOBFIRE_2023_DIR / "globfire_2023_similipal_core_3_events.geojson").exists(),
        "bench_summary_ready": (BENCHMARKS_DIR / "cabuar_val_a1_a3_a5_a7" / "benchmark_summary.json").exists(),
    }


def inspect_uploaded_raster_or_npz(path: Path, role: str) -> Dict[str, Any]:
    """Inspect real GeoTIFF or NPZ metadata strictly without modifying files."""
    ext = path.suffix.lower()
    if ext == ".npz":
        with np.load(path, allow_pickle=False) as z:
            keys = sorted(z.files)
            shapes = {k: list(z[k].shape) for k in keys}
            dtypes = {k: str(z[k].dtype) for k in keys}
            if "image" in z.files and "valid_mask" in z.files:
                img = z["image"]
                det = "cabuar_harmonized_v1_single" if np.issubdtype(img.dtype, np.floating) else "cabuar_raw_uint16_single"
                c, h, w = img.shape if img.ndim == 3 else (1, img.shape[0], img.shape[1])
                bnames = list(CANONICAL_S2_9) if c == 9 else [f"B{i+1}" for i in range(c)]
                dt = str(img.dtype)
            elif "pre" in z.files and "post" in z.files and "band_names" in z.files:
                bnames = [str(x).upper() for x in z["band_names"].tolist()]
                c, h, w = z["pre"].shape
                det = "floga_s2_paired_patch" if "label" in z.files else "similipal_s2_paired_patch"
                dt = str(z["pre"].dtype)
            elif "label" in z.files or "mask" in z.files:
                key = "label" if "label" in z.files else "mask"
                h, w = z[key].shape[-2:]
                c = 1
                bnames = [key]
                det = "cabuar_binary_mask"
                dt = str(z[key].dtype)
            else:
                return {
                    "path": str(path),
                    "format_type": "npz",
                    "detected_format": "unknown_npz",
                    "keys": keys,
                    "shapes": shapes,
                    "dtypes": dtypes,
                    "georef_recovered": False,
                }
        return {
            "path": str(path),
            "format_type": "npz",
            "detected_format": det,
            "keys": keys,
            "shapes": shapes,
            "band_count": int(c),
            "height": int(h),
            "width": int(w),
            "dtype": dt,
            "band_names": bnames,
            "crs": None,
            "transform": None,
            "georef_recovered": False,
        }

    import rasterio  # lazy import so public demo mode requires zero GDAL/rasterio
    from rasterio.warp import transform_bounds

    with rasterio.open(path) as src:
        dnames = [str(d).upper().strip() if d else "" for d in src.descriptions]
        b_wgs = None
        if src.crs and src.transform:
            try:
                b_wgs = [float(x) for x in transform_bounds(src.crs, "EPSG:4326", *src.bounds, densify_pts=21)]
            except Exception:
                b_wgs = None
        return {
            "path": str(path),
            "format_type": "geotiff",
            "detected_format": f"geotiff_{role}",
            "band_count": int(src.count),
            "height": int(src.height),
            "width": int(src.width),
            "dtype": str(src.dtypes[0]),
            "nodata": src.nodata,
            "band_names": dnames,
            "crs": str(src.crs) if src.crs else None,
            "transform": list(src.transform)[:6] if src.transform else None,
            "resolution": [abs(float(src.res[0])), abs(float(src.res[1]))],
            "bounds_native": [float(x) for x in src.bounds],
            "bounds_wgs84": b_wgs,
            "georef_recovered": bool(src.crs is not None and src.transform is not None),
        }


def run_real_dl_inference(
    *,
    model_id: str,
    seed: int,
    pre_desc: Dict[str, Any],
    post_desc: Dict[str, Any],
    reflectance_mode: str,
    allow_band_order_fallback: bool = False,
    threshold_override: Optional[float] = None,
    terrain_path: Optional[str] = None,
    hybas_path: Optional[str] = None,
    watershed_valid_path: Optional[str] = None,
    ref_desc: Optional[Dict[str, Any]] = None,
    tile_stride: Optional[int] = None,
) -> Dict[str, Any]:
    """Execute the REAL frozen PyTorch model via existing ``backend/app/inference_worker.py``."""
    py_exec, py_desc = resolve_inference_python()
    if py_exec is None:
        raise RuntimeError(
            "No Python environment with PyTorch + rasterio found. "
            "Configure PYROTERRA_RESEARCH_PYTHON or install torch (see requirements.txt)."
        )
    spec = MODEL_REGISTRY[model_id]
    ck = spec["checkpoints"][int(seed)]
    ck_rel = f"{ck['path'].parent.parent.name}/checkpoints/{ck['path'].name}"
    ck_path = resolve_checkpoint_path(ck_rel, ck["path"])
    if not ck_path.exists():
        raise FileNotFoundError(f"Frozen checkpoint missing: {ck_path}")
    if not SPEC_NORM_PATH.exists():
        raise FileNotFoundError(f"Normalization config missing: {SPEC_NORM_PATH}")
    if model_id == "wst_mtunet":
        if not TER_NORM_PATH.exists():
            raise FileNotFoundError(f"Terrain normalization config missing: {TER_NORM_PATH}")
        if not terrain_path or not hybas_path:
            raise ValueError("WST-MTUNet (A5) requires both 5-band terrain and HydroBASINS L12 watershed rasters.")

    run_id = f"st_{uuid.uuid4().hex[:8]}"
    out_dir = Path(tempfile.gettempdir()) / "pyroterra_streamlit_runs" / run_id
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg_path = out_dir / "worker_config.json"
    summary_path = out_dir / "worker_summary.json"

    worker_cfg = {
        "model_id": model_id,
        "checkpoint_path": str(ck_path),
        "spec_norm_path": str(SPEC_NORM_PATH),
        "ter_norm_path": str(TER_NORM_PATH),
        "pre_fire": pre_desc,
        "post_fire": post_desc,
        "terrain_path": terrain_path,
        "hybas_path": hybas_path,
        "watershed_valid_path": watershed_valid_path,
        "reference_mask": ref_desc,
        "reflectance_mode": reflectance_mode,
        "allow_band_order_fallback": allow_band_order_fallback,
        "threshold_override": threshold_override,
        "tile_stride": tile_stride,
        "output_dir": str(out_dir),
        "summary_json_path": str(summary_path),
    }
    cfg_path.write_text(json.dumps(worker_cfg, indent=2), encoding="utf-8")

    proc = subprocess.run(
        [str(py_exec), str(WORKER_SCRIPT), str(cfg_path)],
        capture_output=True,
        text=True,
        timeout=900,
    )
    if proc.returncode != 0:
        tail = (proc.stderr or proc.stdout or "Inference worker failed.")[-2000:]
        raise RuntimeError(tail)

    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    summary["run_id"] = run_id
    summary["model_id"] = model_id
    summary["model_name"] = spec["name"]
    summary["seed"] = int(seed)
    summary["checkpoint_filename"] = ck["path"].name
    summary["runtime_desc"] = py_desc
    summary["output_dir"] = str(out_dir)

    mask_tif = summary["files"].get("predicted_mask_tif")
    if summary.get("georeferenced") and mask_tif and Path(mask_tif).exists():
        gj = polygonize_mask_to_wgs84_geojson(Path(mask_tif))
        gj_path = out_dir / "predicted_burned_polygons.geojson"
        gj_path.write_text(json.dumps(gj), encoding="utf-8")
        summary["files"]["predicted_mask_geojson"] = str(gj_path)
        summary["polygon_count"] = len(gj["features"])
    else:
        summary["files"]["predicted_mask_geojson"] = None
        summary["polygon_count"] = 0

    return summary


def load_phase2_s2_scene(season: str, scene_key: str, max_dim: int = 480) -> Dict[str, Any]:
    """Load a real Phase 2 Sentinel-2 20 m COG + SCL mask and compute RGB, NDVI, NBR, NDMI."""
    import rasterio  # lazy import so public demo mode requires zero GDAL/rasterio
    from rasterio.warp import transform_bounds

    sr_path = S2_PHASE2_DIR / f"similipal_{season}_{scene_key}_s2_sr_20m.tif"
    scl_path = S2_PHASE2_DIR / f"similipal_{season}_{scene_key}_s2_scl_20m.tif"
    if not sr_path.exists():
        raise FileNotFoundError(f"Missing Phase 2 Sentinel-2 COG: {sr_path.name}")

    alias = {"B2": "B02", "B3": "B03", "B4": "B04", "B5": "B05", "B6": "B06", "B7": "B07", "B8": "B08"}
    with rasterio.open(sr_path) as src:
        dnames = [alias.get(str(d).upper().strip(), str(d).upper().strip()) if d else "" for d in src.descriptions]
        # Downsample cleanly for fast interactive display while keeping stats on valid pixels
        scale = min(1.0, max_dim / max(src.height, src.width))
        oh, ow = max(1, int(round(src.height * scale))), max(1, int(round(src.width * scale)))

        def _read_band(candidates: List[str]) -> Optional[np.ndarray]:
            for cand in candidates:
                if cand in dnames:
                    idx = dnames.index(cand) + 1
                    return src.read(idx, out_shape=(oh, ow), resampling=rasterio.enums.Resampling.average).astype(np.float64)
            return None

        blue = _read_band(["B02"])
        green = _read_band(["B03"])
        red = _read_band(["B04"])
        nir = _read_band(["B08", "B8A"])
        swir1 = _read_band(["B11"])
        swir2 = _read_band(["B12"])
        bounds_wgs = [float(x) for x in transform_bounds(src.crs, "EPSG:4326", *src.bounds, densify_pts=21)]
        nd = src.nodata

    valid = np.ones((oh, ow), dtype=bool)
    for arr in (red, nir, swir1, swir2):
        if arr is None:
            raise ValueError(f"Missing required optical bands in {sr_path.name} (found {dnames}).")
        valid &= np.isfinite(arr)
        if nd is not None:
            valid &= arr != nd
        valid &= arr != 65535

    if scl_path.exists():
        with rasterio.open(scl_path) as sc:
            scl_arr = sc.read(1, out_shape=(oh, ow), resampling=rasterio.enums.Resampling.nearest)
            clear_mask, _ = decode_qa_mask(scl_arr, "s2_scl")
            valid &= clear_mask

    # COPERNICUS/S2_SR_HARMONIZED exported via GEE: uint16 * 0.0001 (do NOT subtract another 1000!)
    r_f = red * 0.0001
    g_f = (green * 0.0001) if green is not None else r_f
    b_f = (blue * 0.0001) if blue is not None else r_f
    n_f = nir * 0.0001
    s1_f = swir1 * 0.0001
    s2_f = swir2 * 0.0001

    ndvi, v_ndvi = normalized_diff(n_f, r_f, valid)
    nbr, v_nbr = normalized_diff(n_f, s2_f, valid)
    ndmi, v_ndmi = normalized_diff(n_f, s1_f, valid)

    # True-color RGB (2–98% stretch clipped cleanly for display only)
    rgb = np.stack([r_f, g_f, b_f], axis=-1)
    rgb_u8 = np.zeros((oh, ow, 3), dtype=np.uint8)
    for ch in range(3):
        vals = rgb[..., ch][valid]
        if vals.size > 0:
            lo, hi = np.percentile(vals, [2, 98])
            if hi <= lo:
                hi = lo + 1e-4
            rgb_u8[..., ch] = np.clip((rgb[..., ch] - lo) / (hi - lo) * 255.0, 0, 255).astype(np.uint8)
    rgb_u8[~valid] = [14, 18, 16]

    def _mean(a: np.ndarray, m: np.ndarray) -> Optional[float]:
        return round(float(np.mean(a[m])), 4) if int(m.sum()) > 0 else None

    return {
        "rgb": rgb_u8,
        "ndvi": np.where(v_ndvi, ndvi, np.nan),
        "nbr": np.where(v_nbr, nbr, np.nan),
        "ndmi": np.where(v_ndmi, ndmi, np.nan),
        "valid_pct": round(float(valid.mean() * 100.0), 2),
        "mean_ndvi": _mean(ndvi, v_ndvi),
        "mean_nbr": _mean(nbr, v_nbr),
        "mean_ndmi": _mean(ndmi, v_ndmi),
        "bounds_wgs84": bounds_wgs,
        "sr_filename": sr_path.name,
    }


def colorize_index(arr: np.ndarray, vmin: float, vmax: float, cmap_name: str = "RdYlGn") -> np.ndarray:
    """Return RGBA uint8 overlay from a 2D float index array with NaN transparency (pure numpy)."""
    palettes = {
        "RdYlGn": np.array(
            [[165, 0, 38], [215, 48, 39], [253, 174, 97], [254, 224, 139], [166, 217, 106], [26, 152, 80], [0, 104, 55]],
            dtype=np.float32,
        ),
        "BrBG": np.array(
            [[140, 81, 10], [216, 179, 101], [245, 245, 245], [128, 205, 193], [1, 102, 94]],
            dtype=np.float32,
        ),
        "fire": np.array(
            [[34, 139, 84], [250, 204, 21], [251, 146, 60], [234, 88, 12], [153, 27, 27]],
            dtype=np.float32,
        ),
    }
    stops = palettes.get(cmap_name, palettes["RdYlGn"])
    xs = np.linspace(0.0, 1.0, len(stops))
    norm = np.clip((np.nan_to_num(arr, nan=vmin) - vmin) / max(vmax - vmin, 1e-6), 0.0, 1.0)
    rgba = np.zeros((*arr.shape, 4), dtype=np.uint8)
    for ch in range(3):
        rgba[..., ch] = np.clip(np.interp(norm, xs, stops[:, ch]), 0, 255).astype(np.uint8)
    rgba[np.isfinite(arr), 3] = 220
    return rgba


def normalize_bounds_wgs84(bounds_wgs84: Optional[Any]) -> Optional[List[float]]:
    """Accept either [minx, miny, maxx, maxy] OR [[lon, lat], ...] corners and return [minx, miny, maxx, maxy]."""
    if not bounds_wgs84:
        return None
    if isinstance(bounds_wgs84, (list, tuple)) and len(bounds_wgs84) == 4:
        if all(isinstance(x, (int, float)) for x in bounds_wgs84):
            return [float(x) for x in bounds_wgs84]
        if all(isinstance(pt, (list, tuple)) and len(pt) >= 2 for pt in bounds_wgs84):
            xs = [float(pt[0]) for pt in bounds_wgs84]
            ys = [float(pt[1]) for pt in bounds_wgs84]
            return [min(xs), min(ys), max(xs), max(ys)]
    return None


def make_folium_map(
    bounds_wgs84: Optional[Any] = None,
    overlays: Optional[List[Dict[str, Any]]] = None,
    geojson_layers: Optional[List[Dict[str, Any]]] = None,
    point_df: Optional[pd.DataFrame] = None,
    point_label: str = "FIRMS VIIRS Hotspots",
    height: int = 480,
) -> folium.Map:
    """Create a watermark-free light Esri Topo Folium map with raster/vector layers."""
    norm_b = normalize_bounds_wgs84(bounds_wgs84)
    if norm_b is not None:
        minx, miny, maxx, maxy = norm_b
        center = [(miny + maxy) / 2.0, (minx + maxx) / 2.0]
        zoom = 10
    else:
        center = [21.87, 86.36]  # Similipal default
        zoom = 9

    m = folium.Map(location=center, zoom_start=zoom, tiles=None, control_scale=True)
    folium.TileLayer(tiles=ESRI_TOPO_URL, attr=ESRI_TOPO_ATTR, name="Esri World Topo Map", max_zoom=19).add_to(m)
    folium.TileLayer(tiles=ESRI_STREET_URL, attr=ESRI_STREET_ATTR, name="Esri World Street Map", max_zoom=19, show=False).add_to(m)

    for ov in overlays or []:
        img = ov.get("image")
        ob = normalize_bounds_wgs84(ov.get("bounds_wgs84"))
        if img is None or ob is None:
            continue
        folium.raster_layers.ImageOverlay(
            image=img,
            bounds=[[ob[1], ob[0]], [ob[3], ob[2]]],
            name=ov.get("name", "Overlay"),
            opacity=float(ov.get("opacity", 0.85)),
            show=bool(ov.get("show", True)),
            interactive=False,
        ).add_to(m)

    for gl in geojson_layers or []:
        data = gl.get("data")
        if not data:
            continue
        color = gl.get("color", "#ff6a1a")
        folium.GeoJson(
            data,
            name=gl.get("name", "Vector Layer"),
            show=bool(gl.get("show", True)),
            style_function=lambda _f, c=color: {
                "color": c,
                "weight": 1.8,
                "fillColor": c,
                "fillOpacity": 0.22,
            },
        ).add_to(m)

    if point_df is not None and not point_df.empty and {"latitude", "longitude"}.issubset(point_df.columns):
        fg = folium.FeatureGroup(name=point_label, show=True)
        sample = point_df.iloc[:1500]  # cap marker count for smooth browser rendering
        for _, row in sample.iterrows():
            folium.CircleMarker(
                location=[float(row["latitude"]), float(row["longitude"])],
                radius=2.5,
                color="#ef4444",
                fill=True,
                fill_opacity=0.7,
                weight=0.5,
            ).add_to(fg)
        fg.add_to(m)

    if norm_b is not None:
        m.fit_bounds([[norm_b[1], norm_b[0]], [norm_b[3], norm_b[2]]])

    folium.LayerControl(collapsed=False).add_to(m)
    return m


def dark_plotly_layout(title: str, height: int = 320, yaxis_title: str = "") -> Dict[str, Any]:
    return dict(
        title=dict(text=title, font=dict(color="#eef2ef", size=14)),
        height=height,
        paper_bgcolor="#101613",
        plot_bgcolor="#080b0a",
        font=dict(color="#c7d4cc", size=11),
        margin=dict(l=48, r=20, t=42, b=42),
        xaxis=dict(gridcolor="rgba(148,173,158,0.14)"),
        yaxis=dict(title=yaxis_title, gridcolor="rgba(148,173,158,0.14)"),
        legend=dict(bgcolor="rgba(16,22,19,0.7)", bordercolor="rgba(148,173,158,0.2)"),
    )


def load_demo_workflows() -> List[Dict[str, Any]]:
    """Load genuine precomputed Similipal 2021 & 2023 snapshot workflows from ``demo_data/``."""
    out: List[Dict[str, Any]] = []
    for yr in ("2021", "2023"):
        d = DEMO_DATA_DIR / f"similipal_{yr}"
        mp = d / "assessment_manifest.json"
        if not mp.exists():
            continue
        m = json.loads(mp.read_text(encoding="utf-8"))
        arts: Dict[str, str] = {}
        for key, fname in [
            ("pre_rgb", "pre_rgb.webp"),
            ("post_rgb", "post_rgb.webp"),
            ("dnbr_png", "dnbr_overlay.webp"),
            ("dndvi_png", "dndvi_overlay.webp"),
            ("dndmi_png", "dndmi_overlay.webp"),
            ("severity_png", "severity_overlay.png"),
            ("pred_mask_png", "pred_mask_overlay.png"),
            ("refined_mask_png", "refined_mask_overlay.png"),
            ("refinement_diff_png", "refinement_diff_overlay.png"),
            ("globfire_geojson", "globfire_2021.geojson"),
            ("assessment_json", "assessment_manifest.json"),
            ("assessment_csv", "assessment_summary.csv"),
            ("refinement_accounting_csv", f"refinement_accounting_{yr}.csv"),
        ]:
            fp = d / fname
            if fp.exists():
                arts[key] = str(fp)
        out.append(
            {
                "id": m["id"],
                "name": m["name"],
                "season_id": m["season_id"],
                "season_label": m.get("season_label", yr),
                "year": yr,
                "bounds_wgs84": m.get("bbox_wgs84"),
                "summary": m,
                "artifacts": arts,
                "is_demo_snapshot": True,
            }
        )
    return out


def load_demo_phase2_qa() -> Dict[str, Any]:
    """Load already-committed Phase 2 QA summaries (zero rasters required)."""
    res: Dict[str, Any] = {}
    s2_qa = PHASE2_DIR / "s2_temporal_expansion" / "s2_post_export_qa_table.csv"
    firms_qa = FIRMS_DIR / "firms_qa_summary.json"
    gf_qa = GLOBFIRE_2023_DIR / "globfire_2023_tile_matches.json"
    if s2_qa.exists():
        res["s2_qa_df"] = pd.read_csv(s2_qa)
    if firms_qa.exists():
        res["firms_qa"] = json.loads(firms_qa.read_text(encoding="utf-8"))
    if gf_qa.exists():
        res["globfire_2023_matches"] = json.loads(gf_qa.read_text(encoding="utf-8"))
    return res


def load_demo_audit_summaries() -> Dict[str, Any]:
    """Load already-committed Module 2 & Module 3 independent scientific verification audits."""
    out: Dict[str, Any] = {}
    sev_md = BENCHMARKS_DIR / "burn_severity_audit" / "severity_audit_summary.md"
    veg_md = BENCHMARKS_DIR / "vegetation_change_audit" / "audit_summary.md"
    sev_csv = BENCHMARKS_DIR / "burn_severity_audit" / "severity_formula_verification.csv"
    veg_csv = BENCHMARKS_DIR / "vegetation_change_audit" / "index_formula_verification.csv"
    if sev_md.exists():
        out["severity_audit_md"] = sev_md.read_text(encoding="utf-8")
    if veg_md.exists():
        out["veg_audit_md"] = veg_md.read_text(encoding="utf-8")
    if sev_csv.exists():
        out["severity_formula_df"] = pd.read_csv(sev_csv)
    if veg_csv.exists():
        out["veg_formula_df"] = pd.read_csv(veg_csv)
    return out


def safe_list_workflows() -> List[Dict[str, Any]]:
    if DEMO_MODE:
        return []
    try:
        return [_rewrite_paths(w) for w in list_similipal_workflows()]
    except Exception:
        return []


def safe_list_veg() -> List[Dict[str, Any]]:
    if DEMO_MODE:
        return []
    try:
        return [_rewrite_paths(v) for v in list_veg_analyses()]
    except Exception:
        return []


def safe_list_severity() -> List[Dict[str, Any]]:
    if DEMO_MODE:
        return []
    try:
        return [_rewrite_paths(s) for s in list_severity_analyses()]
    except Exception:
        return []
