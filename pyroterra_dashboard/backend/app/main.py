from __future__ import annotations

import hmac
import json
import shutil
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional

import httpx
from fastapi import FastAPI, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse

from .config import (
    ALLOWED_ORIGINS,
    API_TOKEN,
    BENCHMARKS_DIR,
    MAX_UPLOAD_BYTES,
    OUTPUTS_DIR,
    PREVIEWS_DIR,
    PROCESSED_DIR,
    READ_ONLY_MODE,
    RESEARCH_PYTHON,
    STORAGE_DIR,
    UPLOADS_DIR,
    V2_ROOT,
)
from .db import (
    get_conn,
    get_job,
    get_project_detail,
    get_refinement,
    get_result,
    get_severity_analysis,
    get_similipal_workflow,
    get_upload,
    get_veg_analysis,
    init_db,
    list_projects,
    list_refinements,
    list_severity_analyses,
    list_similipal_workflows,
    list_veg_analyses,
    touch_project,
    update_job,
    utc_now,
)
from .geo_utils import (
    check_raster_area_coverage,
    compute_geometry_metrics_wgs84,
    extract_upload_metadata_and_preview,
    normalize_geometry_to_polygon_dict,
    preprocess_raster_file,
    sha256_file,
)
from .inference_service import evaluate_compatibility, start_inference_job
from .model_registry import list_models_public
from .refinement_service import (
    REFINEMENTS_DIR,
    list_refinement_sources,
    resolve_result_provenance,
    run_boundary_refinement,
)
from .report_service import generate_result_report_files
from .vegetation_change_service import (
    CHANGE_CLASSES,
    SENSOR_ADAPTERS,
    VEG_OUT_DIR,
    build_local_catalog,
    inspect_pixel_value,
    run_vegetation_analysis,
)
from .burn_severity_service import (
    REFERENCE_LABEL_AUDIT,
    SEV_OUT_DIR,
    SEVERITY_CLASSES,
    THRESHOLD_PRESETS,
    build_severity_catalog,
    compare_severity_analyses,
    inspect_severity_pixel,
    run_severity_analysis,
)
from .similipal_service import (
    SIM_OUT_DIR,
    build_similipal_inventory,
    run_similipal_workflow,
)
from .schemas import (
    CompatibilityRequest,
    ImageRole,
    InferenceRequest,
    PreprocessRequest,
    ProjectCreate,
    RefinementRequest,
    SeverityAnalysisCreate,
    SeverityCompareRequest,
    SimilipalWorkflowRequest,
    StudyAreaSave,
    UploadRoleUpdate,
    VegAnalysisCreate,
)
from .security import make_safe_storage_path, resolve_under, validate_extension

app = FastAPI(
    title="PyroTerra Geospatial API",
    version="2.0.0",
    description="Local full-stack backend for satellite upload, study-area selection, preprocessing, and frozen PyTorch wildfire model inference. Zero external API key required.",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def _security_guard_middleware(request: Request, call_next):
    path = request.url.path
    # Keep health endpoint and CORS preflight accessible for container health checks
    if path == "/api/v1/health" or request.method == "OPTIONS":
        return await call_next(request)
    if path.startswith("/api/"):
        if API_TOKEN:
            auth = request.headers.get("authorization", "")
            expected = f"Bearer {API_TOKEN}"
            if not hmac.compare_digest(auth, expected):
                return JSONResponse(
                    status_code=401,
                    content={"detail": "Unauthorized: valid Bearer token required."},
                )
        if READ_ONLY_MODE and request.method in {"POST", "PUT", "PATCH", "DELETE"}:
            if not path.endswith("/compare"):
                return JSONResponse(
                    status_code=403,
                    content={"detail": "Server is running in read-only demo mode (PYROTERRA_READ_ONLY=true)."},
                )
    return await call_next(request)


@app.on_event("startup")
def _startup() -> None:
    init_db()


@app.get("/api/v1/health")
def health() -> Dict[str, Any]:
    return {
        "status": "ok",
        "service": "PyroTerra Geospatial API",
        "version": "2.0.0",
        "api_key_required": bool(API_TOKEN),
        "auth_enabled": bool(API_TOKEN),
        "read_only": bool(READ_ONLY_MODE),
        "research_python_available": RESEARCH_PYTHON.exists(),
        "frozen_models": [m["id"] for m in list_models_public()],
        "storage_ready": STORAGE_DIR.exists(),
    }


@app.get("/api/v1/overview")
def overview() -> Dict[str, Any]:
    projects = list_projects()
    with get_conn() as conn:
        upload_count = conn.execute("SELECT COUNT(*) FROM uploads").fetchone()[0]
        georef_count = conn.execute("SELECT COUNT(*) FROM uploads WHERE is_georeferenced=1").fetchone()[0]
        job_count = conn.execute("SELECT COUNT(*) FROM jobs").fetchone()[0]
        completed_jobs = conn.execute("SELECT COUNT(*) FROM jobs WHERE status='completed'").fetchone()[0]
        result_count = conn.execute("SELECT COUNT(*) FROM results").fetchone()[0]
        total_burned_ha = conn.execute("SELECT COALESCE(SUM(burned_area_ha), 0) FROM results WHERE burned_area_ha IS NOT NULL").fetchone()[0]
        recent_jobs = [dict(r) for r in conn.execute("SELECT id, project_id, job_type, status, progress, message, duration_sec, created_utc FROM jobs ORDER BY created_utc DESC LIMIT 8").fetchall()]
        recent_results = [dict(r) for r in conn.execute("SELECT id, project_id, model_id, seed, burned_pixels, burned_pct_of_valid, burned_area_ha, has_reference_mask, created_utc FROM results ORDER BY created_utc DESC LIMIT 6").fetchall()]

    return {
        "api_key_required": False,
        "stats": {
            "projects": len(projects),
            "uploads": int(upload_count),
            "georeferenced_uploads": int(georef_count),
            "jobs": int(job_count),
            "completed_jobs": int(completed_jobs),
            "results": int(result_count),
            "total_predicted_burned_ha": round(float(total_burned_ha), 2),
        },
        "models": list_models_public(),
        "recent_jobs": recent_jobs,
        "recent_results": recent_results,
        "frozen_research_assets": [
            {"id": "cabuar", "name": "CaBuAr", "role": "Primary training benchmark", "available": (V2_ROOT / "configs/cabuar_harmonized_v1_norm_stats.json").exists()},
            {"id": "floga-v2", "name": "FLOGA V2", "role": "Historical unharmonized external baseline", "available": (V2_ROOT / "results/v29_external_validation_floga").exists()},
            {"id": "floga-harm-v1", "name": "FLOGA-Harmonized V1", "role": "PB N0500 corrected external benchmark", "available": (V2_ROOT / "results/stage1_finalization/floga_v1_freeze_manifest.json").exists()},
        ],
    }


@app.get("/api/v1/models")
def get_models() -> Dict[str, Any]:
    return {"models": list_models_public()}


# ---------------- Projects ----------------
@app.get("/api/v1/projects")
def api_list_projects() -> Dict[str, Any]:
    return {"projects": list_projects()}


@app.post("/api/v1/projects", status_code=201)
def api_create_project(body: ProjectCreate) -> Dict[str, Any]:
    pid = f"prj_{uuid.uuid4().hex[:10]}"
    now = utc_now()
    with get_conn() as conn:
        conn.execute(
            "INSERT INTO projects (id, name, description, created_utc, updated_utc) VALUES (?, ?, ?, ?, ?)",
            (pid, body.name.strip(), body.description.strip(), now, now),
        )
    return get_project_detail(pid) or {"id": pid}


@app.get("/api/v1/projects/{project_id}")
def api_get_project(project_id: str) -> Dict[str, Any]:
    p = get_project_detail(project_id)
    if not p:
        raise HTTPException(status_code=404, detail="Project not found.")
    # Attach coverage metrics between each georeferenced upload & study area
    area_geom = p["study_area"]["geometry"] if p.get("study_area") else None
    for u in p["uploads"]:
        u["coverage"] = check_raster_area_coverage(u["metadata"].get("bounds_wgs84"), area_geom)
        u["preview_url"] = f"/api/v1/uploads/{u['id']}/preview" if u.get("preview_path") else None
    return p


@app.delete("/api/v1/projects/{project_id}")
def api_delete_project(project_id: str) -> Dict[str, Any]:
    p = get_project_detail(project_id)
    if not p:
        raise HTTPException(status_code=404, detail="Project not found.")
    # Clean stored files owned by this project
    for u in p["uploads"]:
        for key in ("stored_path", "preview_path"):
            fp = u.get(key)
            if fp and Path(fp).exists():
                Path(fp).unlink(missing_ok=True)
    for res in p["results"]:
        out_dir = OUTPUTS_DIR / res["id"]
        if out_dir.exists():
            shutil.rmtree(out_dir, ignore_errors=True)
    with get_conn() as conn:
        conn.execute("DELETE FROM projects WHERE id=?", (project_id,))
    return {"deleted": True, "project_id": project_id}


# ---------------- Study Area ----------------
@app.put("/api/v1/projects/{project_id}/study-area")
def api_save_study_area(project_id: str, body: StudyAreaSave) -> Dict[str, Any]:
    if not get_project_detail(project_id):
        raise HTTPException(status_code=404, detail="Project not found.")
    try:
        geom = normalize_geometry_to_polygon_dict(body.geometry)
        metrics = compute_geometry_metrics_wgs84(geom)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid study-area geometry: {exc}")
    now = utc_now()
    aid = f"area_{uuid.uuid4().hex[:10]}"
    with get_conn() as conn:
        existing = conn.execute("SELECT id FROM study_areas WHERE project_id=?", (project_id,)).fetchone()
        if existing:
            conn.execute(
                """
                UPDATE study_areas
                SET name=?, geometry_geojson=?, bbox_json=?, area_ha=?, area_km2=?, crs=?, source=?, updated_utc=?
                WHERE project_id=?
                """,
                (body.name.strip(), json.dumps(geom), json.dumps(metrics["bbox"]), metrics["area_ha"], metrics["area_km2"], metrics["crs"], body.source, now, project_id),
            )
            aid = existing["id"]
        else:
            conn.execute(
                """
                INSERT INTO study_areas (id, project_id, name, geometry_geojson, bbox_json, area_ha, area_km2, crs, source, created_utc, updated_utc)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (aid, project_id, body.name.strip(), json.dumps(geom), json.dumps(metrics["bbox"]), metrics["area_ha"], metrics["area_km2"], metrics["crs"], body.source, now, now),
            )
    touch_project(project_id)
    return {
        "id": aid,
        "project_id": project_id,
        "name": body.name.strip(),
        "geometry": geom,
        "source": body.source,
        **metrics,
        "imagery_downloaded": False,
        "note": "Study area saved locally. Selecting an area does not automatically download satellite imagery.",
    }


@app.delete("/api/v1/projects/{project_id}/study-area")
def api_delete_study_area(project_id: str) -> Dict[str, Any]:
    with get_conn() as conn:
        conn.execute("DELETE FROM study_areas WHERE project_id=?", (project_id,))
    touch_project(project_id)
    return {"deleted": True, "project_id": project_id}


# Optional no-key geocoding proxy (graceful failure offline)
@app.get("/api/v1/geocode")
def api_geocode(q: str = Query(..., min_length=2, max_length=120)) -> Dict[str, Any]:
    try:
        with httpx.Client(timeout=6.0, headers={"User-Agent": "PyroTerra-Local-Research-App/2.0"}) as client:
            r = client.get("https://nominatim.openstreetmap.org/search", params={"q": q, "format": "json", "limit": 5})
            r.raise_for_status()
            items = [
                {"display_name": x["display_name"], "lat": float(x["lat"]), "lon": float(x["lon"])}
                for x in r.json()
            ]
            return {"results": items, "online": True}
    except Exception:
        return {"results": [], "online": False, "note": "Location lookup unavailable offline; pan/zoom manually or enter coordinates."}


# ---------------- Uploads ----------------
@app.post("/api/v1/projects/{project_id}/uploads", status_code=201)
async def api_upload_file(
    project_id: str,
    file: UploadFile = File(...),
    role: ImageRole = Form("single_scene"),
) -> Dict[str, Any]:
    if not get_project_detail(project_id):
        raise HTTPException(status_code=404, detail="Project not found.")
    ext = validate_extension(file.filename or "")
    dest = make_safe_storage_path(UPLOADS_DIR, file.filename or f"upload{ext}", prefix=f"{project_id}_")

    total = 0
    try:
        with dest.open("wb") as out_f:
            while True:
                chunk = await file.read(1024 * 1024)
                if not chunk:
                    break
                total += len(chunk)
                if total > MAX_UPLOAD_BYTES:
                    raise HTTPException(status_code=413, detail=f"File exceeds {MAX_UPLOAD_BYTES // (1024*1024)} MB upload limit.")
                out_f.write(chunk)
        if total == 0:
            raise HTTPException(status_code=400, detail="Uploaded file is empty.")

        uid = f"upl_{uuid.uuid4().hex[:10]}"
        preview_dest = PREVIEWS_DIR / f"{uid}.png"
        classification, is_georef, meta, val, prev_p = extract_upload_metadata_and_preview(dest, ext, preview_dest, role)
        digest = sha256_file(dest)
    except HTTPException:
        dest.unlink(missing_ok=True)
        raise
    except Exception as exc:
        dest.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail=f"Failed to read/validate uploaded image: {exc}")

    with get_conn() as conn:
        conn.execute(
            """
            INSERT INTO uploads (
                id, project_id, original_filename, stored_path, preview_path,
                file_ext, file_size_bytes, sha256, role, classification,
                is_georeferenced, metadata_json, validation_json, created_utc
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                uid, project_id, Path(file.filename or "upload").name, str(dest),
                str(prev_p) if prev_p else None, ext, total, digest, role,
                classification, int(is_georef), json.dumps(meta), json.dumps(val), utc_now(),
            ),
        )
    touch_project(project_id)
    u = get_upload(uid)
    assert u is not None
    u["preview_url"] = f"/api/v1/uploads/{uid}/preview" if u.get("preview_path") else None
    return u


@app.patch("/api/v1/uploads/{upload_id}")
def api_update_upload_role(upload_id: str, body: UploadRoleUpdate) -> Dict[str, Any]:
    u = get_upload(upload_id)
    if not u:
        raise HTTPException(status_code=404, detail="Upload not found.")
    with get_conn() as conn:
        conn.execute("UPDATE uploads SET role=? WHERE id=?", (body.role, upload_id))
    touch_project(u["project_id"])
    updated = get_upload(upload_id)
    assert updated is not None
    updated["preview_url"] = f"/api/v1/uploads/{upload_id}/preview" if updated.get("preview_path") else None
    return updated


@app.delete("/api/v1/uploads/{upload_id}")
def api_delete_upload(upload_id: str) -> Dict[str, Any]:
    u = get_upload(upload_id)
    if not u:
        raise HTTPException(status_code=404, detail="Upload not found.")
    for key in ("stored_path", "preview_path"):
        fp = u.get(key)
        if fp and Path(fp).exists():
            Path(fp).unlink(missing_ok=True)
    with get_conn() as conn:
        conn.execute("DELETE FROM uploads WHERE id=?", (upload_id,))
    touch_project(u["project_id"])
    return {"deleted": True, "upload_id": upload_id}


@app.get("/api/v1/uploads/{upload_id}/preview")
def api_upload_preview(upload_id: str):
    u = get_upload(upload_id)
    if not u or not u.get("preview_path"):
        raise HTTPException(status_code=404, detail="Preview unavailable.")
    p = resolve_under(PREVIEWS_DIR, u["preview_path"])
    if not p.exists():
        raise HTTPException(status_code=404, detail="Preview file missing.")
    return FileResponse(p, media_type="image/png")


@app.get("/api/v1/uploads/{upload_id}/download")
def api_upload_download(upload_id: str):
    u = get_upload(upload_id)
    if not u:
        raise HTTPException(status_code=404, detail="Upload not found.")
    base = PROCESSED_DIR if str(u["stored_path"]).startswith(str(PROCESSED_DIR.resolve())) else UPLOADS_DIR
    p = resolve_under(base, u["stored_path"])
    return FileResponse(p, filename=u["original_filename"])


# ---------------- Preprocessing ----------------
def _run_preprocess_job(job_id: str, project_id: str, req: PreprocessRequest) -> None:
    t0 = time.time()
    update_job(job_id, status="running", progress=15, message="Preparing raster preprocessing...", started_utc=utc_now())
    try:
        src_u = get_upload(req.upload_id)
        if not src_u:
            raise RuntimeError("Source upload not found.")
        if not src_u["is_georeferenced"]:
            raise RuntimeError("Cannot preprocess non-georeferenced visualization image (missing CRS/transform).")
        proj = get_project_detail(project_id)
        area_geom = proj["study_area"]["geometry"] if (req.clip_to_study_area and proj and proj.get("study_area")) else None
        align_path = None
        if req.align_to_upload_id:
            au = get_upload(req.align_to_upload_id)
            if not au:
                raise RuntimeError("Alignment reference upload not found.")
            align_path = Path(au["stored_path"])

        out_name = f"proc_{Path(src_u['original_filename']).stem}.tif"
        dest_p = make_safe_storage_path(PROCESSED_DIR, out_name, prefix=f"{project_id}_")
        update_job(job_id, progress=45, message="Applying clip/reproject/alignment (preserving original file)...")
        info = preprocess_raster_file(
            Path(src_u["stored_path"]),
            dest_p,
            study_area_wgs84=area_geom,
            target_crs=req.target_crs,
            align_to_path=align_path,
        )

        new_uid = f"upl_{uuid.uuid4().hex[:10]}"
        preview_dest = PREVIEWS_DIR / f"{new_uid}.png"
        classification, is_georef, meta, val, prev_p = extract_upload_metadata_and_preview(dest_p, ".tif", preview_dest, src_u["role"])
        val["preprocessing_operations"] = info["operations"]
        digest = sha256_file(dest_p)

        with get_conn() as conn:
            conn.execute(
                """
                INSERT INTO uploads (
                    id, project_id, original_filename, stored_path, preview_path,
                    file_ext, file_size_bytes, sha256, role, classification,
                    is_georeferenced, metadata_json, validation_json, created_utc
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    new_uid, project_id, out_name, str(dest_p),
                    str(prev_p) if prev_p else None, ".tif", dest_p.stat().st_size, digest, src_u["role"],
                    classification, int(is_georef), json.dumps(meta), json.dumps(val), utc_now(),
                ),
            )
        touch_project(project_id)
        update_job(
            job_id,
            status="completed",
            progress=100,
            message=f"Preprocessed copy created: {', '.join(info['operations'])}",
            output={"processed_upload_id": new_uid, "operations": info["operations"]},
            finished_utc=utc_now(),
            duration_sec=round(time.time() - t0, 2),
        )
    except Exception as exc:
        update_job(
            job_id,
            status="failed",
            progress=100,
            message="Preprocessing failed.",
            error_detail=str(exc),
            finished_utc=utc_now(),
            duration_sec=round(time.time() - t0, 2),
        )


@app.post("/api/v1/projects/{project_id}/preprocess", status_code=202)
def api_preprocess(project_id: str, req: PreprocessRequest) -> Dict[str, Any]:
    if not get_project_detail(project_id):
        raise HTTPException(status_code=404, detail="Project not found.")
    job_id = f"job_{uuid.uuid4().hex[:10]}"
    with get_conn() as conn:
        conn.execute(
            "INSERT INTO jobs (id, project_id, job_type, status, progress, message, params_json, created_utc) VALUES (?, ?, 'preprocess', 'queued', 0, 'Queued for preprocessing...', ?, ?)",
            (job_id, project_id, json.dumps(req.model_dump()), utc_now()),
        )
    threading.Thread(target=_run_preprocess_job, args=(job_id, project_id, req), daemon=True).start()
    return get_job(job_id) or {"id": job_id}


# ---------------- Model Compatibility & Inference ----------------
@app.post("/api/v1/projects/{project_id}/check-compatibility")
def api_check_compat(project_id: str, req: CompatibilityRequest, allow_band_order_fallback: bool = False) -> Dict[str, Any]:
    if not get_project_detail(project_id):
        raise HTTPException(status_code=404, detail="Project not found.")
    return evaluate_compatibility(req, allow_fallback=allow_band_order_fallback)


@app.post("/api/v1/projects/{project_id}/inference", status_code=202)
def api_run_inference(project_id: str, req: InferenceRequest) -> Dict[str, Any]:
    if not get_project_detail(project_id):
        raise HTTPException(status_code=404, detail="Project not found.")
    compat = evaluate_compatibility(req, allow_fallback=req.allow_band_order_fallback)
    if not compat["compatible"]:
        raise HTTPException(status_code=400, detail={"message": "Model input compatibility check failed.", "issues": compat["issues"]})
    job_id = start_inference_job(project_id, req)
    return get_job(job_id) or {"id": job_id}


# ---------------- Jobs & Results ----------------
@app.get("/api/v1/jobs/{job_id}")
def api_get_job(job_id: str) -> Dict[str, Any]:
    j = get_job(job_id)
    if not j:
        raise HTTPException(status_code=404, detail="Job not found.")
    return j


@app.get("/api/v1/results/{result_id}")
def api_get_result(result_id: str) -> Dict[str, Any]:
    r = get_result(result_id)
    if not r:
        raise HTTPException(status_code=404, detail="Result not found.")
    art = r["artifacts"]
    r["urls"] = {
        "predicted_mask_png": f"/api/v1/results/{result_id}/asset/predicted_mask_png",
        "confidence_png": f"/api/v1/results/{result_id}/asset/confidence_png",
        "reference_mask_png": f"/api/v1/results/{result_id}/asset/reference_mask_png" if art.get("reference_mask_png") else None,
        "predicted_mask_geojson": f"/api/v1/results/{result_id}/asset/predicted_mask_geojson" if art.get("predicted_mask_geojson") else None,
        "predicted_mask_tif": f"/api/v1/results/{result_id}/asset/predicted_mask_tif" if art.get("predicted_mask_tif") else None,
        "probability_map_tif": f"/api/v1/results/{result_id}/asset/probability_map_tif" if art.get("probability_map_tif") else None,
        "report_json": f"/api/v1/results/{result_id}/report/json",
        "report_csv": f"/api/v1/results/{result_id}/report/csv",
        "pre_fire_preview_url": art.get("pre_fire_preview_url"),
        "post_fire_preview_url": art.get("post_fire_preview_url"),
    }
    return r


@app.get("/api/v1/results/{result_id}/asset/{asset_key}")
def api_result_asset(result_id: str, asset_key: str):
    r = get_result(result_id)
    if not r:
        raise HTTPException(status_code=404, detail="Result not found.")
    allowed = {
        "predicted_mask_tif": ("image/tiff", f"{result_id}_predicted_mask.tif"),
        "probability_map_tif": ("image/tiff", f"{result_id}_probability_map.tif"),
        "predicted_mask_png": ("image/png", f"{result_id}_predicted_mask.png"),
        "confidence_png": ("image/png", f"{result_id}_confidence.png"),
        "reference_mask_png": ("image/png", f"{result_id}_reference_mask.png"),
        "predicted_mask_geojson": ("application/geo+json", f"{result_id}_burned_polygons.geojson"),
    }
    if asset_key not in allowed:
        raise HTTPException(status_code=400, detail="Unsupported asset key.")
    fp = r["artifacts"].get(asset_key)
    if not fp:
        raise HTTPException(status_code=404, detail="Asset not available for this result.")
    p = resolve_under(OUTPUTS_DIR, fp)
    if not p.exists():
        raise HTTPException(status_code=404, detail="Output file missing on disk.")
    media_type, dl_name = allowed[asset_key]
    return FileResponse(p, media_type=media_type, filename=dl_name)


@app.get("/api/v1/results/{result_id}/report/{fmt}")
def api_result_report(result_id: str, fmt: str):
    if fmt not in ("json", "csv"):
        raise HTTPException(status_code=400, detail="Format must be json or csv.")
    r = get_result(result_id)
    if not r:
        raise HTTPException(status_code=404, detail="Result not found.")
    proj = get_project_detail(r["project_id"])
    assert proj is not None
    paths = generate_result_report_files(proj, r)
    p = paths[fmt]
    mt = "application/json" if fmt == "json" else "text/csv"
    return FileResponse(p, media_type=mt, filename=p.name)


# ---------------- Benchmarks (Read-Only Frozen Val Cohort) ----------------
CABUAR_BENCH_DIR = BENCHMARKS_DIR / "cabuar_val_a1_a3_a5_a7"
_BENCH_ALLOWED = {
    "benchmark_summary.json": ("application/json", CABUAR_BENCH_DIR / "benchmark_summary.json"),
    "per_seed_metrics.csv": ("text/csv", CABUAR_BENCH_DIR / "per_seed_metrics.csv"),
    "per_event_metrics.csv": ("text/csv", CABUAR_BENCH_DIR / "per_event_metrics.csv"),
    "paired_statistical_tests.csv": ("text/csv", CABUAR_BENCH_DIR / "paired_statistical_tests.csv"),
    "model_ranking.csv": ("text/csv", CABUAR_BENCH_DIR / "model_ranking.csv"),
    "excluded_samples.csv": ("text/csv", CABUAR_BENCH_DIR / "excluded_samples.csv"),
    "verification_parity.csv": ("text/csv", CABUAR_BENCH_DIR / "verification_parity.csv"),
    "01_pooled_and_macro_pr_auc.png": ("image/png", CABUAR_BENCH_DIR / "figures" / "01_pooled_and_macro_pr_auc.png"),
    "02_dice_iou_precision_recall.png": ("image/png", CABUAR_BENCH_DIR / "figures" / "02_dice_iou_precision_recall.png"),
    "03_per_event_pr_auc_heatmap.png": ("image/png", CABUAR_BENCH_DIR / "figures" / "03_per_event_pr_auc_heatmap.png"),
    "04_paired_forest_plot.png": ("image/png", CABUAR_BENCH_DIR / "figures" / "04_paired_forest_plot.png"),
    "05_seed_stability_and_fpr.png": ("image/png", CABUAR_BENCH_DIR / "figures" / "05_seed_stability_and_fpr.png"),
}


@app.get("/api/v1/benchmarks/cabuar-val")
def api_get_cabuar_val_benchmark() -> Dict[str, Any]:
    p = CABUAR_BENCH_DIR / "benchmark_summary.json"
    if not p.exists():
        raise HTTPException(status_code=404, detail="CaBuAr validation-cohort benchmark not generated yet.")
    return json.loads(p.read_text())


@app.get("/api/v1/benchmarks/cabuar-val/artifact/{name}")
def api_get_cabuar_val_artifact(name: str):
    if name not in _BENCH_ALLOWED:
        raise HTTPException(status_code=404, detail="Unknown benchmark artifact.")
    mt, target = _BENCH_ALLOWED[name]
    p = resolve_under(CABUAR_BENCH_DIR, str(target))
    if not p.exists():
        raise HTTPException(status_code=404, detail="Benchmark artifact file missing.")
    return FileResponse(p, media_type=mt, filename=name)


# ---------------- Module 1: Burned-Area Boundary Refinement ----------------
def _attach_refinement_urls(rec: Dict[str, Any]) -> Dict[str, Any]:
    rid = rec["id"]
    art = rec["artifacts"]
    rec["urls"] = {
        "refined_mask_tif": f"/api/v1/refinements/{rid}/asset/refined_mask_tif",
        "refined_mask_geojson": f"/api/v1/refinements/{rid}/asset/refined_mask_geojson",
        "original_mask_png": f"/api/v1/refinements/{rid}/asset/original_mask_png",
        "refined_mask_png": f"/api/v1/refinements/{rid}/asset/refined_mask_png",
        "diff_overlay_png": f"/api/v1/refinements/{rid}/asset/diff_overlay_png",
        "metadata_json": f"/api/v1/refinements/{rid}/asset/metadata_json",
        "report_csv": f"/api/v1/refinements/{rid}/asset/report_csv",
        "pre_fire_preview_url": art.get("pre_fire_preview_url"),
        "post_fire_preview_url": art.get("post_fire_preview_url"),
        "reference_mask_png": art.get("reference_mask_png"),
    }
    rec["provenance"] = resolve_result_provenance(rec["source_result_id"])
    return rec


@app.get("/api/v1/refinements/sources")
def api_refinement_sources() -> Dict[str, Any]:
    return {"sources": list_refinement_sources()}


# ---------------- Full-Cohort Refinement Validation Experiment ----------------
REF_COHORT_DIR = BENCHMARKS_DIR / "refinement_val_cohort"
_REF_COHORT_ALLOWED = {
    "experiment_summary.json": ("application/json", REF_COHORT_DIR / "experiment_summary.json"),
    "sample_level_metrics.csv": ("text/csv", REF_COHORT_DIR / "sample_level_metrics.csv"),
    "event_level_metrics.csv": ("text/csv", REF_COHORT_DIR / "event_level_metrics.csv"),
    "config_summary.csv": ("text/csv", REF_COHORT_DIR / "config_summary.csv"),
    "config_summary_by_model.csv": ("text/csv", REF_COHORT_DIR / "config_summary_by_model.csv"),
    "paired_statistical_tests.csv": ("text/csv", REF_COHORT_DIR / "paired_statistical_tests.csv"),
    "small_burn_analysis.csv": ("text/csv", REF_COHORT_DIR / "small_burn_analysis.csv"),
    "selection_decisions.csv": ("text/csv", REF_COHORT_DIR / "selection_decisions.csv"),
    "excluded_samples.csv": ("text/csv", REF_COHORT_DIR / "excluded_samples.csv"),
    "dashboard_reproduction_check.json": ("application/json", REF_COHORT_DIR / "dashboard_reproduction_check.json"),
    "01_config_dice_iou_deltas.png": ("image/png", REF_COHORT_DIR / "figures" / "01_config_dice_iou_deltas.png"),
    "02_boundary_f1_tolerances.png": ("image/png", REF_COHORT_DIR / "figures" / "02_boundary_f1_tolerances.png"),
    "03_model_config_heatmap.png": ("image/png", REF_COHORT_DIR / "figures" / "03_model_config_heatmap.png"),
    "04_small_medium_large_impact.png": ("image/png", REF_COHORT_DIR / "figures" / "04_small_medium_large_impact.png"),
    "05_event_dice_forest_plot.png": ("image/png", REF_COHORT_DIR / "figures" / "05_event_dice_forest_plot.png"),
}


@app.get("/api/v1/refinements/cohort-experiment")
def api_get_refinement_cohort_experiment() -> Dict[str, Any]:
    p = REF_COHORT_DIR / "experiment_summary.json"
    if not p.exists():
        raise HTTPException(status_code=404, detail="Full-cohort refinement experiment summary not generated yet.")
    return json.loads(p.read_text())


@app.get("/api/v1/refinements/cohort-experiment/artifact/{name}")
def api_get_refinement_cohort_artifact(name: str):
    if name not in _REF_COHORT_ALLOWED:
        raise HTTPException(status_code=404, detail="Unknown refinement cohort artifact.")
    mt, target = _REF_COHORT_ALLOWED[name]
    p = resolve_under(REF_COHORT_DIR, str(target))
    if not p.exists():
        raise HTTPException(status_code=404, detail="Refinement cohort artifact missing on disk.")
    return FileResponse(p, media_type=mt, filename=name)


@app.get("/api/v1/refinements")
def api_list_refinements(
    project_id: Optional[str] = Query(default=None),
    source_result_id: Optional[str] = Query(default=None),
) -> Dict[str, Any]:
    return {"refinements": [_attach_refinement_urls(r) for r in list_refinements(project_id, source_result_id)]}


@app.post("/api/v1/refinements/run", status_code=201)
def api_run_refinement(req: RefinementRequest) -> Dict[str, Any]:
    try:
        rec = run_boundary_refinement(req.source_result_id, req.params, label=req.label)
        return _attach_refinement_urls(rec)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.get("/api/v1/refinements/{ref_id}")
def api_get_refinement(ref_id: str) -> Dict[str, Any]:
    r = get_refinement(ref_id)
    if not r:
        raise HTTPException(status_code=404, detail="Refinement run not found.")
    return _attach_refinement_urls(r)


@app.get("/api/v1/refinements/{ref_id}/asset/{asset_key}")
def api_refinement_asset(ref_id: str, asset_key: str):
    r = get_refinement(ref_id)
    if not r:
        raise HTTPException(status_code=404, detail="Refinement run not found.")
    allowed = {
        "refined_mask_tif": ("image/tiff", f"{ref_id}_refined_mask.tif"),
        "refined_mask_geojson": ("application/geo+json", f"{ref_id}_refined_polygons.geojson"),
        "original_mask_png": ("image/png", f"{ref_id}_original_mask.png"),
        "refined_mask_png": ("image/png", f"{ref_id}_refined_mask.png"),
        "diff_overlay_png": ("image/png", f"{ref_id}_diff_overlay.png"),
        "metadata_json": ("application/json", f"{ref_id}_metadata.json"),
        "report_csv": ("text/csv", f"{ref_id}_report.csv"),
    }
    if asset_key not in allowed:
        raise HTTPException(status_code=400, detail="Unsupported refinement asset key.")
    fp = r["artifacts"].get(asset_key)
    if not fp:
        raise HTTPException(status_code=404, detail="Refinement asset unavailable.")
    p = resolve_under(REFINEMENTS_DIR, fp)
    if not p.exists():
        raise HTTPException(status_code=404, detail="Refinement file missing on disk.")
    mt, fname = allowed[asset_key]
    return FileResponse(p, media_type=mt, filename=fname)


@app.delete("/api/v1/refinements/{ref_id}")
def api_delete_refinement(ref_id: str) -> Dict[str, Any]:
    r = get_refinement(ref_id)
    if not r:
        raise HTTPException(status_code=404, detail="Refinement run not found.")
    rdir = REFINEMENTS_DIR / ref_id
    if rdir.exists():
        shutil.rmtree(rdir, ignore_errors=True)
    with get_conn() as conn:
        conn.execute("DELETE FROM refinements WHERE id=?", (ref_id,))
    return {"deleted": True, "refinement_id": ref_id}


# ---------------- Module 2: Multi-Temporal Vegetation Change ----------------
def _attach_veg_urls(rec: Dict[str, Any]) -> Dict[str, Any]:
    aid = rec["id"]
    art = rec.get("artifacts") or {}
    rec["urls"] = {k: f"/api/v1/vegetation/analyses/{aid}/asset/{k}" for k in art.keys()}
    return rec


@app.get("/api/v1/vegetation/sources")
def api_veg_sources() -> Dict[str, Any]:
    return {
        "datasets": build_local_catalog(),
        "sensors": list(SENSOR_ADAPTERS.values()),
        "change_classes": CHANGE_CLASSES,
    }


@app.post("/api/v1/vegetation/analyses", status_code=201)
def api_create_veg_analysis(req: VegAnalysisCreate) -> Dict[str, Any]:
    try:
        return _attach_veg_urls(run_vegetation_analysis(req))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.get("/api/v1/vegetation/analyses")
def api_list_veg_analyses(project_id: Optional[str] = Query(default=None)) -> Dict[str, Any]:
    return {"analyses": [_attach_veg_urls(r) for r in list_veg_analyses(project_id)]}


@app.get("/api/v1/vegetation/analyses/{analysis_id}")
def api_get_veg_analysis(analysis_id: str) -> Dict[str, Any]:
    r = get_veg_analysis(analysis_id)
    if not r:
        raise HTTPException(status_code=404, detail="Vegetation analysis not found.")
    return _attach_veg_urls(r)


@app.get("/api/v1/vegetation/analyses/{analysis_id}/statistics")
def api_get_veg_statistics(analysis_id: str) -> Dict[str, Any]:
    r = get_veg_analysis(analysis_id)
    if not r:
        raise HTTPException(status_code=404, detail="Vegetation analysis not found.")
    s = r["summary"]
    return {"id": analysis_id, "timeline": s["timeline"], "diffs": s["diffs"], "change_classes": s["change_classes"], "recovery": s["recovery"]}


@app.get("/api/v1/vegetation/analyses/{analysis_id}/layers")
def api_get_veg_layers(analysis_id: str) -> Dict[str, Any]:
    raw = get_veg_analysis(analysis_id)
    if not raw:
        raise HTTPException(status_code=404, detail="Vegetation analysis not found.")
    r = _attach_veg_urls(raw)
    return {"id": analysis_id, "bounds_wgs84": r["bounds_wgs84"], "urls": r["urls"], "change_classes": CHANGE_CLASSES}


@app.get("/api/v1/vegetation/analyses/{analysis_id}/pixel")
def api_inspect_veg_pixel(analysis_id: str, lon: float = Query(...), lat: float = Query(...)) -> Dict[str, Any]:
    try:
        return inspect_pixel_value(analysis_id, lon, lat)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc))


@app.get("/api/v1/vegetation/analyses/{analysis_id}/asset/{asset_key}")
def api_veg_asset(analysis_id: str, asset_key: str):
    r = get_veg_analysis(analysis_id)
    if not r:
        raise HTTPException(status_code=404, detail="Vegetation analysis not found.")
    fp = (r.get("artifacts") or {}).get(asset_key)
    if not fp:
        raise HTTPException(status_code=404, detail=f"Asset '{asset_key}' unavailable.")
    p = resolve_under(VEG_OUT_DIR, fp)
    if not p.exists():
        raise HTTPException(status_code=404, detail="Asset file missing on disk.")
    ext = p.suffix.lower()
    mt = "image/tiff" if ext == ".tif" else ("image/png" if ext == ".png" else ("application/pdf" if ext == ".pdf" else ("text/csv" if ext == ".csv" else ("application/geo+json" if ext == ".geojson" else "application/json"))))
    return FileResponse(p, media_type=mt, filename=p.name)


@app.delete("/api/v1/vegetation/analyses/{analysis_id}")
def api_delete_veg_analysis(analysis_id: str) -> Dict[str, Any]:
    r = get_veg_analysis(analysis_id)
    if not r:
        raise HTTPException(status_code=404, detail="Vegetation analysis not found.")
    adir = VEG_OUT_DIR / analysis_id
    if adir.exists():
        shutil.rmtree(adir, ignore_errors=True)
    with get_conn() as conn:
        conn.execute("DELETE FROM vegetation_analyses WHERE id=?", (analysis_id,))
    return {"deleted": True, "analysis_id": analysis_id}


# ---------------- Module 3: Burn Severity Assessment ----------------
def _attach_sev_urls(rec: Dict[str, Any]) -> Dict[str, Any]:
    aid = rec["id"]
    art = rec.get("artifacts") or {}
    rec["urls"] = {k: f"/api/v1/severity/analyses/{aid}/asset/{k}" for k in art.keys()}
    return rec


@app.get("/api/v1/severity/sources")
def api_sev_sources() -> Dict[str, Any]:
    return {
        "datasets": build_severity_catalog(),
        "sensors": list(SENSOR_ADAPTERS.values()),
        "severity_classes": SEVERITY_CLASSES,
        "threshold_presets": THRESHOLD_PRESETS,
        "reference_label_audit": REFERENCE_LABEL_AUDIT,
    }


@app.get("/api/v1/severity/dataset-compatibility")
def api_sev_dataset_compatibility() -> Dict[str, Any]:
    csv_p = BENCHMARKS_DIR / "burn_severity_audit" / "severity_dataset_compatibility.csv"
    rows: List[Dict[str, str]] = []
    if csv_p.exists():
        import csv as _csv
        with csv_p.open() as f:
            rows = list(_csv.DictReader(f))
    return {"reference_label_audit": REFERENCE_LABEL_AUDIT, "rows": rows}


@app.post("/api/v1/severity/analyses", status_code=201)
def api_create_sev_analysis(req: SeverityAnalysisCreate) -> Dict[str, Any]:
    try:
        return _attach_sev_urls(run_severity_analysis(req))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.get("/api/v1/severity/analyses")
def api_list_sev_analyses(
    project_id: Optional[str] = Query(default=None),
    event_id: Optional[str] = Query(default=None),
) -> Dict[str, Any]:
    return {"analyses": [_attach_sev_urls(r) for r in list_severity_analyses(project_id, event_id)]}


@app.post("/api/v1/severity/analyses/compare")
def api_compare_sev_analyses(req: SeverityCompareRequest) -> Dict[str, Any]:
    try:
        return compare_severity_analyses(req.analysis_ids)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.get("/api/v1/severity/analyses/{analysis_id}")
def api_get_sev_analysis(analysis_id: str) -> Dict[str, Any]:
    r = get_severity_analysis(analysis_id)
    if not r:
        raise HTTPException(status_code=404, detail="Burn severity analysis not found.")
    return _attach_sev_urls(r)


@app.get("/api/v1/severity/analyses/{analysis_id}/statistics")
def api_get_sev_statistics(analysis_id: str) -> Dict[str, Any]:
    r = get_severity_analysis(analysis_id)
    if not r:
        raise HTTPException(status_code=404, detail="Burn severity analysis not found.")
    s = r["summary"]
    return {
        "id": analysis_id,
        "event_id": s["event_id"],
        "sensor": s["sensor"],
        "indices": s["indices"],
        "classes": s["classes"],
        "area_summary": s["area_summary"],
        "dnbr_histogram": s["dnbr_histogram"],
        "reference_validation": s["reference_validation"],
    }


@app.get("/api/v1/severity/analyses/{analysis_id}/layers")
def api_get_sev_layers(analysis_id: str) -> Dict[str, Any]:
    raw = get_severity_analysis(analysis_id)
    if not raw:
        raise HTTPException(status_code=404, detail="Burn severity analysis not found.")
    r = _attach_sev_urls(raw)
    return {
        "id": analysis_id,
        "bounds_wgs84": r["bounds_wgs84"],
        "urls": r["urls"],
        "severity_classes": SEVERITY_CLASSES,
        "thresholds": r["summary"]["thresholds"],
    }


@app.get("/api/v1/severity/analyses/{analysis_id}/pixel")
def api_inspect_sev_pixel(analysis_id: str, lon: float = Query(...), lat: float = Query(...)) -> Dict[str, Any]:
    try:
        return inspect_severity_pixel(analysis_id, lon, lat)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc))


@app.get("/api/v1/severity/analyses/{analysis_id}/asset/{asset_key}")
def api_sev_asset(analysis_id: str, asset_key: str):
    r = get_severity_analysis(analysis_id)
    if not r:
        raise HTTPException(status_code=404, detail="Burn severity analysis not found.")
    fp = (r.get("artifacts") or {}).get(asset_key)
    if not fp:
        raise HTTPException(status_code=404, detail=f"Asset '{asset_key}' unavailable.")
    p = resolve_under(SEV_OUT_DIR, fp)
    if not p.exists():
        raise HTTPException(status_code=404, detail="Asset file missing on disk.")
    ext = p.suffix.lower()
    mt = (
        "image/tiff" if ext == ".tif"
        else ("image/png" if ext == ".png"
        else ("application/pdf" if ext == ".pdf"
        else ("text/csv" if ext == ".csv"
        else ("application/geo+json" if ext == ".geojson"
        else ("text/markdown" if ext == ".md"
        else "application/json")))))
    )
    return FileResponse(p, media_type=mt, filename=p.name)


@app.delete("/api/v1/severity/analyses/{analysis_id}")
def api_delete_sev_analysis(analysis_id: str) -> Dict[str, Any]:
    r = get_severity_analysis(analysis_id)
    if not r:
        raise HTTPException(status_code=404, detail="Burn severity analysis not found.")
    adir = SEV_OUT_DIR / analysis_id
    if adir.exists():
        shutil.rmtree(adir, ignore_errors=True)
    with get_conn() as conn:
        conn.execute("DELETE FROM burn_severity_analyses WHERE id=?", (analysis_id,))
    return {"deleted": True, "analysis_id": analysis_id}


# ---------------- Unified Similipal Hub (7 Capabilities / 14 Steps) ----------------
def _attach_sim_urls(rec: Dict[str, Any]) -> Dict[str, Any]:
    wid = rec["id"]
    art = rec.get("artifacts") or {}
    rec["urls"] = {k: f"/api/v1/similipal/workflows/{wid}/asset/{k}" for k in art.keys()}
    return rec


@app.get("/api/v1/similipal/inventory")
def api_similipal_inventory() -> Dict[str, Any]:
    return build_similipal_inventory()


@app.post("/api/v1/similipal/workflows/run", status_code=201)
def api_run_similipal_workflow(req: SimilipalWorkflowRequest) -> Dict[str, Any]:
    try:
        rec = run_similipal_workflow(
            name=req.name,
            season_id=req.season_id,
            model_id=req.model_id,
            seed=req.seed,
            bbox_wgs84=req.bbox_wgs84,
            tile_stride=req.tile_stride,
            threshold_override=req.threshold_override,
            refinement_params=req.refinement_params,
        )
        return _attach_sim_urls(rec)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.get("/api/v1/similipal/workflows")
def api_list_similipal_workflows(season_id: Optional[str] = Query(default=None)) -> Dict[str, Any]:
    return {"workflows": [_attach_sim_urls(r) for r in list_similipal_workflows(season_id)]}


@app.get("/api/v1/similipal/workflows/{wf_id}")
def api_get_similipal_workflow(wf_id: str) -> Dict[str, Any]:
    r = get_similipal_workflow(wf_id)
    if not r:
        raise HTTPException(status_code=404, detail="Similipal workflow not found.")
    return _attach_sim_urls(r)


@app.get("/api/v1/similipal/workflows/{wf_id}/asset/{asset_key}")
def api_similipal_asset(wf_id: str, asset_key: str):
    r = get_similipal_workflow(wf_id)
    if not r:
        raise HTTPException(status_code=404, detail="Similipal workflow not found.")
    fp = (r.get("artifacts") or {}).get(asset_key)
    if not fp:
        raise HTTPException(status_code=404, detail=f"Asset '{asset_key}' unavailable.")
    p = Path(fp).resolve()
    # Allow serving linked M3 GeoTIFFs strictly inside OUTPUTS_DIR as well as SIM_OUT_DIR
    if not str(p).startswith(str(OUTPUTS_DIR.resolve())) or not p.exists():
        raise HTTPException(status_code=404, detail="Asset missing or outside allowed storage.")
    ext = p.suffix.lower()
    mt = (
        "image/tiff" if ext == ".tif"
        else ("image/png" if ext == ".png"
        else ("application/pdf" if ext == ".pdf"
        else ("text/csv" if ext == ".csv"
        else ("application/geo+json" if ext == ".geojson"
        else "application/json"))))
    )
    return FileResponse(p, media_type=mt, filename=f"{wf_id}_{p.name}")


@app.delete("/api/v1/similipal/workflows/{wf_id}")
def api_delete_similipal_workflow(wf_id: str) -> Dict[str, Any]:
    r = get_similipal_workflow(wf_id)
    if not r:
        raise HTTPException(status_code=404, detail="Similipal workflow not found.")
    wdir = SIM_OUT_DIR / wf_id
    if wdir.exists():
        shutil.rmtree(wdir, ignore_errors=True)
    with get_conn() as conn:
        conn.execute("DELETE FROM similipal_workflows WHERE id=?", (wf_id,))
    return {"deleted": True, "workflow_id": wf_id}


@app.exception_handler(Exception)
async def _unhandled_exception_handler(_, exc: Exception):
    return JSONResponse(status_code=500, content={"detail": f"Internal server error: {type(exc).__name__}"})
