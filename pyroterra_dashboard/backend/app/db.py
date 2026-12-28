from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from typing import Any, Dict, Iterator, List, Optional

from .config import DB_PATH


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


@contextmanager
def get_conn() -> Iterator[sqlite3.Connection]:
    conn = sqlite3.connect(str(DB_PATH), timeout=30.0)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    conn.execute("PRAGMA journal_mode = WAL;")
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_db() -> None:
    with get_conn() as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS projects (
                id TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                description TEXT DEFAULT '',
                created_utc TEXT NOT NULL,
                updated_utc TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS study_areas (
                id TEXT PRIMARY KEY,
                project_id TEXT NOT NULL UNIQUE,
                name TEXT NOT NULL,
                geometry_geojson TEXT NOT NULL,
                bbox_json TEXT NOT NULL,
                area_ha REAL NOT NULL,
                area_km2 REAL NOT NULL,
                crs TEXT NOT NULL DEFAULT 'EPSG:4326',
                source TEXT NOT NULL DEFAULT 'drawn',
                created_utc TEXT NOT NULL,
                updated_utc TEXT NOT NULL,
                FOREIGN KEY(project_id) REFERENCES projects(id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS uploads (
                id TEXT PRIMARY KEY,
                project_id TEXT NOT NULL,
                original_filename TEXT NOT NULL,
                stored_path TEXT NOT NULL,
                preview_path TEXT,
                file_ext TEXT NOT NULL,
                file_size_bytes INTEGER NOT NULL,
                sha256 TEXT NOT NULL,
                role TEXT NOT NULL,
                classification TEXT NOT NULL,
                is_georeferenced INTEGER NOT NULL,
                metadata_json TEXT NOT NULL,
                validation_json TEXT NOT NULL,
                created_utc TEXT NOT NULL,
                FOREIGN KEY(project_id) REFERENCES projects(id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS jobs (
                id TEXT PRIMARY KEY,
                project_id TEXT NOT NULL,
                job_type TEXT NOT NULL,
                status TEXT NOT NULL,
                progress INTEGER NOT NULL DEFAULT 0,
                message TEXT DEFAULT '',
                error_detail TEXT,
                params_json TEXT NOT NULL,
                output_json TEXT,
                created_utc TEXT NOT NULL,
                started_utc TEXT,
                finished_utc TEXT,
                duration_sec REAL,
                FOREIGN KEY(project_id) REFERENCES projects(id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS results (
                id TEXT PRIMARY KEY,
                project_id TEXT NOT NULL,
                job_id TEXT NOT NULL,
                model_id TEXT NOT NULL,
                seed INTEGER NOT NULL,
                threshold_used REAL NOT NULL,
                burned_pixels INTEGER NOT NULL,
                valid_pixels INTEGER NOT NULL,
                burned_pct_of_valid REAL NOT NULL,
                burned_area_ha REAL,
                has_reference_mask INTEGER NOT NULL DEFAULT 0,
                metrics_json TEXT,
                artifacts_json TEXT NOT NULL,
                bounds_wgs84_json TEXT,
                created_utc TEXT NOT NULL,
                FOREIGN KEY(project_id) REFERENCES projects(id) ON DELETE CASCADE,
                FOREIGN KEY(job_id) REFERENCES jobs(id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS refinements (
                id TEXT PRIMARY KEY,
                project_id TEXT NOT NULL,
                source_result_id TEXT NOT NULL,
                model_id TEXT NOT NULL,
                seed INTEGER NOT NULL,
                params_json TEXT NOT NULL,
                stats_json TEXT NOT NULL,
                metrics_json TEXT,
                artifacts_json TEXT NOT NULL,
                bounds_wgs84_json TEXT,
                has_reference_mask INTEGER NOT NULL DEFAULT 0,
                created_utc TEXT NOT NULL,
                FOREIGN KEY(project_id) REFERENCES projects(id) ON DELETE CASCADE,
                FOREIGN KEY(source_result_id) REFERENCES results(id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS vegetation_analyses (
                id TEXT PRIMARY KEY,
                project_id TEXT,
                name TEXT NOT NULL,
                dataset_id TEXT NOT NULL,
                sensor TEXT NOT NULL,
                status TEXT NOT NULL,
                config_json TEXT NOT NULL,
                summary_json TEXT,
                artifacts_json TEXT,
                bounds_wgs84_json TEXT,
                error_detail TEXT,
                created_utc TEXT NOT NULL,
                updated_utc TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS burn_severity_analyses (
                id TEXT PRIMARY KEY,
                project_id TEXT,
                name TEXT NOT NULL,
                event_id TEXT NOT NULL,
                dataset_id TEXT NOT NULL,
                sensor TEXT NOT NULL,
                status TEXT NOT NULL,
                config_json TEXT NOT NULL,
                summary_json TEXT,
                artifacts_json TEXT,
                bounds_wgs84_json TEXT,
                error_detail TEXT,
                created_utc TEXT NOT NULL,
                updated_utc TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS similipal_workflows (
                id TEXT PRIMARY KEY,
                season_id TEXT NOT NULL,
                name TEXT NOT NULL,
                status TEXT NOT NULL,
                config_json TEXT NOT NULL,
                summary_json TEXT,
                artifacts_json TEXT,
                bounds_wgs84_json TEXT,
                error_detail TEXT,
                created_utc TEXT NOT NULL,
                updated_utc TEXT NOT NULL
            );
            """
        )


def _row_to_upload(r: sqlite3.Row) -> Dict[str, Any]:
    d = dict(r)
    d["is_georeferenced"] = bool(d["is_georeferenced"])
    d["metadata"] = json.loads(d.pop("metadata_json"))
    d["validation"] = json.loads(d.pop("validation_json"))
    return d


def _row_to_area(r: sqlite3.Row) -> Dict[str, Any]:
    d = dict(r)
    d["geometry"] = json.loads(d.pop("geometry_geojson"))
    d["bbox"] = json.loads(d.pop("bbox_json"))
    return d


def _row_to_job(r: sqlite3.Row) -> Dict[str, Any]:
    d = dict(r)
    d["params"] = json.loads(d.pop("params_json"))
    d["output"] = json.loads(d.pop("output_json")) if d["output_json"] else None
    return d


def _row_to_result(r: sqlite3.Row) -> Dict[str, Any]:
    d = dict(r)
    d["has_reference_mask"] = bool(d["has_reference_mask"])
    d["metrics"] = json.loads(d.pop("metrics_json")) if d["metrics_json"] else None
    d["artifacts"] = json.loads(d.pop("artifacts_json"))
    d["bounds_wgs84"] = json.loads(d.pop("bounds_wgs84_json")) if d["bounds_wgs84_json"] else None
    return d


def list_projects() -> List[Dict[str, Any]]:
    with get_conn() as conn:
        rows = conn.execute("SELECT * FROM projects ORDER BY updated_utc DESC").fetchall()
        out = []
        for r in rows:
            p = dict(r)
            p["upload_count"] = conn.execute("SELECT COUNT(*) FROM uploads WHERE project_id=?", (p["id"],)).fetchone()[0]
            p["job_count"] = conn.execute("SELECT COUNT(*) FROM jobs WHERE project_id=?", (p["id"],)).fetchone()[0]
            p["result_count"] = conn.execute("SELECT COUNT(*) FROM results WHERE project_id=?", (p["id"],)).fetchone()[0]
            area = conn.execute("SELECT area_ha, area_km2, name FROM study_areas WHERE project_id=?", (p["id"],)).fetchone()
            p["study_area_summary"] = dict(area) if area else None
            out.append(p)
        return out


def get_project_detail(project_id: str) -> Optional[Dict[str, Any]]:
    with get_conn() as conn:
        row = conn.execute("SELECT * FROM projects WHERE id=?", (project_id,)).fetchone()
        if not row:
            return None
        p = dict(row)
        area = conn.execute("SELECT * FROM study_areas WHERE project_id=?", (project_id,)).fetchone()
        uploads = conn.execute("SELECT * FROM uploads WHERE project_id=? ORDER BY created_utc DESC", (project_id,)).fetchall()
        jobs = conn.execute("SELECT * FROM jobs WHERE project_id=? ORDER BY created_utc DESC", (project_id,)).fetchall()
        results = conn.execute("SELECT * FROM results WHERE project_id=? ORDER BY created_utc DESC", (project_id,)).fetchall()
        p["study_area"] = _row_to_area(area) if area else None
        p["uploads"] = [_row_to_upload(u) for u in uploads]
        p["jobs"] = [_row_to_job(j) for j in jobs]
        p["results"] = [_row_to_result(res) for res in results]
        return p


def get_upload(upload_id: str) -> Optional[Dict[str, Any]]:
    with get_conn() as conn:
        row = conn.execute("SELECT * FROM uploads WHERE id=?", (upload_id,)).fetchone()
        return _row_to_upload(row) if row else None


def get_job(job_id: str) -> Optional[Dict[str, Any]]:
    with get_conn() as conn:
        row = conn.execute("SELECT * FROM jobs WHERE id=?", (job_id,)).fetchone()
        return _row_to_job(row) if row else None


def get_result(result_id: str) -> Optional[Dict[str, Any]]:
    with get_conn() as conn:
        row = conn.execute("SELECT * FROM results WHERE id=?", (result_id,)).fetchone()
        return _row_to_result(row) if row else None


def _row_to_refinement(r: sqlite3.Row) -> Dict[str, Any]:
    d = dict(r)
    d["has_reference_mask"] = bool(d["has_reference_mask"])
    d["params"] = json.loads(d.pop("params_json"))
    d["stats"] = json.loads(d.pop("stats_json"))
    d["metrics"] = json.loads(d.pop("metrics_json")) if d["metrics_json"] else None
    d["artifacts"] = json.loads(d.pop("artifacts_json"))
    d["bounds_wgs84"] = json.loads(d.pop("bounds_wgs84_json")) if d["bounds_wgs84_json"] else None
    return d


def list_refinements(project_id: Optional[str] = None, source_result_id: Optional[str] = None) -> List[Dict[str, Any]]:
    q = "SELECT * FROM refinements"
    clauses, vals = [], []
    if project_id:
        clauses.append("project_id=?")
        vals.append(project_id)
    if source_result_id:
        clauses.append("source_result_id=?")
        vals.append(source_result_id)
    if clauses:
        q += " WHERE " + " AND ".join(clauses)
    q += " ORDER BY created_utc DESC"
    with get_conn() as conn:
        return [_row_to_refinement(r) for r in conn.execute(q, vals).fetchall()]


def get_refinement(ref_id: str) -> Optional[Dict[str, Any]]:
    with get_conn() as conn:
        row = conn.execute("SELECT * FROM refinements WHERE id=?", (ref_id,)).fetchone()
        return _row_to_refinement(row) if row else None


def _row_to_veg(r: sqlite3.Row) -> Dict[str, Any]:
    d = dict(r)
    d["config"] = json.loads(d.pop("config_json"))
    d["summary"] = json.loads(d.pop("summary_json")) if d["summary_json"] else None
    d["artifacts"] = json.loads(d.pop("artifacts_json")) if d["artifacts_json"] else {}
    d["bounds_wgs84"] = json.loads(d.pop("bounds_wgs84_json")) if d["bounds_wgs84_json"] else None
    return d


def list_veg_analyses(project_id: Optional[str] = None) -> List[Dict[str, Any]]:
    q = "SELECT * FROM vegetation_analyses"
    vals: List[Any] = []
    if project_id:
        q += " WHERE project_id=?"
        vals.append(project_id)
    q += " ORDER BY created_utc DESC"
    with get_conn() as conn:
        return [_row_to_veg(r) for r in conn.execute(q, vals).fetchall()]


def get_veg_analysis(analysis_id: str) -> Optional[Dict[str, Any]]:
    with get_conn() as conn:
        row = conn.execute("SELECT * FROM vegetation_analyses WHERE id=?", (analysis_id,)).fetchone()
        return _row_to_veg(row) if row else None


def _row_to_severity(r: sqlite3.Row) -> Dict[str, Any]:
    d = dict(r)
    d["config"] = json.loads(d.pop("config_json"))
    d["summary"] = json.loads(d.pop("summary_json")) if d["summary_json"] else None
    d["artifacts"] = json.loads(d.pop("artifacts_json")) if d["artifacts_json"] else {}
    d["bounds_wgs84"] = json.loads(d.pop("bounds_wgs84_json")) if d["bounds_wgs84_json"] else None
    return d


def list_severity_analyses(project_id: Optional[str] = None, event_id: Optional[str] = None) -> List[Dict[str, Any]]:
    q = "SELECT * FROM burn_severity_analyses"
    clauses, vals = [], []
    if project_id:
        clauses.append("project_id=?")
        vals.append(project_id)
    if event_id:
        clauses.append("event_id=?")
        vals.append(event_id)
    if clauses:
        q += " WHERE " + " AND ".join(clauses)
    q += " ORDER BY created_utc DESC"
    with get_conn() as conn:
        return [_row_to_severity(r) for r in conn.execute(q, vals).fetchall()]


def get_severity_analysis(analysis_id: str) -> Optional[Dict[str, Any]]:
    with get_conn() as conn:
        row = conn.execute("SELECT * FROM burn_severity_analyses WHERE id=?", (analysis_id,)).fetchone()
        return _row_to_severity(row) if row else None


def _row_to_similipal(r: sqlite3.Row) -> Dict[str, Any]:
    d = dict(r)
    d["config"] = json.loads(d.pop("config_json"))
    d["summary"] = json.loads(d.pop("summary_json")) if d["summary_json"] else None
    d["artifacts"] = json.loads(d.pop("artifacts_json")) if d["artifacts_json"] else {}
    d["bounds_wgs84"] = json.loads(d.pop("bounds_wgs84_json")) if d["bounds_wgs84_json"] else None
    return d


def list_similipal_workflows(season_id: Optional[str] = None) -> List[Dict[str, Any]]:
    q = "SELECT * FROM similipal_workflows"
    vals: List[Any] = []
    if season_id:
        q += " WHERE season_id=?"
        vals.append(season_id)
    q += " ORDER BY created_utc DESC"
    with get_conn() as conn:
        return [_row_to_similipal(r) for r in conn.execute(q, vals).fetchall()]


def get_similipal_workflow(wf_id: str) -> Optional[Dict[str, Any]]:
    with get_conn() as conn:
        row = conn.execute("SELECT * FROM similipal_workflows WHERE id=?", (wf_id,)).fetchone()
        return _row_to_similipal(row) if row else None


def touch_project(project_id: str) -> None:
    with get_conn() as conn:
        conn.execute("UPDATE projects SET updated_utc=? WHERE id=?", (utc_now(), project_id))


def update_job(
    job_id: str,
    *,
    status: Optional[str] = None,
    progress: Optional[int] = None,
    message: Optional[str] = None,
    error_detail: Optional[str] = None,
    output: Optional[Dict[str, Any]] = None,
    started_utc: Optional[str] = None,
    finished_utc: Optional[str] = None,
    duration_sec: Optional[float] = None,
) -> None:
    sets, vals = [], []
    for k, v in (
        ("status", status),
        ("progress", progress),
        ("message", message),
        ("error_detail", error_detail),
        ("started_utc", started_utc),
        ("finished_utc", finished_utc),
        ("duration_sec", duration_sec),
    ):
        if v is not None:
            sets.append(f"{k}=?")
            vals.append(v)
    if output is not None:
        sets.append("output_json=?")
        vals.append(json.dumps(output))
    if not sets:
        return
    vals.append(job_id)
    with get_conn() as conn:
        conn.execute(f"UPDATE jobs SET {', '.join(sets)} WHERE id=?", vals)
