"""Portable runtime path resolution for PyroTerra deployment.

Resolves:
  1. Legacy absolute macOS paths stored inside historical ``pyroterra.db`` rows
     (e.g. ``/Users/pragya/Downloads/Papers major/wildfire_project/...``)
  2. Portable token paths produced by ``migrate_db_paths.py``
     (e.g. ``${STORAGE_DIR}/outputs/...``, ``${DATASETS_DIR}/...``, ``${V2_ROOT}/...``)
  3. Relative paths under the configured storage/data roots.

Never modifies source database files or datasets.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

DASHBOARD_DIR = Path(__file__).resolve().parent
BACKEND_DIR = DASHBOARD_DIR / "backend"
DEFAULT_PROJECT_ROOT = DASHBOARD_DIR.parent

# Known historical local prefix observed in pyroterra.db (936 / 936 occurrences)
LEGACY_PREFIXES: Tuple[str, ...] = (
    "/Users/pragya/Downloads/Papers major/wildfire_project/",
)


def get_runtime_roots() -> Dict[str, Path]:
    """Return runtime root directories configured via environment variables."""
    project_root = Path(os.environ.get("PYROTERRA_PROJECT_ROOT", str(DEFAULT_PROJECT_ROOT))).resolve()
    storage_dir = Path(os.environ.get("PYROTERRA_STORAGE_DIR", str(BACKEND_DIR / "storage"))).resolve()
    datasets_dir = Path(os.environ.get("PYROTERRA_DATASETS_DIR", str(project_root / "datasets"))).resolve()
    v2_root = Path(os.environ.get("PYROTERRA_V2_ROOT", str(project_root / "wildfire_v2"))).resolve()
    checkpoints_dir = Path(
        os.environ.get(
            "PYROTERRA_CHECKPOINTS_DIR",
            str(v2_root / "results" / "v29_model_training"),
        )
    ).resolve()
    return {
        "STORAGE_DIR": storage_dir,
        "DATASETS_DIR": datasets_dir,
        "V2_ROOT": v2_root,
        "CHECKPOINTS_DIR": checkpoints_dir,
        "PROJECT_ROOT": project_root,
    }


def _safe_join(root: Path, rel: str) -> Optional[Path]:
    """Join ``rel`` under ``root`` while blocking ``..`` path traversal."""
    clean = rel.lstrip("/").replace("\\", "/")
    candidate = (root / clean).resolve()
    root_res = root.resolve()
    if candidate == root_res or str(candidate).startswith(str(root_res) + "/"):
        return candidate
    return None


def resolve_portable_path(raw: Optional[str], roots: Optional[Dict[str, Path]] = None) -> Optional[Path]:
    """Translate any legacy absolute, tokenized, or relative path into the active environment's path."""
    if not raw or not isinstance(raw, str):
        return None
    rt = roots or get_runtime_roots()

    # 1. Tokenized portable paths (${STORAGE_DIR}/..., ${DATASETS_DIR}/..., etc.)
    for token in ("STORAGE_DIR", "CHECKPOINTS_DIR", "DATASETS_DIR", "V2_ROOT", "PROJECT_ROOT"):
        prefix = f"${{{token}}}/"
        if raw.startswith(prefix):
            return _safe_join(rt[token], raw[len(prefix) :])

    # 2. Legacy absolute paths from original dev machine
    for lp in LEGACY_PREFIXES:
        if raw.startswith(lp):
            rel = raw[len(lp) :]
            if rel.startswith("pyroterra_dashboard/backend/storage/"):
                return _safe_join(rt["STORAGE_DIR"], rel[len("pyroterra_dashboard/backend/storage/") :])
            if rel.startswith("wildfire_v2/results/v29_model_training/"):
                return _safe_join(rt["CHECKPOINTS_DIR"], rel[len("wildfire_v2/results/v29_model_training/") :])
            if rel.startswith("wildfire_v2/"):
                return _safe_join(rt["V2_ROOT"], rel[len("wildfire_v2/") :])
            if rel.startswith("datasets/"):
                return _safe_join(rt["DATASETS_DIR"], rel[len("datasets/") :])
            return _safe_join(rt["PROJECT_ROOT"], rel)

    # 3. Direct path if already valid on this host (restricted to configured roots)
    p = Path(raw)
    if p.is_absolute():
        p_res = p.resolve()
        for r in rt.values():
            r_res = r.resolve()
            if p_res == r_res or str(p_res).startswith(str(r_res) + "/"):
                return p_res
        return p_res if p_res.exists() else None

    # 4. Relative fallback under STORAGE_DIR
    return _safe_join(rt["STORAGE_DIR"], raw)


def resolve_checkpoint_path(model_rel_subpath: str, default_path: Path) -> Path:
    """Resolve a frozen model checkpoint supporting external ``PYROTERRA_CHECKPOINTS_DIR`` mounts."""
    env_dir = os.environ.get("PYROTERRA_CHECKPOINTS_DIR")
    if env_dir:
        candidate = _safe_join(Path(env_dir).resolve(), model_rel_subpath)
        if candidate is not None:
            return candidate
    return default_path


def rewrite_paths_recursive(obj: Any, roots: Optional[Dict[str, Path]] = None) -> Any:
    """Recursively rewrite path-valued strings inside DB artifact dicts/lists for portable reads."""
    rt = roots or get_runtime_roots()
    if isinstance(obj, dict):
        return {k: rewrite_paths_recursive(v, rt) for k, v in obj.items()}
    if isinstance(obj, list):
        return [rewrite_paths_recursive(v, rt) for v in obj]
    if isinstance(obj, str) and (obj.startswith("${") or any(obj.startswith(lp) for lp in LEGACY_PREFIXES)):
        resolved = resolve_portable_path(obj, rt)
        return str(resolved) if resolved is not None else obj
    return obj


def to_portable_token(raw: str) -> str:
    """Convert a legacy absolute local path into a portable ``${TOKEN}/...`` string."""
    for lp in LEGACY_PREFIXES:
        if raw.startswith(lp):
            rel = raw[len(lp) :]
            if rel.startswith("pyroterra_dashboard/backend/storage/"):
                return "${STORAGE_DIR}/" + rel[len("pyroterra_dashboard/backend/storage/") :]
            if rel.startswith("wildfire_v2/results/v29_model_training/"):
                return "${CHECKPOINTS_DIR}/" + rel[len("wildfire_v2/results/v29_model_training/") :]
            if rel.startswith("wildfire_v2/"):
                return "${V2_ROOT}/" + rel[len("wildfire_v2/") :]
            if rel.startswith("datasets/"):
                return "${DATASETS_DIR}/" + rel[len("datasets/") :]
            return "${PROJECT_ROOT}/" + rel
    return raw


def external_storage_summary() -> Dict[str, Any]:
    """Report active runtime root locations and whether each mounted path exists."""
    roots = get_runtime_roots()
    return {
        k: {
            "path": str(v),
            "exists": v.exists(),
            "env_override": os.environ.get(f"PYROTERRA_{k}") is not None,
        }
        for k, v in roots.items()
    }
