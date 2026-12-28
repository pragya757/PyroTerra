from __future__ import annotations

import re
import uuid
from pathlib import Path

from fastapi import HTTPException

from .config import ALLOWED_BOUNDARY_EXTS, ALLOWED_IMAGE_EXTS

_SAFE_NAME_RE = re.compile(r"[^A-Za-z0-9._-]+")


def sanitize_filename(original: str) -> str:
    base = Path(original or "upload").name
    cleaned = _SAFE_NAME_RE.sub("_", base).strip("._")
    return cleaned[:120] or "upload"


def validate_extension(filename: str, *, allow_boundary: bool = False) -> str:
    ext = Path(filename or "").suffix.lower()
    allowed = ALLOWED_IMAGE_EXTS | (ALLOWED_BOUNDARY_EXTS if allow_boundary else set())
    if ext not in allowed:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file extension '{ext}'. Allowed: {sorted(allowed)}",
        )
    return ext


def make_safe_storage_path(base_dir: Path, filename: str, prefix: str = "") -> Path:
    safe_base = sanitize_filename(filename)
    unique_name = f"{prefix}{uuid.uuid4().hex[:10]}_{safe_base}"
    dest = (base_dir / unique_name).resolve()
    base_resolved = base_dir.resolve()
    if not str(dest).startswith(str(base_resolved) + "/") and dest != base_resolved:
        raise HTTPException(status_code=400, detail="Invalid upload path rejected.")
    return dest


def resolve_under(base_dir: Path, relative_or_abs: str) -> Path:
    p = Path(relative_or_abs).resolve()
    base_resolved = base_dir.resolve()
    if not str(p).startswith(str(base_resolved) + "/"):
        raise HTTPException(status_code=403, detail="Access outside application storage is forbidden.")
    return p
