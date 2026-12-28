from __future__ import annotations

from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parents[1]
DASHBOARD_DIR = BACKEND_DIR.parent
PROJECT_ROOT = DASHBOARD_DIR.parent  # wildfire_project/ (READ-ONLY reference!)
RESEARCH_PYTHON = PROJECT_ROOT / ".venv" / "bin" / "python"
V2_ROOT = PROJECT_ROOT / "wildfire_v2"

STORAGE_DIR = BACKEND_DIR / "storage"
UPLOADS_DIR = STORAGE_DIR / "uploads"
PROCESSED_DIR = STORAGE_DIR / "processed"
PREVIEWS_DIR = STORAGE_DIR / "previews"
OUTPUTS_DIR = STORAGE_DIR / "outputs"
REPORTS_DIR = STORAGE_DIR / "reports"
BENCHMARKS_DIR = STORAGE_DIR / "benchmarks"
DB_PATH = STORAGE_DIR / "pyroterra.db"

for _d in (STORAGE_DIR, UPLOADS_DIR, PROCESSED_DIR, PREVIEWS_DIR, OUTPUTS_DIR, REPORTS_DIR, BENCHMARKS_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# Security & upload limits
MAX_UPLOAD_BYTES = 250 * 1024 * 1024  # 250 MB per file
ALLOWED_IMAGE_EXTS = {".tif", ".tiff", ".jpg", ".jpeg", ".png", ".npz"}
ALLOWED_BOUNDARY_EXTS = {".geojson", ".json"}

CANONICAL_S2_9 = ("B02", "B03", "B04", "B05", "B06", "B07", "B8A", "B11", "B12")
SPEC_NORM_PATH = V2_ROOT / "configs" / "cabuar_harmonized_v1_norm_stats.json"
TER_NORM_PATH = V2_ROOT / "configs" / "cabuar_terrain_norm_stats.json"
WORKER_SCRIPT = BACKEND_DIR / "app" / "inference_worker.py"

ALLOWED_ORIGINS = [
    "http://127.0.0.1:5173",
    "http://localhost:5173",
    "http://127.0.0.1:4173",
    "http://localhost:4173",
]
