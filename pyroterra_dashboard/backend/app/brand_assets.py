"""Centralized PyroTerra official brand logo helper for generated PDF reports.

Reads the single canonical transparent logo asset from ``public/brand/`` so frontend
and backend share one source of truth without duplicating image files.
"""

from __future__ import annotations

from pathlib import Path
from typing import Tuple

from PIL import Image

from .config import PROJECT_ROOT

OFFICIAL_LOGO_PATH: Path = (
    PROJECT_ROOT / "pyroterra_dashboard" / "public" / "brand" / "pyroterra-logo-mark.png"
)


def paste_pyroterra_logo(canvas: Image.Image, xy: Tuple[int, int], size_px: int = 64) -> int:
    """Paste the official PyroTerra logo onto a Pillow RGB/RGBA canvas.

    Returns the horizontal width occupied (0 if the logo file is unavailable),
    allowing callers to shift header text cleanly without breaking PDF export.
    """
    if not OFFICIAL_LOGO_PATH.exists():
        return 0
    try:
        mark = Image.open(OFFICIAL_LOGO_PATH).convert("RGBA")
        mark.thumbnail((size_px, size_px), Image.Resampling.LANCZOS)
        canvas.paste(mark, xy, mark)
        return int(mark.width)
    except Exception:
        return 0
