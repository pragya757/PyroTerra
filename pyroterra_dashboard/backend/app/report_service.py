from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Dict

from .config import REPORTS_DIR


def generate_result_report_files(project: Dict[str, Any], result: Dict[str, Any]) -> Dict[str, Path]:
    rid = result["id"]
    json_path = REPORTS_DIR / f"{rid}_report.json"
    csv_path = REPORTS_DIR / f"{rid}_summary.csv"

    payload = {
        "report_type": "PyroTerra Analysis Result Report",
        "project_id": project["id"],
        "project_name": project["name"],
        "study_area": project.get("study_area"),
        "result_id": rid,
        "job_id": result["job_id"],
        "model_id": result["model_id"],
        "seed": result["seed"],
        "threshold_used": result["threshold_used"],
        "burned_pixels": result["burned_pixels"],
        "valid_pixels": result["valid_pixels"],
        "burned_pct_of_valid": result["burned_pct_of_valid"],
        "burned_area_ha": result["burned_area_ha"],
        "has_reference_mask": result["has_reference_mask"],
        "validation_metrics_against_reference": result["metrics"],
        "note": (
            "Metrics compare predictions against user-supplied reference mask."
            if result["has_reference_mask"]
            else "No ground-truth reference mask supplied; prediction output only (no accuracy metrics)."
        ),
        "created_utc": result["created_utc"],
    }
    json_path.write_text(json.dumps(payload, indent=2))

    row = {
        "project_name": project["name"],
        "result_id": rid,
        "model_id": result["model_id"],
        "seed": result["seed"],
        "threshold_used": result["threshold_used"],
        "valid_pixels": result["valid_pixels"],
        "burned_pixels": result["burned_pixels"],
        "burned_pct_of_valid": result["burned_pct_of_valid"],
        "burned_area_ha": result["burned_area_ha"],
        "has_reference_mask": result["has_reference_mask"],
    }
    if result["metrics"]:
        for k, v in result["metrics"].items():
            row[f"metric_{k}"] = v
    with csv_path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(row.keys()))
        w.writeheader()
        w.writerow(row)

    return {"json": json_path, "csv": csv_path}
