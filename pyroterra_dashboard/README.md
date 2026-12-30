# PyroTerra — Full-Stack Geospatial Wildfire Platform

Isolated under `wildfire_project/pyroterra_dashboard/` — zero modifications to frozen research code, checkpoints, datasets, NB27–NB30, or Stage 1 results. **No external API key required.**

## Completed Modules

- **Projects, Study Area, Upload, Processing & Results** (`#/projects`, `#/study-area`, `#/upload`, `#/processing`, `#/results`): GeoTIFF & first-class dataset-aware `.npz` uploads, MapLibre GL JS study-area drawing, compatibility gating, and read-only frozen PyTorch inference (`MTU-Net`, `Siamese U-Net A1`, `WST-MTUNet A5`) on Apple MPS.
- **Benchmarking** (`#/benchmarking`): Full CaBuAr Harmonized V1 validation-cohort comparison (`63` eligible val samples / `35` events; `34` observable) across `A1`, `A3`, `A5`, and `A7` × seeds `42, 123, 2024` (`12/12` frozen checkpoints, paired Wilcoxon + Holm-Bonferroni + `10,000` bootstrap CIs, parity checks, and downloadable CSV/JSON/PNG reports under `backend/storage/benchmarks/cabuar_val_a1_a3_a5_a7/`).
- **Module 1 — Burned-Area Boundary Refinement** (`#/boundary-refinement`): Reference-independent post-processing (`min_component`, `opening`/`closing`, `hole filling`, `majority smoothing`, exact `Boundary F1`), side-by-side maps, change overlay, GeoTIFF/GeoJSON exports, plus the completed full-cohort validation study (`9,072` evaluations under `backend/storage/benchmarks/refinement_val_cohort/`).
- **Module 2 — Multi-Temporal Vegetation Change Analysis** (`#/vegetation-change`): Sensor-specific adapters for **Sentinel-2 L2A** (`SCL` QA), **Landsat 8/9 C2 L2** (`QA_PIXEL` bits `0–5` incl. snow), and **MODIS MOD09GA** (`state_1km` incl. bits `10`/`12`). Computes exact `NDVI`, `NDMI`, `NBR`, `dNDVI = post − pre`, `dNDMI = post − pre`, `dNBR = pre − post`, configurable change classes, pixel raster inspector, trend charts, GeoTIFF/CSV/JSON/GeoJSON/PDF exports, and qualified spectral greenness caveats (no LST from Sentinel-2). Independently audited under `backend/storage/benchmarks/vegetation_change_audit/`.

## Quick Start

### 1. Backend (FastAPI + SQLite + Rasterio)
```bash
cd wildfire_project/pyroterra_dashboard
backend/.venv/bin/uvicorn app.main:app --app-dir backend --host 127.0.0.1 --port 8000
```
API docs: `http://127.0.0.1:8000/docs`

### 2. Frontend (React 19 + TypeScript + Vite + MapLibre GL JS + Recharts)
```bash
cd wildfire_project/pyroterra_dashboard
npm install
npm run dev
```
Open `http://127.0.0.1:5173` (or `npm run build && npm run preview` → `http://127.0.0.1:4173`).

## Automated Verification
```bash
backend/.venv/bin/python backend/test_e2e_api.py
backend/.venv/bin/python backend/test_npz_e2e.py
```

## Storage & Git Policy
- `backend/storage/pyroterra.db*`, `{uploads,processed,previews,outputs,reports}/`, `node_modules/`, `dist/`, `.venv/`, and binary `pred_cache/` are excluded by `.gitignore`.
- Compact reproducibility reports (CSV/JSON/Markdown/PNG charts) under `backend/storage/benchmarks/` are versioned.

## Streamlit Dashboard & Production Deployment

An additive **Streamlit** interface (`streamlit_app.py`) reuses the existing Python backend modules and frozen PyTorch checkpoints (`MTU-Net`, `Siamese U-Net A1`, `WST-MTUNet A5`) without modifying React/Vite or FastAPI code:

```bash
cd wildfire_project/pyroterra_dashboard
backend/.venv/bin/streamlit run streamlit_app.py --server.port 8501 --server.headless true
```

- **Streamlit Community Cloud:** Set **Main file path** to `pyroterra_dashboard/streamlit_app.py`, Python `3.11`/`3.12` (uses `requirements.txt`, `packages.txt`, and `.streamlit/config.toml`).
- **Full live CPU inference (`2.3–2.6 GB` measured peak RSS):** Requires a `4–8 GB` RAM host (e.g., Docker VM or Hugging Face Spaces). See [`STREAMLIT_DEPLOYMENT.md`](STREAMLIT_DEPLOYMENT.md), `docker-compose.production.yml`, `Dockerfile.inference`, `Dockerfile.streamlit`, `Caddyfile`, and `env.deployment.example`.
- **Portable DB migration (non-destructive copy):** `python migrate_db_paths.py --dry-run` / `--output <copy.db>`.
