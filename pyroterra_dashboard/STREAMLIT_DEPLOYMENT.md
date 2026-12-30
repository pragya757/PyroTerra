# PyroTerra — Streamlit Production Deployment Architecture & Validation Report

**Updated:** 2026-12-30  
**Repository:** `https://github.com/pragya757/PyroTerra.git` (`main`, **no push performed**)  
**Status:** Deployment blockers resolved non-destructively · All 3 DL architectures (`MTU-Net`, `Siamese U-Net A1`, `WST-MTUNet A5`) validated end-to-end on CPU · Production templates ready

---

## 1. Production Deployment Architecture (CPU-First, No GPU Assumed)

Because real measured peak RSS for a single `512×512` CPU inference is **`2.31–2.59 GB`** (exceeding Streamlit Community Cloud's `~1 GB` free RAM), production decouples the **lightweight Streamlit UI** from a **dedicated `4–8 GB` RAM FastAPI inference backend**:

```mermaid
flowchart LR
  User["Browser (Mentor / Researcher)"]
  Proxy["Caddy TLS Reverse Proxy<br/>(HTTPS, 250 MB uploads)"]
  UI["Streamlit Frontend Container<br/>(1 vCPU, 1.0–1.5 GB RAM)"]
  API["FastAPI Inference Backend<br/>(4 vCPU, 4–8 GB RAM, 1 worker)"]
  Store["Persistent Volume /data/storage<br/>(Migrated pyroterra.db + outputs)"]
  CK["Read-Only Checkpoints Mount<br/>/data/checkpoints_ro (367.8 MB)"]
  DS["Read-Only Satellite Datasets<br/>/data/datasets_ro (R2/S3 or SSD)"]

  User -->|HTTPS| Proxy
  Proxy -->|/| UI
  Proxy -->|/api| API
  UI -->|"Internal HTTP + Bearer Token"| API
  UI -.->|Read-only previews| Store
  UI -.->|Read-only COGs| DS
  API --> Store
  API --> CK
  API --> DS
```

### Key Safeguards
- **Externalized storage (`portable_paths.py`):** All paths resolve via `PYROTERRA_STORAGE_DIR`, `PYROTERRA_DATASETS_DIR`, `PYROTERRA_V2_ROOT`, and `PYROTERRA_CHECKPOINTS_DIR` with path-traversal protection (`_safe_join`).
- **Database portability (`migrate_db_paths.py`):** Original `pyroterra.db` stays **untouched** (SHA-256 verified unchanged: `4b114ea01bc7b9b797951d9709dae9ba9d2011fcb8cad0e91a454b2f9afc791e`). Copy-only migration rewrites all **`71` cells / `936` occurrences** (100% under `STORAGE_DIR`) to `${STORAGE_DIR}/...` tokens (`0` remaining `/Users/` refs, `PRAGMA integrity_check = ok`, **`127/127` Similipal artifact tokens verified on disk**).
- **Secure FE↔BE communication:** Private Docker bridge network (`pyroterra_internal`), Caddy automatic TLS, `PYROTERRA_API_TOKEN` Bearer auth template, and `PYROTERRA_READ_ONLY=true` demo guard in `.env.deployment.example`.
- **Bounded concurrency:** `PYROTERRA_MAX_CONCURRENT_INFERENCE=1` (`uvicorn --workers 1`) avoids SQLite WAL lock contention and prevents CPU/OpenMP thrashing.

---

## 2. Hosting Comparison & Estimated Cost (CPU-Only)

| Platform | RAM / CPU | Persistent Storage | Live DL Inference (`2.3–2.6 GB` RSS) | Est. Monthly Cost | Verdict |
|---|---|---|:---:|---:|---|
| **Streamlit Community Cloud (Free)** | `~1 GB` / shared CPU | Ephemeral | **NO** (OOM-kill risk) | `\$0` | UI inspection / read-only preview only |
| **Hugging Face Spaces (CPU Basic)** | `16 GB` / `2 vCPU` | Ephemeral (unless paid disk) | **YES** (Docker Space; checkpoints via HF Hub / Secrets) | `\$0` (basic) / `\$5–\$20` (persistent disk) | Best **free** CPU option for academic mentor demo |
| **Single Linux VM + Docker Compose** (Hetzner / DO / EC2) | `4–8 GB` / `2–4 vCPU` | `40–80 GB` SSD volume | **YES** (reliable, fast local SSD, Caddy HTTPS, `250 MB` uploads) | **`\$10–\$30/mo`** | **Best production option** |
| **VM + Cloudflare R2 (object storage)** | `4–8 GB` / `2–4 vCPU` | `R2` zero-egress bucket for checkpoints (`368 MB`) + COGs (`6–15 GB`) | **YES** | **`\$12–\$35/mo`** | Best scalable architecture |

---

## 3. Model Validation Results (Validation Split ONLY — Locked Test Untouched)

### A. Single-Sample End-to-End CPU Inference (`c90b185b-3b2f-4e6a-a62b-8b847f0f7628_2`, CaBuAr val)

| Model (Seed 42) | Device | Time | Thr | Burned Px / Valid | PR-AUC | Dice/F1 | IoU | Precision | Recall | FPR |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **MTU-Net** | `cpu` | `0.99 s` fwd / `1.76 s` e2e | `0.45` | `145 / 262,144` | `0.3795` | `0.0067` | `0.0034` | `1.0000` | `0.0034` | `0.0000` |
| **Siamese U-Net (A1)** | `cpu` | `0.81 s` fwd / `1.67 s` e2e | `0.75` | `10,528 / 262,144` | `0.7915` | `0.3840` | `0.2376` | `0.9787` | `0.2389` | `0.0010` |
| **WST-MTUNet (A5)** | `cpu` | `1.13 s` e2e | `0.45` | `7,552 / 262,144` | `0.6319` | `0.2960` | `0.1737` | `0.9935` | `0.1739` | `0.0002` |

- **Determinism:** `max|p1 - p2| = 0.0e+00` (exact) for `MTU-Net` & `Siamese U-Net (A1)`.
- **Peak RSS (measured):** `MTU-Net`: `384.6 → 2,310.1 MB`; `Siamese U-Net (A1)`: `2,331.7 → 2,594.5 MB`.
- **A5 Watershed Discovery:** Watershed & terrain files are **NOT missing** — they are stored under `wildfire_v2/data/processed/cabuar_harmonized_v1/terrain/<sample_id>/{terrain_features.tif, watershed_hybas_l12.tif, watershed_valid_mask.tif}` (`watershed_valid_pct = 100.0%` for `c90b185b-3b2f-4e6a-a62b-8b847f0f7628_2`). All 3 architectures passed real CPU inference.

### B. Root Cause of `MTU-Net` Seed 42 Low Recall on `c90b185b-3b2f-4e6a-a62b-8b847f0f7628_2`

**NOT a threshold miscalibration or code bug** — it is a **per-sample / per-seed variance failure** on that specific patch:
- **On `c90b185b_2` (threshold sweep `0.01..0.60`):**
  - Seed 42: `PR-AUC=0.3795`, `p_q99=0.0031`, `p_mean=0.0025` — **even at `thr=0.01`, Recall is only `0.0106` (`456 / 43,136` px).**
  - Seed 123: `PR-AUC=0.7515`, `p_q99=0.9859`, `Dice=0.4413` @ `thr=0.50`.
  - Seed 2024: **`PR-AUC=0.8437`**, `p_q99=0.9451`, **`Dice=0.6729`** @ `thr=0.60` (`0.7268` @ `0.02`).
- **On the full 63-sample CaBuAr validation cohort (`15,097,792` valid px):**
  - `MTU-Net` seed 42 `thr=0.45` achieves **`pooled PR-AUC=0.7837`**, **`Dice=0.8571`**, **`IoU=0.7499`**, **`Precision=0.8558`**, **`Recall=0.8583`**, **`FPR=0.0115`** (flat plateau `Dice=0.8556..0.8571` across `thr=0.20..0.70`).
  - Seeds 123 & 2024 cohort `pooled PR-AUC`: `0.8126` and `0.8059`.
- **Benchmark cohort comparison (`cabuar_val_a1_a3_a5_a7/model_ranking.csv`):**
  - `A7 WST-MTUNet Lite`: `pooled PR-AUC=0.8133`, `Dice=0.8525`, `IoU=0.7429`
  - `A1 Siamese U-Net`: `pooled PR-AUC=0.8116`, `Dice=0.8555`, `IoU=0.7476`
  - `A3 Terrain FiLM`: `pooled PR-AUC=0.8244`, `Dice=0.8478`, `IoU=0.7359`
  - `A5 WST-MTUNet`: `pooled PR-AUC=0.7954`, `Dice=0.8305`, `IoU=0.7103`

---

## 4. Final Testing Report (2026-12-30)

| Test | Result |
|---|:---:|
| `migrate_db_paths.py --dry-run` & copy migration | **PASS** (`71` cells, `936` replacements, `0` `/Users/` remaining, `integrity_check=ok`, `127/127` Similipal tokens resolve, original DB SHA-256 unchanged) |
| Real inference: `MTU-Net` / `Siamese A1` / `WST-MTUNet A5` | **PASS** (all 3 models executed on CPU with valid metrics) |
| Concurrent inference (`2× Siamese A1 seed 42` CPU) | **PASS (slowdown measured):** `worker_A=19.65 s`, `worker_B=19.41 s`, `wall=19.66 s`, `identical=True` (~12× contention vs `1.6 s` single → enforce `MAX_CONCURRENT_INFERENCE=1`) |
| Missing checkpoint error (`PYROTERRA_CHECKPOINTS_DIR`) | **PASS** (`FileNotFoundError`) |
| Missing A5 terrain/watershed error | **PASS** (`ValueError`) |
| FastAPI `TestClient` (5 GET routes + `.exe` upload `400` + missing project `404` + incompatible inputs check) | **PASS** |
| React/Vite `tsc --noEmit` | **PASS** (`git diff --stat` empty; untouched) |
| Streamlit `AppTest` (all 6 pages + live button click + `2021↔2023` switching) | **PASS** (`0` exceptions, `0` errors) |
| Browser visual automation | **Not run** (Chrome remote debugging disabled; live local server running at `http://127.0.0.1:8501`) |

---

## 5. Exact Deployment Steps

### Option 1 — Docker VM (`4–8 GB` RAM, Recommended)
1. Copy `pyroterra_dashboard/.env.deployment.example` → `.env` on the VM and set `PYROTERRA_API_TOKEN`, `PYROTERRA_ALLOWED_ORIGINS`, and host paths.
2. Generate a portable DB copy locally:
   ```bash
   python pyroterra_dashboard/migrate_db_paths.py --output /tmp/pyroterra_portable.db
   ```
3. Sync `/tmp/pyroterra_portable.db`, `_similipal_workflows/` (`709 MB`), `_vegetation_change/` (`1.3 GB`), `_burn_severity/` (`780 MB`), `benchmarks/` (`5.8 MB`), `datasets/similipal_gee/` (`2.1 GB`), and the `9` frozen `.pt` checkpoints (`367.8 MB`) to `/srv/pyroterra/` on the VM (verify checkpoint SHA-256).
4. Add `Caddyfile` routing `/` → `streamlit-ui:8501` and `/api` → `inference-api:8000` (with `request_body { max_size 250MB }`).
5. Launch: `docker compose -f docker-compose.production.yml up -d --build`.

### Option 2 — Hugging Face Spaces (Docker Space, `16 GB` RAM CPU Basic)
1. Create a Docker Space using `Dockerfile.inference` (or combined UI + API container), Python `3.11`.
2. Store the `9` `.pt` weights (`367.8 MB`) in a private HF model repo or Cloudflare R2 bucket and download on container startup via Space Secrets.

### Option 3 — Streamlit Community Cloud (Lightweight UI Only)
1. Push approved files to `pragya757/PyroTerra` (`main`).
2. On [share.streamlit.io](https://share.streamlit.io/), set **Main file path** = `pyroterra_dashboard/streamlit_app.py`, **Python** `3.11`/`3.12`.

---

## 6. Exact List of Files Safe to Commit (Pending Your Approval — NOT Pushed)

- `pyroterra_dashboard/.streamlit/config.toml`
- `pyroterra_dashboard/streamlit_app.py`
- `pyroterra_dashboard/streamlit_utils.py`
- `pyroterra_dashboard/portable_paths.py`
- `pyroterra_dashboard/migrate_db_paths.py`
- `pyroterra_dashboard/requirements.txt`
- `pyroterra_dashboard/packages.txt`
- `pyroterra_dashboard/Dockerfile.inference`
- `pyroterra_dashboard/Dockerfile.streamlit`
- `pyroterra_dashboard/docker-compose.production.yml`
- `pyroterra_dashboard/Caddyfile`
- `pyroterra_dashboard/env.deployment.example`
- `pyroterra_dashboard/STREAMLIT_DEPLOYMENT.md`
- `pyroterra_dashboard/README.md` *(modified — added Streamlit deployment section)*

*(Note: local `.env.deployment.example` remains gitignored by root `.gitignore`'s `.env.*` rule; `env.deployment.example` provides the identical zero-secret template without weakening `.gitignore`. Do NOT commit `pyroterra.db`, checkpoints, satellite datasets, or the 103 unrelated untracked `wildfire_v2/` files without explicit approval.)*
