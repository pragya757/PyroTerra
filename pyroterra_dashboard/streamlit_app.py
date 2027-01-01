"""PyroTerra — Forest Fire Impact Assessment (Streamlit Dashboard).

Preserves and directly reuses all verified backend modules, frozen PyTorch
architectures (MTU-Net, Siamese U-Net A1, WST-MTUNet A5), and preprocessing
pipelines without modifying existing model code or fabricating predictions.
"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from PIL import Image
from streamlit_folium import st_folium

from streamlit_utils import (
    BENCHMARKS_DIR,
    BRAND_LOGO_PATH,
    CABUAR_ROOT,
    CABUAR_VAL_SAMPLE_ID,
    CABUAR_VAL_TERRAIN_DIR,
    DEMO_MODE,
    FIRMS_DIR,
    GLOBFIRE_2023_DIR,
    MODEL_REGISTRY,
    PHASE2_S2_TIMELINE,
    REFERENCE_LABEL_AUDIT,
    SCIENTIFIC_DISCLAIMER,
    SENSOR_ADAPTERS,
    SEVERITY_CLASSES,
    TERRAIN_5BAND_PATH,
    THRESHOLD_PRESETS,
    WATERSHED_PATH,
    build_local_catalog,
    build_severity_catalog,
    check_backend_api_health,
    colorize_index,
    dark_plotly_layout,
    get_backend_api_token,
    get_backend_api_url,
    get_runtime_status,
    inspect_uploaded_raster_or_npz,
    load_demo_audit_summaries,
    load_demo_phase2_qa,
    load_demo_workflows,
    load_phase2_s2_scene,
    make_folium_map,
    run_api_dl_inference,
    run_real_dl_inference,
    safe_list_severity,
    safe_list_veg,
    safe_list_workflows,
)

# ── Page Config & Brand Styling ───────────────────────────────────────────────
st.set_page_config(
    page_title="PyroTerra — Forest Fire Impact Assessment",
    page_icon=str(BRAND_LOGO_PATH) if BRAND_LOGO_PATH.exists() else "🔥",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
      .stApp {
        background-color: #080b0a;
        background-image:
          radial-gradient(ellipse 70% 38% at 52% -8%, rgba(255, 106, 26, 0.12), transparent 62%),
          radial-gradient(ellipse 50% 35% at 88% 10%, rgba(224, 72, 58, 0.07), transparent 58%),
          radial-gradient(ellipse 55% 42% at 10% 30%, rgba(34, 68, 52, 0.16), transparent 60%);
      }
      section[data-testid="stSidebar"] {
        background-color: #0b100e;
        border-right: 1px solid rgba(148, 173, 158, 0.18);
      }
      .pyro-hero {
        background: rgba(16, 22, 19, 0.88);
        border: 1px solid rgba(255, 106, 26, 0.36);
        border-radius: 12px;
        padding: 18px 22px;
        margin-bottom: 16px;
        box-shadow: 0 10px 28px rgba(0, 0, 0, 0.42);
      }
      .pyro-card {
        background: rgba(15, 21, 18, 0.86);
        border: 1px solid rgba(148, 173, 158, 0.22);
        border-radius: 10px;
        padding: 14px 16px;
        margin-bottom: 10px;
      }
      .pyro-kpi-label {
        font-size: 11px;
        letter-spacing: 0.06em;
        text-transform: uppercase;
        color: #8fa197;
        margin-bottom: 4px;
      }
      .pyro-kpi-val {
        font-size: 22px;
        font-weight: 700;
        color: #ff8e47;
        font-family: ui-monospace, SFMono-Regular, monospace;
      }
      .pyro-sub {
        font-size: 12px;
        color: #a6b4ac;
      }
      .pyro-badge-warn {
        display: inline-block;
        padding: 3px 10px;
        border-radius: 999px;
        background: rgba(245, 166, 35, 0.14);
        border: 1px solid rgba(245, 166, 35, 0.45);
        color: #fcd34d;
        font-size: 11px;
        font-weight: 600;
      }
      .pyro-badge-ok {
        display: inline-block;
        padding: 3px 10px;
        border-radius: 999px;
        background: rgba(62, 163, 107, 0.15);
        border: 1px solid rgba(62, 163, 107, 0.45);
        color: #86efac;
        font-size: 11px;
        font-weight: 600;
      }
      .pyro-badge-no {
        display: inline-block;
        padding: 3px 10px;
        border-radius: 999px;
        background: rgba(224, 72, 58, 0.14);
        border: 1px solid rgba(224, 72, 58, 0.45);
        color: #fca5a5;
        font-size: 11px;
        font-weight: 600;
      }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data(ttl=60)
def cached_runtime_status() -> Dict[str, Any]:
    return get_runtime_status()


@st.cache_data(show_spinner=False)
def cached_phase2_scene(season: str, key: str, max_dim: int = 440) -> Dict[str, Any]:
    return load_phase2_s2_scene(season, key, max_dim=max_dim)


def render_brand_header(title: str, subtitle: str) -> None:
    cols = st.columns([0.08, 0.92])
    with cols[0]:
        if BRAND_LOGO_PATH.exists():
            st.image(str(BRAND_LOGO_PATH), width=56)
    with cols[1]:
        st.markdown(
            f"""
            <div style="padding-top:2px;">
              <div style="font-size:26px;font-weight:800;color:#eef2ef;line-height:1.15;">
                <span style="color:#ff7a2f;">PyroTerra</span> &mdash; {title}
              </div>
              <div class="pyro-sub" style="margin-top:4px;">{subtitle}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    st.markdown("<hr style='border-color:rgba(148,173,158,0.18);margin:10px 0 18px 0;'>", unsafe_allow_html=True)


def kpi_card(label: str, value: str, sub: str = "", color: str = "#ff8e47") -> None:
    st.markdown(
        f"""
        <div class="pyro-card">
          <div class="pyro-kpi-label">{label}</div>
          <div class="pyro-kpi-val" style="color:{color};">{value}</div>
          <div class="pyro-sub" style="margin-top:2px;">{sub}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def save_uploaded_temp(uploaded_file, suffix: str = "") -> Path:
    tmp_dir = Path(tempfile.gettempdir()) / "pyroterra_streamlit_uploads"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    ext = suffix or Path(uploaded_file.name).suffix.lower()
    dest = tmp_dir / f"{uploaded_file.name}"
    if not dest.suffix:
        dest = dest.with_suffix(ext)
    dest.write_bytes(uploaded_file.getvalue())
    return dest


# ── Sidebar Navigation & Status ───────────────────────────────────────────────
status = cached_runtime_status()

with st.sidebar:
    if BRAND_LOGO_PATH.exists():
        st.image(str(BRAND_LOGO_PATH), width=76)
    st.markdown("### **PyroTerra**")
    st.caption("Wildfire Monitoring & Geospatial Intelligence · Research Edition")
    st.divider()

    page = st.radio(
        "Navigation",
        [
            "Overview & Status",
            "Upload & Live DL Inference",
            "Pre / During / Post-Fire",
            "NDVI, LST, dNBR & Severity",
            "Similipal Hub (2021 vs 2023)",
            "Benchmarks & Cloud Guide",
        ],
        label_visibility="collapsed",
    )

    st.divider()
    api_health = check_backend_api_health()
    st.markdown("**Runtime Health**")
    if DEMO_MODE:
        st.markdown("<span class='pyro-badge-warn'>PUBLIC DEMO MODE</span><br><span class='pyro-sub'>Precomputed verified results · No live PyTorch</span>", unsafe_allow_html=True)
        st.caption("Frozen Checkpoints: **0 / 9 mounted (live inference disabled)**")
        st.caption(f"Demo Snapshots (2021/2023): **{'READY' if status.get('demo_workflows_ready') else 'MISSING'}**")
        st.caption(f"Validation Benchmarks: **{'READY' if status['bench_summary_ready'] else 'MISSING'}**")
    else:
        if status["inference_python"]:
            st.markdown(f"<span class='pyro-badge-ok'>Local PyTorch READY</span><br><span class='pyro-sub'>{status['inference_python_desc']}</span>", unsafe_allow_html=True)
        else:
            st.markdown("<span class='pyro-badge-no'>Local PyTorch UNAVAILABLE</span><br><span class='pyro-sub'>Use FastAPI API mode or mount torch</span>", unsafe_allow_html=True)
        if api_health["online"]:
            auth_tag = " · Bearer Auth" if api_health.get("auth_enabled") else ""
            ro_tag = " · Read-Only" if api_health.get("read_only") else ""
            st.markdown(f"<div style='margin-top:6px;'><span class='pyro-badge-ok'>FastAPI ONLINE</span><br><span class='pyro-sub'>{api_health['url']}{auth_tag}{ro_tag}</span></div>", unsafe_allow_html=True)
        else:
            st.markdown(f"<div style='margin-top:6px;'><span class='pyro-badge-no'>FastAPI {api_health['status']}</span><br><span class='pyro-sub'>{api_health['detail']}</span></div>", unsafe_allow_html=True)
        st.caption(f"Frozen Checkpoints: **{status['checkpoints_ready']} / {status['checkpoints_total']}**")
        st.caption(f"Phase 2 S2 (6-date): **{'READY' if status['phase2_s2_ready'] else 'LOCAL ONLY'}**")
        st.caption(f"FIRMS VIIRS 2021/2023: **{'READY' if status['firms_2023_ready'] else 'LOCAL ONLY'}**")
        st.caption(f"GlobFire 2023 subsets: **{'READY' if status['globfire_2023_ready'] else 'LOCAL ONLY'}**")
    st.caption("No external API key required · Esri Topo basemap")


def render_demo_banner() -> None:
    if DEMO_MODE:
        st.markdown(
            """
            <div class="pyro-card" style="border-color:rgba(245,166,35,0.52);margin-bottom:14px;">
              <span class="pyro-badge-warn">PUBLIC RESEARCH DEMO — PRECOMPUTED VERIFIED RESULTS</span>
              <span class="pyro-sub" style="margin-left:8px;">
                Live PyTorch deep-learning inference is disabled on free-tier hosting (~1 GB RAM, CPU-only, no checkpoints mounted).
                All maps, metrics, tables, and charts shown here come directly from verified, already-computed PyroTerra runs
                (<code>sim_9dfa10d473</code>, <code>sim_a814822679</code>, and CaBuAr validation benchmarks).
                Zero predictions or metrics are fabricated.
              </span>
            </div>
            """,
            unsafe_allow_html=True,
        )


# ══════════════════════════════════════════════════════════════════════════════
# PAGE 1: OVERVIEW & SYSTEM STATUS
# ══════════════════════════════════════════════════════════════════════════════
if page == "Overview & Status":
    render_brand_header(
        "Forest Fire Impact Assessment",
        "Research-grade Streamlit interface reusing frozen PyTorch models, verified spectral pipelines, and real Sentinel-2 / Landsat / MODIS imagery.",
    )
    render_demo_banner()

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        kpi_card(
            "Frozen Checkpoints",
            f"{status['checkpoints_ready']} / {status['checkpoints_total']}",
            "Metadata only in demo" if DEMO_MODE else "MTU-Net · Siamese A1 · WST A5",
        )
    with c2:
        kpi_card(
            "DL Runtime",
            "DEMO (PRECOMP)" if DEMO_MODE else ("READY" if status["inference_python"] else "OFFLINE"),
            "Use local/Docker for live runs" if DEMO_MODE else status["inference_python_desc"][:38],
            "#fcd34d" if DEMO_MODE else ("#86efac" if status["inference_python"] else "#fca5a5"),
        )
    with c3:
        kpi_card("Thermal LST", "UNAVAILABLE", "No ST_B10 band in local exports", "#fcd34d")
    with c4:
        kpi_card("Field Severity Truth", "UNAVAILABLE", "dNBR thresholds ONLY · NOT CBI", "#fca5a5")

    st.markdown(
        """
        <div class="pyro-hero">
          <div style="font-size:15px;font-weight:700;color:#eef2ef;margin-bottom:6px;">Scientific Honesty &amp; Architecture Guarantees</div>
          <div class="pyro-sub">
            &bull; <b>Real frozen inference only:</b> Invokes the exact <code>backend/app/inference_worker.py</code> subprocess and <code>wildfire_v2/</code> architectures — zero dummy predictions.<br/>
            &bull; <b>No fabricated LST:</b> Sentinel-2 L2A &amp; MODIS MOD09GA lack thermal bands, and local Landsat 8/9 C2 L2 exports omit <code>ST_B10</code>.<br/>
            &bull; <b>No conflation of tasks:</b> Binary burned-area predictions, spectral dNBR severity classes, 500 m MCD64A1/GlobFire context, and VIIRS hotspots are kept strictly separate.
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.subheader("Registered Frozen Deep-Learning Models")
    rows = []
    for m in status["models"]:
        cks = m["checkpoints"]
        rows.append(
            {
                "Model ID": m["id"],
                "Name": m["name"],
                "Architecture": m["architecture"],
                "Input Channels": m["input_channels"],
                "Terrain / Watershed": "Yes (5-ch + HyBAS L12)" if m["requires_terrain"] else "No (spectral only)",
                "Checkpoints": f"{sum(1 for c in cks if c['exists'])}/{len(cks)}",
                "Total Size (MB)": round(sum(c["size_mb"] or 0 for c in cks), 1),
                "Locked Thresholds (42 / 123 / 2024)": " / ".join(str(c["locked_threshold"]) for c in cks),
            }
        )
    st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)

    st.subheader("Satellite Source & Sensor Compatibility")
    sat_rows = [
        {"Sensor": "Sentinel-2 L2A (20 m)", "Bands Available": "B02–B07, B8A/B08, B11, B12 + SCL", "DL Models (MTU-Net / A1 / A5)": "COMPATIBLE (9 canonical bands)", "NDVI / NBR / dNBR": "YES", "Thermal LST": "NO (no thermal band)"},
        {"Sensor": "Landsat 8/9 C2 L2 (30 m)", "Bands Available": "SR_B2–SR_B7 + QA_PIXEL", "DL Models (MTU-Net / A1 / A5)": "INCOMPATIBLE (6 bands only)", "NDVI / NBR / dNBR": "YES", "Thermal LST": "UNAVAILABLE locally (no ST_B10)"},
        {"Sensor": "MODIS MOD09GA (500 m)", "Bands Available": "sur_refl_b01–b07 + state_1km", "DL Models (MTU-Net / A1 / A5)": "INCOMPATIBLE (coarse 500 m, 7 bands)", "NDVI / NBR / dNBR": "YES (regional context)", "Thermal LST": "NO (no thermal band)"},
    ]
    st.dataframe(pd.DataFrame(sat_rows), width="stretch", hide_index=True)


# ══════════════════════════════════════════════════════════════════════════════
# PAGE 2: UPLOAD, PREPROCESS & LIVE DL INFERENCE
# ══════════════════════════════════════════════════════════════════════════════
elif page == "Upload & Live DL Inference":
    render_brand_header(
        "Upload & Live Deep-Learning Inference",
        "Run the actual frozen MTU-Net, Siamese U-Net (A1), or WST-MTUNet (A5) checkpoints on uploaded GeoTIFF/NPZ imagery or the verified CaBuAr validation sample.",
    )
    render_demo_banner()

    if DEMO_MODE:
        st.info(
            "**Live inference is disabled in Public Research Demo Mode.** Free-tier hosting (~1 GB RAM, CPU-only) cannot run "
            "PyTorch U-Net forward passes (measured peak RSS: **2.31–2.59 GB**). Run PyroTerra locally or via `docker-compose.production.yml` for live inference."
        )
        demo_wfs = load_demo_workflows()
        if demo_wfs:
            st.subheader("Verified Precomputed Inference Outputs (Read-Only)")
            sel_dw = st.selectbox(
                "Inspect verified precomputed Similipal run",
                demo_wfs,
                format_func=lambda w: f"{w['year']} · {w['name']} ({w['id']}) — PRECOMPUTED",
            )
            det = (sel_dw.get("summary") or {}).get("detection") or {}
            ref = (sel_dw.get("summary") or {}).get("refinement") or {}
            mcd = det.get("coarse_mcd64a1_comparison") or {}
            st.markdown(
                f"<span class='pyro-badge-warn'>PRECOMPUTED VERIFIED OUTPUT — NOT LIVE INFERENCE</span> "
                f"&nbsp; <span class='pyro-sub'>Source workflow: <code>{sel_dw['id']}</code> · Validation status: <code>{det.get('validation_status','ZERO_SHOT_UNVALIDATED')}</code></span>",
                unsafe_allow_html=True,
            )
            k1, k2, k3, k4 = st.columns(4)
            with k1:
                kpi_card("Model & Seed", f"{det.get('model_id','siamese_unet')}", f"Seed {det.get('seed',42)} · thr {det.get('threshold_used',0.75)}")
            with k2:
                kpi_card("Burned Pixels", f"{det.get('burned_pixels',0):,}", f"{det.get('burned_pct_of_valid','—')}% of valid")
            with k3:
                kpi_card("Burned Area", f"{det.get('burned_area_ha',0):,.2f} ha", f"Device: {det.get('device','cpu')} (original run)")
            with k4:
                kpi_card("MCD64A1 IoU", f"{mcd.get('iou','—')}", "500 m coarse context ONLY", "#38bdf8")

            arts = sel_dw["artifacts"]
            pc = st.columns(3)
            for col, (akey, cap) in zip(pc, [
                ("pred_mask_png", "Zero-Shot Predicted Mask (orange)"),
                ("refined_mask_png", "Refined Mask — Module 1"),
                ("refinement_diff_png", "Refinement Diff (Added / Removed)"),
            ]):
                if arts.get(akey):
                    col.image(arts[akey], caption=cap, width="stretch")

            st.caption(
                f"Module 1 post-processing delta: retained `{ref.get('retained_pixels',0):,}` px · "
                f"removed `{ref.get('removed_pixels',0):,}` px · added `{ref.get('added_pixels',0):,}` px."
            )
            d1, d2 = st.columns(2)
            if arts.get("assessment_json"):
                d1.download_button("Download Precomputed Manifest JSON", Path(arts["assessment_json"]).read_bytes(), file_name=f"{sel_dw['id']}_assessment_manifest.json", mime="application/json", width="stretch")
            if arts.get("assessment_csv"):
                d2.download_button("Download Precomputed Summary CSV", Path(arts["assessment_csv"]).read_bytes(), file_name=f"{sel_dw['id']}_assessment_summary.csv", mime="text/csv", width="stretch")
        st.divider()
        st.subheader("Registered Frozen Model Specs (Reference Metadata)")
        mrows = [
            {
                "Model": spec["name"],
                "Architecture": spec["architecture"],
                "Input Channels": spec["input_channels"],
                "Terrain / Watershed": "Yes (5-ch + HyBAS L12)" if spec["requires_terrain"] else "No (spectral only)",
                "Locked Thresholds (42 / 123 / 2024)": " / ".join(str(ck["locked_threshold"]) for ck in spec["checkpoints"].values()),
            }
            for spec in MODEL_REGISTRY.values()
        ]
        st.dataframe(pd.DataFrame(mrows), width="stretch", hide_index=True)
        st.stop()

    if not status["inference_python"] and not api_health["online"]:
        st.error(
            "Neither a local PyTorch inference runtime nor a reachable FastAPI backend is available. "
            "Upload inspection still works, but live DL execution requires PyTorch or a healthy FastAPI backend."
        )

    col_cfg, col_in = st.columns([0.42, 0.58])
    with col_cfg:
        st.subheader("1. Execution Mode & Model Config")
        exec_options = [
            "Direct Local PyTorch (inference_worker.py)",
            "FastAPI Backend API (remote/local server)",
        ]
        default_exec_idx = 1 if (not status["inference_python"] and api_health["online"]) else 0
        exec_mode = st.radio(
            "Inference execution backend",
            exec_options,
            index=default_exec_idx,
            horizontal=False,
        )
        use_api_mode = exec_mode.startswith("FastAPI")
        if use_api_mode:
            if api_health["online"]:
                st.success(f"Connected to FastAPI at `{api_health['url']}`")
            else:
                st.error(f"FastAPI backend unavailable ({api_health['detail']}). Inference will not run until connected.")
        elif not status["inference_python"]:
            st.error("Local PyTorch runtime unavailable. Switch to FastAPI Backend API mode or configure `PYROTERRA_RESEARCH_PYTHON`.")

        satellite_src = st.selectbox(
            "Satellite source",
            ["Sentinel-2 L2A (compatible with DL models)", "Landsat 8/9 C2 L2 (spectral indices only)", "MODIS MOD09GA (coarse spectral indices only)"],
        )
        if not satellite_src.startswith("Sentinel-2"):
            st.warning(
                "PyroTerra's frozen deep-learning checkpoints were trained on **9-band Sentinel-2 L2A** reflectance. "
                "Landsat (6-band) and MODIS (500 m, 7-band) are blocked from DL inference here to prevent scientifically invalid inputs. "
                "Use the **NDVI, LST, dNBR & Severity** tab for Landsat/MODIS spectral analysis."
            )

        model_id = st.selectbox(
            "Deep-learning architecture",
            ["siamese_unet", "mtu_net", "wst_mtunet"],
            format_func=lambda k: MODEL_REGISTRY[k]["name"],
        )
        seed = st.selectbox("Frozen checkpoint seed", [42, 123, 2024])
        default_thr = MODEL_REGISTRY[model_id]["checkpoints"][seed]["locked_threshold"]
        use_override = st.checkbox("Override frozen validation threshold", value=False)
        threshold_override = st.slider("Classification threshold", 0.05, 0.95, float(default_thr), 0.05) if use_override else None
        st.caption(f"Frozen locked threshold for **{MODEL_REGISTRY[model_id]['name']}** (seed {seed}): **`{default_thr}`**")

        reflectance_mode = st.selectbox(
            "Radiometric / reflectance conversion",
            [
                "auto_from_metadata",
                "float_reflectance",
                "s2_uint16_no_offset",
                "s2_uint16_pb0400_0500_offset",
                "floga_legacy_float_minus_0100",
            ],
            help="Prevents double BOA_ADD_OFFSET subtraction on harmonized float32 inputs.",
        )
        allow_fallback = st.checkbox("Allow positional 9-band fallback (if GeoTIFF lacks band names)", value=False)

    with col_in:
        st.subheader("2. Input Imagery Selection")
        input_mode = st.radio(
            "Input mode",
            ["Upload satellite files (.tif / .tiff / .npz)", "Use verified CaBuAr Harmonized V1 validation sample (one-click test)"],
            horizontal=False,
        )

        pre_desc = post_desc = ref_desc = None
        pre_path_obj = post_path_obj = ref_path_obj = None
        ter_path = hyb_path = wvm_path = None
        provenance_label = "UNVALIDATED / ZERO-SHOT USER UPLOAD"
        ready_to_run = False
        backend_ok = api_health["online"] if use_api_mode else bool(status["inference_python"])

        if input_mode.startswith("Use verified"):
            if not status["cabuar_val_sample_ready"]:
                st.warning("Local CaBuAr Harmonized V1 validation sample is not mounted on this host.")
            elif model_id == "wst_mtunet" and not status.get("cabuar_val_a5_ready"):
                st.warning("WST-MTUNet (A5) requires aligned 5-band terrain + HydroBASINS L12 GeoTIFFs, which are missing for this sample.")
            else:
                provenance_label = "LOCALLY VALIDATED COHORT SAMPLE (CaBuAr Val Split — NOT Locked Test)"
                st.success(f"Sample ID: `{CABUAR_VAL_SAMPLE_ID}` (**validation split only** — locked test split is never accessed).")
                pre_path_obj = CABUAR_ROOT / "pre_fire" / f"{CABUAR_VAL_SAMPLE_ID}.npz"
                post_path_obj = CABUAR_ROOT / "post_fire" / f"{CABUAR_VAL_SAMPLE_ID}.npz"
                ref_path_obj = CABUAR_ROOT / "masks" / f"{CABUAR_VAL_SAMPLE_ID}.npz"
                pre_desc = inspect_uploaded_raster_or_npz(pre_path_obj, "pre_fire")
                post_desc = inspect_uploaded_raster_or_npz(post_path_obj, "post_fire")
                ref_desc = inspect_uploaded_raster_or_npz(ref_path_obj, "reference_mask")
                preview_meta = {
                    "pre_fire": {k: pre_desc.get(k) for k in ("detected_format", "band_count", "height", "width", "dtype")},
                    "post_fire": {k: post_desc.get(k) for k in ("detected_format", "band_count", "height", "width", "dtype")},
                    "reference_mask": ref_desc.get("detected_format"),
                }
                if model_id == "wst_mtunet":
                    ter_path = str(CABUAR_VAL_TERRAIN_DIR / "terrain_features.tif")
                    hyb_path = str(CABUAR_VAL_TERRAIN_DIR / "watershed_hybas_l12.tif")
                    wvm_path = str(CABUAR_VAL_TERRAIN_DIR / "watershed_valid_mask.tif")
                    preview_meta["wst_a5_ancillary"] = ["terrain_features.tif (5-band)", "watershed_hybas_l12.tif", "watershed_valid_mask.tif"]
                st.json(preview_meta)
                ready_to_run = satellite_src.startswith("Sentinel-2") and backend_ok
        else:
            u_pre = st.file_uploader("Pre-fire Sentinel-2 (.tif/.tiff/.npz)", type=["tif", "tiff", "npz"], key="up_pre")
            u_post = st.file_uploader("Post-fire Sentinel-2 (.tif/.tiff/.npz — optional for paired NPZ)", type=["tif", "tiff", "npz"], key="up_post")
            u_ref = st.file_uploader("Optional binary reference burn mask (.tif/.tiff/.npz)", type=["tif", "tiff", "npz"], key="up_ref")
            if model_id == "wst_mtunet":
                u_ter = st.file_uploader("Required 5-band terrain GeoTIFF (WST-MTUNet)", type=["tif", "tiff"], key="up_ter")
                u_hyb = st.file_uploader("Required HydroBASINS L12 watershed GeoTIFF (WST-MTUNet)", type=["tif", "tiff"], key="up_hyb")
                u_wvm = st.file_uploader("Optional watershed valid mask GeoTIFF", type=["tif", "tiff"], key="up_wvm")
            else:
                u_ter = u_hyb = u_wvm = None

            if u_pre is not None:
                pre_path_obj = save_uploaded_temp(u_pre)
                pre_desc = inspect_uploaded_raster_or_npz(pre_path_obj, "pre_fire")
                with st.expander("Detected Pre-fire Metadata", expanded=False):
                    st.json(pre_desc)
                if u_post is not None:
                    post_path_obj = save_uploaded_temp(u_post)
                    post_desc = inspect_uploaded_raster_or_npz(post_path_obj, "post_fire")
                elif pre_desc.get("detected_format") in ("floga_s2_paired_patch", "similipal_s2_paired_patch"):
                    post_path_obj = pre_path_obj
                    post_desc = pre_desc
                if u_ref is not None:
                    ref_path_obj = save_uploaded_temp(u_ref)
                    ref_desc = inspect_uploaded_raster_or_npz(ref_path_obj, "reference_mask")
                if u_ter is not None:
                    ter_path = str(save_uploaded_temp(u_ter))
                if u_hyb is not None:
                    hyb_path = str(save_uploaded_temp(u_hyb))
                if u_wvm is not None:
                    wvm_path = str(save_uploaded_temp(u_wvm))

                ready_to_run = (
                    satellite_src.startswith("Sentinel-2")
                    and backend_ok
                    and pre_desc is not None
                    and post_desc is not None
                    and (model_id != "wst_mtunet" or (ter_path is not None and hyb_path is not None))
                )

    st.divider()
    run_btn = st.button("▶ Run Frozen Model Inference", type="primary", disabled=not ready_to_run)
    if run_btn:
        try:
            with st.spinner(f"Running real {MODEL_REGISTRY[model_id]['name']} (seed {seed}) inference via {'FastAPI API' if use_api_mode else 'local PyTorch worker'}..."):
                if use_api_mode:
                    res = run_api_dl_inference(
                        api_url=get_backend_api_url(),
                        token=get_backend_api_token(),
                        model_id=model_id,
                        seed=seed,
                        pre_path=pre_path_obj,
                        post_path=post_path_obj,
                        reflectance_mode=reflectance_mode,
                        allow_band_order_fallback=allow_fallback,
                        threshold_override=threshold_override,
                        terrain_path=ter_path,
                        hybas_path=hyb_path,
                        watershed_valid_path=wvm_path,
                        ref_path=ref_path_obj,
                    )
                else:
                    res = run_real_dl_inference(
                        model_id=model_id,
                        seed=seed,
                        pre_desc=pre_desc,
                        post_desc=post_desc,
                        reflectance_mode=reflectance_mode,
                        allow_band_order_fallback=allow_fallback,
                        threshold_override=threshold_override,
                        terrain_path=ter_path,
                        hybas_path=hyb_path,
                        watershed_valid_path=wvm_path,
                        ref_desc=ref_desc,
                    )
                res["provenance_label"] = provenance_label
            st.session_state["last_dl_result"] = res
            st.success(f"Completed **{res['model_name']}** (seed {res['seed']}) on **`{res['device']}`** in **`{res['duration_sec']} s`**.")
        except Exception as exc:
            st.session_state.pop("last_dl_result", None)
            st.error(f"Inference failed: {exc}")

    res = st.session_state.get("last_dl_result")
    if res:
        st.subheader("3. Real Inference Output & Evaluation")
        prov = res.get("provenance_label", "UNVALIDATED / ZERO-SHOT")
        badge_cls = "pyro-badge-ok" if "VALIDATED COHORT" in prov else "pyro-badge-warn"
        st.markdown(f"<span class='{badge_cls}'>{prov}</span> &nbsp; <span class='pyro-sub'>Execution: <code>{res.get('execution_mode', 'local_subprocess')}</code></span>", unsafe_allow_html=True)
        m1, m2, m3, m4 = st.columns(4)
        with m1:
            kpi_card("Predicted Burned Pixels", f"{res['burned_pixels']:,}", f"{res['burned_pct_of_valid']}% of {res['valid_pixels']:,} valid")
        with m2:
            ha_str = f"{res['burned_area_ha']:,.2f} ha" if res.get("burned_area_ha") is not None else "N/A (no CRS)"
            kpi_card("Burned Area", ha_str, f"Device: {res['device']} · {res['duration_sec']} s")
        with m3:
            kpi_card("Threshold Used", f"{res['threshold_used']:.2f}", f"Seed {res['seed']} · {res['model_id']}")
        with m4:
            kpi_card("Georeferenced", "YES" if res.get("georeferenced") else "ARRAY ONLY", f"Polygons: {res.get('polygon_count', 0)}", "#86efac" if res.get("georeferenced") else "#fcd34d")

        if res.get("metrics"):
            mt = res["metrics"]
            st.markdown("**Evaluation Metrics (vs. supplied reference mask):**")
            ec = st.columns(6)
            for col, (lbl, key) in zip(ec, [("PR-AUC", "pr_auc"), ("Dice / F1", "dice_f1"), ("IoU", "iou"), ("Precision", "precision"), ("Recall", "recall"), ("FPR", "fp_rate")]):
                val = mt.get(key)
                col.metric(lbl, f"{val:.4f}" if val is not None else "N/A")
            st.caption(f"Confusion Matrix — TP: `{mt['tp']:,}` · FP: `{mt['fp']:,}` · TN: `{mt['tn']:,}` · FN: `{mt['fn']:,}` (evaluated on `{mt['evaluated_pixels']:,}` valid pixels)")
        else:
            st.info("No reference mask supplied — displaying prediction statistics only (no fabricated accuracy metrics).")

        ov_cols = st.columns(3 if res["files"].get("reference_mask_png") else 2)
        with ov_cols[0]:
            st.image(res["files"]["predicted_mask_png"], caption="Predicted Burned Mask (orange)", width="stretch")
        with ov_cols[1]:
            st.image(res["files"]["confidence_png"], caption="Burn Probability Overlay", width="stretch")
        if len(ov_cols) == 3 and res["files"].get("reference_mask_png"):
            with ov_cols[2]:
                st.image(res["files"]["reference_mask_png"], caption="Reference Burn Mask (cyan)", width="stretch")

        if res.get("georeferenced") and res.get("corners_wgs84"):
            xs = [c[0] for c in res["corners_wgs84"]]
            ys = [c[1] for c in res["corners_wgs84"]]
            b_wgs = [min(xs), min(ys), max(xs), max(ys)]
            gj_data = json.loads(Path(res["files"]["predicted_mask_geojson"]).read_text()) if res["files"].get("predicted_mask_geojson") else None
            fmap = make_folium_map(
                bounds_wgs84=b_wgs,
                overlays=[{"image": np.array(Image.open(res["files"]["predicted_mask_png"])), "bounds_wgs84": b_wgs, "name": "Predicted Burn Mask", "opacity": 0.85}],
                geojson_layers=[{"data": gj_data, "name": "Burned Polygons", "color": "#ff6a1a"}] if gj_data else [],
            )
            st_folium(fmap, width=None, height=440, returned_objects=[])

        st.markdown("**Download Prediction Results:**")
        dcols = st.columns(4)
        dl_specs = [
            ("predicted_mask_tif", "Mask GeoTIFF", "image/tiff"),
            ("probability_map_tif", "Probability GeoTIFF", "image/tiff"),
            ("predicted_mask_geojson", "Polygons GeoJSON", "application/geo+json"),
            ("predicted_mask_png", "Mask Overlay PNG", "image/png"),
        ]
        for col, (fkey, label, mime) in zip(dcols, dl_specs):
            fp = res["files"].get(fkey)
            if fp and Path(fp).exists():
                col.download_button(label, Path(fp).read_bytes(), file_name=Path(fp).name, mime=mime, width="stretch")
        st.download_button("Download Run Summary JSON", json.dumps(res, indent=2), file_name=f"{res['run_id']}_summary.json", mime="application/json")


# ══════════════════════════════════════════════════════════════════════════════
# PAGE 3: PRE / DURING / POST-FIRE COMPARISON (PHASE 2 SENTINEL-2 20 m)
# ══════════════════════════════════════════════════════════════════════════════
elif page == "Pre / During / Post-Fire":
    render_brand_header(
        "Pre-Fire, During-Fire & Post-Fire Comparison",
        "Real Phase 2 Sentinel-2 L2A 20 m temporal expansion (6 cloud-masked dates per season, EPSG:32645). 2021 and 2023 are never merged into one recovery curve.",
    )
    render_demo_banner()

    if not status["phase2_s2_ready"]:
        demo_wfs = load_demo_workflows()
        if not demo_wfs:
            st.warning("Phase 2 Sentinel-2 20 m COGs are stored locally only (excluded from Git/Streamlit Cloud).")
            st.stop()
        st.info(
            "**Public Demo Snapshot:** Full 6-date Phase 2 Sentinel-2 20 m COGs (892 MB) are local-only. "
            "Showing verified **2-date pre/post-fire workflow snapshots** from `sim_9dfa10d473` (2021) and `sim_a814822679` (2023), plus committed Phase 2 QA tables."
        )
        sel_p3 = st.radio("Select Similipal Fire Season", demo_wfs, format_func=lambda w: f"{w['year']} ({w['id']})", horizontal=True, key="p3_demo_season")
        sm = sel_p3["summary"]
        arts = sel_p3["artifacts"]
        s2_dates = (sm.get("dates") or {}).get("sentinel2") or ["pre", "post"]
        st.caption(f"Verified Sentinel-2 L2A pair: Pre-fire **`{s2_dates[0]}`** → Post-fire **`{s2_dates[-1]}`** (SCL cloud/shadow masked). 2021 and 2023 are kept strictly separate.")

        c1, c2, c3 = st.columns(3)
        if arts.get("pre_rgb"):
            c1.image(arts["pre_rgb"], caption=f"Pre-fire RGB ({s2_dates[0]})", width="stretch")
        if arts.get("post_rgb"):
            c2.image(arts["post_rgb"], caption=f"Post-fire RGB ({s2_dates[-1]})", width="stretch")
        if arts.get("dnbr_png"):
            c3.image(arts["dnbr_png"], caption="dNBR Change Overlay (Pre − Post)", width="stretch")

        tl = (sm.get("vegetation_s2") or {}).get("timeline") or []
        if tl:
            t_rows = [
                {
                    "date": row.get("date"),
                    "stage": row.get("stage"),
                    "NDVI_mean": (row.get("ndvi") or {}).get("mean"),
                    "NBR_mean": (row.get("nbr") or {}).get("mean"),
                    "NDMI_mean": (row.get("ndmi") or {}).get("mean"),
                    "valid_px": row.get("valid_px"),
                }
                for row in tl
            ]
            tdf = pd.DataFrame(t_rows)
            fig = go.Figure()
            for name, col_hex in [("NDVI_mean", "#3ea36b"), ("NBR_mean", "#ff6a1a"), ("NDMI_mean", "#36b5c9")]:
                fig.add_trace(go.Scatter(x=tdf["date"], y=tdf[name], mode="lines+markers", name=name.replace("_mean", ""), line=dict(color=col_hex, width=2.5), marker=dict(size=9)))
            fig.update_layout(**dark_plotly_layout(f"Similipal {sel_p3['year']} — Verified 2-Date Sentinel-2 Means (NOT 6-date recovery curve)", height=310, yaxis_title="Index Value"))
            st.plotly_chart(fig, width="stretch")
            st.dataframe(tdf, width="stretch", hide_index=True)

        if arts.get("dnbr_png") and sel_p3.get("bounds_wgs84"):
            gj_layers = []
            if arts.get("globfire_geojson"):
                gj_layers.append({"data": json.loads(Path(arts["globfire_geojson"]).read_text()), "name": "GlobFire 2021 (500 m ref)", "color": "#f5a623", "show": True})
            st_folium(
                make_folium_map(
                    bounds_wgs84=sel_p3["bounds_wgs84"],
                    overlays=[{"image": np.array(Image.open(arts["dnbr_png"])), "bounds_wgs84": sel_p3["bounds_wgs84"], "name": f"dNBR ({s2_dates[0]} → {s2_dates[-1]})", "opacity": 0.78}],
                    geojson_layers=gj_layers,
                ),
                width=None,
                height=430,
                returned_objects=[],
            )

        p2qa = load_demo_phase2_qa()
        if p2qa:
            with st.expander("Committed Phase 2 Data QA Records (S2 6-date / FIRMS VIIRS / GlobFire 2023)", expanded=False):
                if "s2_qa_df" in p2qa:
                    st.markdown("**Sentinel-2 Temporal Expansion Post-Export QA (24 COGs):**")
                    st.dataframe(p2qa["s2_qa_df"], width="stretch", hide_index=True)
                if "firms_qa" in p2qa:
                    st.markdown("**NASA FIRMS VIIRS 375 m Historical QA Summary:**")
                    st.json(p2qa["firms_qa"])
                if "globfire_2023_matches" in p2qa:
                    gf23 = p2qa["globfire_2023_matches"]
                    st.markdown(f"**GWIS GlobFire 2023 Tile Match Summary (`{len(gf23) if isinstance(gf23, list) else 'verified'}` records — contextual only):**")
                    if isinstance(gf23, list):
                        st.dataframe(pd.DataFrame(gf23), width="stretch", hide_index=True)
                    else:
                        st.json(gf23)
        st.stop()

    season = st.radio("Select Similipal Fire Season", ["2021", "2023"], horizontal=True)
    scenes = PHASE2_S2_TIMELINE[season]
    metric_view = st.selectbox("Display layer for side-by-side panels", ["True-Color RGB", "NDVI (Greenness)", "NBR (Burn Ratio)", "NDMI (Moisture)"])

    # Default trio: Pre-fire | Peak during-fire | Mid post-fire
    pre_s, dur_s, post_s = scenes[1], scenes[3], scenes[4]
    st.caption(f"Comparing **{pre_s['stage']} ({pre_s['date']})** · **{dur_s['stage']} ({dur_s['date']})** · **{post_s['stage']} ({post_s['date']})** (SCL cloud/shadow masked).")

    with st.spinner("Loading Sentinel-2 20 m COGs and computing spectral indices..."):
        sc_pre = cached_phase2_scene(season, pre_s["key"])
        sc_dur = cached_phase2_scene(season, dur_s["key"])
        sc_post = cached_phase2_scene(season, post_s["key"])

    def _panel_img(sc: Dict[str, Any]) -> np.ndarray:
        if metric_view == "True-Color RGB":
            return sc["rgb"]
        if metric_view.startswith("NDVI"):
            return colorize_index(sc["ndvi"], -0.1, 0.85, "RdYlGn")
        if metric_view.startswith("NBR"):
            return colorize_index(sc["nbr"], -0.4, 0.75, "BrBG")
        return colorize_index(sc["ndmi"], -0.35, 0.55, "BrBG")

    pcols = st.columns(3)
    for col, meta, sc in zip(pcols, [pre_s, dur_s, post_s], [sc_pre, sc_dur, sc_post]):
        with col:
            st.image(_panel_img(sc), caption=f"{meta['stage']} — {meta['date']} (valid {sc['valid_pct']}%)", width="stretch")
            st.caption(f"NDVI `{sc['mean_ndvi']}` · NBR `{sc['mean_nbr']}` · NDMI `{sc['mean_ndmi']}`")

    # Full 6-date temporal trajectory (same season ONLY)
    with st.spinner(f"Computing full 6-date {season} spectral trajectory..."):
        t_rows = []
        for s_item in scenes:
            sc = cached_phase2_scene(season, s_item["key"], max_dim=320)
            t_rows.append({"date": s_item["date"], "stage": s_item["stage"], "NDVI": sc["mean_ndvi"], "NBR": sc["mean_nbr"], "NDMI": sc["mean_ndmi"], "valid_pct": sc["valid_pct"]})
    tdf = pd.DataFrame(t_rows)

    fig = go.Figure()
    for name, color in [("NDVI", "#3ea36b"), ("NBR", "#ff6a1a"), ("NDMI", "#36b5c9")]:
        fig.add_trace(go.Scatter(x=tdf["date"], y=tdf[name], mode="lines+markers", name=name, line=dict(color=color, width=2.5), marker=dict(size=8)))
    fig.update_layout(**dark_plotly_layout(f"Similipal {season} — Sentinel-2 Mean Spectral Indices (6 Dates, SCL Masked)", height=340, yaxis_title="Index Value"))
    st.plotly_chart(fig, width="stretch")

    c_tbl, c_ctx = st.columns([0.55, 0.45])
    with c_tbl:
        st.dataframe(tdf, width="stretch", hide_index=True)
    with c_ctx:
        st.markdown("**Contextual Fire References (NOT 20 m pixel ground truth):**")
        firms_csv = FIRMS_DIR / f"firms_viirs_sp_{season}_merged.csv"
        if firms_csv.exists():
            fdf = pd.read_csv(firms_csv)
            core_n = int(fdf["in_core_bbox"].astype(str).str.lower().isin(["true", "1"]).sum()) if "in_core_bbox" in fdf.columns else len(fdf)
            st.info(f"**NASA FIRMS VIIRS 375 m SP ({season}):** `{len(fdf):,}` full-tile detections (`{core_n:,}` inside core bbox).")
        if season == "2023" and status["globfire_2023_ready"]:
            gf_p = GLOBFIRE_2023_DIR / "globfire_2023_similipal_core_3_events.geojson"
            gj = json.loads(gf_p.read_text())
            st.info(f"**GWIS GlobFire 2023 (core subset):** `{len(gj['features'])}` MCD64A1-derived event polygons (`516.80 ha` clipped in core, contextual only).")
        elif season == "2023":
            st.caption("GlobFire 2023 local subset not mounted.")

    # Interactive map with FIRMS + GlobFire 2023 overlay
    firms_map_df = None
    firms_csv = FIRMS_DIR / f"firms_viirs_sp_{season}_merged.csv"
    if firms_csv.exists():
        fdf = pd.read_csv(firms_csv)
        if "in_core_bbox" in fdf.columns:
            firms_map_df = fdf[fdf["in_core_bbox"].astype(str).str.lower().isin(["true", "1"])]
    gj_layers = []
    if season == "2023" and status["globfire_2023_ready"]:
        gj_layers.append({"data": json.loads((GLOBFIRE_2023_DIR / "globfire_2023_similipal_core_3_events.geojson").read_text()), "name": "GlobFire 2023 Core (3 events, 500 m ref)", "color": "#f5a623"})
    dnbr_approx = sc_pre["nbr"] - sc_post["nbr"]
    fmap = make_folium_map(
        bounds_wgs84=sc_post["bounds_wgs84"],
        overlays=[{"image": colorize_index(dnbr_approx, -0.2, 0.7, "fire"), "bounds_wgs84": sc_post["bounds_wgs84"], "name": f"dNBR ({pre_s['date']} → {post_s['date']})", "opacity": 0.78}],
        geojson_layers=gj_layers,
        point_df=firms_map_df,
        point_label=f"FIRMS VIIRS Core {season} (max 1,500 pts)",
    )
    st_folium(fmap, width=None, height=460, returned_objects=[])


# ══════════════════════════════════════════════════════════════════════════════
# PAGE 4: NDVI, LST, dNBR & BURN SEVERITY
# ══════════════════════════════════════════════════════════════════════════════
elif page == "NDVI, LST, dNBR & Severity":
    render_brand_header(
        "NDVI, LST, dNBR & Burn Severity Assessment",
        "Inspect verified multi-sensor Module 2 (Vegetation Change) & Module 3 (Burn Severity) outputs across Sentinel-2 L2A, Landsat 8/9 C2 L2, and MODIS MOD09GA.",
    )
    render_demo_banner()

    st.markdown(
        """
        <div class="pyro-card" style="border-color:rgba(245,166,35,0.45);">
          <span class="pyro-badge-warn">THERMAL LST: UNAVAILABLE</span>
          <span class="pyro-sub" style="margin-left:8px;">
            Sentinel-2 L2A and MODIS MOD09GA have <b>no thermal band</b>, and local Landsat 8/9 C2 L2 exports omit <code>ST_B10</code>.
            PyroTerra never fabricates Land Surface Temperature from optical bands.
          </span>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.caption(SCIENTIFIC_DISCLAIMER)

    sev_runs = safe_list_severity()
    veg_runs = safe_list_veg()
    tab_sev, tab_veg, tab_cat = st.tabs(["Burn Severity (dNBR / RdNBR / RBR)", "Vegetation Change (NDVI / NDMI)", "Sensor Catalog & Reference Audit"])

    with tab_sev:
        if not sev_runs and DEMO_MODE:
            demo_wfs = load_demo_workflows()
            if demo_wfs:
                sel_d4 = st.selectbox("Select verified precomputed severity run", demo_wfs, format_func=lambda w: f"{w['year']} · {w['name']} ({w['id']}) — S2 dNBR", key="p4_sev_demo")
                sm_d4 = sel_d4.get("summary") or {}
                sev_d = sm_d4.get("severity_s2") or {}
                linked_sev_id = (sm_d4.get("linked_analyses") or {}).get("sev_s2", sel_d4["id"])
                s2_dates = (sm_d4.get("dates") or {}).get("sentinel2") or ["pre", "post"]
                c1, c2, c3, c4 = st.columns(4)
                with c1:
                    kpi_card("Mean dNBR", f"{sev_d.get('mean_dnbr', 0):.5f}" if sev_d.get("mean_dnbr") is not None else "—", f"{s2_dates[0]} → {s2_dates[-1]}")
                with c2:
                    kpi_card("Assessed Area", f"{sev_d.get('assessed_ha', 0):,.1f} ha", f"Valid coverage: {sev_d.get('valid_coverage_pct','—')}%")
                with c3:
                    kpi_card("Thermal LST", "N/A", "ST_B10 omitted locally", "#fcd34d")
                with c4:
                    kpi_card("Ground-Truth CBI", "NONE", "USGS ref thresholds only", "#fca5a5")
                st.caption(
                    f"**Provenance:** Workflow `{sel_d4['id']}` · Linked Severity Run `{linked_sev_id}` · "
                    f"Sensor `Sentinel-2 L2A (20 m, EPSG:32645, 1660×1667)` · Dates `{s2_dates[0]} → {s2_dates[-1]}` · "
                    f"Formula `dNBR = NBR_pre − NBR_post` (SCL cloud/shadow masked)."
                )

                cls_stats = sev_d.get("classes") or []
                if cls_stats:
                    cdf = pd.DataFrame(cls_stats)[["code", "short", "range_label", "pixels", "area_ha", "pct_of_valid"]]
                    fig = go.Figure(go.Bar(x=cdf["short"], y=cdf["area_ha"], marker_color="#ff6a1a"))
                    fig.update_layout(**dark_plotly_layout(f"Similipal {sel_d4['year']} — dNBR Severity-Class Area (ha, USGS Ref Thresholds, Unvalidated)", height=320, yaxis_title="Area (ha)"))
                    st.plotly_chart(fig, width="stretch")
                    st.dataframe(cdf, width="stretch", hide_index=True)

                arts = sel_d4["artifacts"]
                if arts.get("severity_png") and sel_d4.get("bounds_wgs84"):
                    st_folium(
                        make_folium_map(
                            bounds_wgs84=sel_d4["bounds_wgs84"],
                            overlays=[{"image": np.array(Image.open(arts["severity_png"])), "bounds_wgs84": sel_d4["bounds_wgs84"], "name": "dNBR Severity Classes (USGS ref)", "opacity": 0.82}],
                        ),
                        width=None,
                        height=430,
                        returned_objects=[],
                    )
                aud = load_demo_audit_summaries()
                if "severity_audit_md" in aud:
                    with st.expander("Module 3 Independent Scientific Verification Audit", expanded=False):
                        st.markdown(aud["severity_audit_md"])
                        if "severity_formula_df" in aud:
                            st.dataframe(aud["severity_formula_df"], width="stretch", hide_index=True)
            else:
                st.info("No demo severity snapshots found in `demo_data/`.")
        elif not sev_runs:
            st.info("No saved Module 3 burn severity runs found in local `pyroterra.db`.")
        else:
            sel = st.selectbox("Select saved burn severity analysis", sev_runs, format_func=lambda r: f"{r['name']} — {r['sensor']} ({r['id']})")
            s = sel.get("summary") or {}
            indices = s.get("indices") or {}
            dnbr_stats = indices.get("dnbr") or indices.get("dNBR") or {}
            dnbr_mean = dnbr_stats.get("mean")
            grid = s.get("grid") or {}
            res_m = grid.get("native_res_m") or grid.get("pixel_size_m") or "?"
            c1, c2, c3, c4 = st.columns(4)
            with c1:
                kpi_card("Mean dNBR", f"{dnbr_mean:.5f}" if dnbr_mean is not None else "—", f"{s.get('pre_date','')} → {s.get('post_date','')}")
            with c2:
                kpi_card("Sensor / Grid", s.get("sensor_name", sel["sensor"]), f"{grid.get('crs','')} · {res_m} m")
            with c3:
                kpi_card("Thermal LST", "N/A", "ST_B10 omitted locally", "#fcd34d")
            with c4:
                kpi_card("Ground-Truth CBI", "NONE", "Spectral thresholds only", "#fca5a5")
            st.caption(
                f"**Provenance:** Severity Run `{sel['id']}` · Sensor `{s.get('sensor_name', sel['sensor'])} ({res_m} m, {grid.get('width','?')}×{grid.get('height','?')})` · "
                f"Dates `{s.get('pre_date','')} → {s.get('post_date','')}` · Common valid px: `{grid.get('common_valid_pixels','?')}` · "
                f"Formula `dNBR = NBR_pre − NBR_post` (matches Similipal Hub `linked_analyses.sev_s2` for the same S2 run)."
            )

            cls_stats = s.get("classes") or s.get("class_distribution") or s.get("severity_classes") or []
            if cls_stats:
                cdf = pd.DataFrame(cls_stats)
                x_col = "short" if "short" in cdf.columns else "label"
                if "area_ha" in cdf.columns and x_col in cdf.columns:
                    fig = go.Figure(go.Bar(x=cdf[x_col], y=cdf["area_ha"], marker_color="#ff6a1a"))
                    fig.update_layout(**dark_plotly_layout("dNBR Severity-Class Area (ha — USGS Ref Thresholds, Unvalidated)", height=320, yaxis_title="Area (ha)"))
                    st.plotly_chart(fig, width="stretch")
                show_cols = [c for c in ("code", "short", "label", "range_label", "pixels", "area_ha", "pct_of_valid") if c in cdf.columns]
                st.dataframe(cdf[show_cols] if show_cols else cdf, width="stretch", hide_index=True)

            arts = sel.get("artifacts") or {}
            b_wgs = sel.get("bounds_wgs84")
            png_sev = arts.get("severity_classes_png")
            if png_sev and Path(png_sev).exists() and b_wgs:
                fmap = make_folium_map(
                    bounds_wgs84=b_wgs,
                    overlays=[{"image": np.array(Image.open(png_sev)), "bounds_wgs84": b_wgs, "name": "dNBR Severity Classes", "opacity": 0.82}],
                )
                st_folium(fmap, width=None, height=430, returned_objects=[])
            elif png_sev and Path(png_sev).exists():
                st.image(png_sev, caption="dNBR Severity Classes", width="stretch")

            dl_c = st.columns(4)
            for col, (k, lbl, mime) in zip(dl_c, [("dnbr_tif", "dNBR GeoTIFF", "image/tiff"), ("severity_classes_tif", "Severity Classes GeoTIFF", "image/tiff"), ("summary_csv", "Summary CSV", "text/csv"), ("report_pdf", "Report PDF", "application/pdf")]):
                fp = arts.get(k)
                if fp and Path(fp).exists():
                    col.download_button(lbl, Path(fp).read_bytes(), file_name=f"{sel['id']}_{Path(fp).name}", mime=mime, width="stretch")

    with tab_veg:
        if not veg_runs and DEMO_MODE:
            demo_wfs = load_demo_workflows()
            if demo_wfs:
                sel_v4 = st.selectbox("Select verified precomputed vegetation run", demo_wfs, format_func=lambda w: f"{w['year']} · {w['name']} ({w['id']}) — S2 Change", key="p4_veg_demo")
                veg_d = (sel_v4.get("summary") or {}).get("vegetation_s2") or {}
                k1, k2, k3 = st.columns(3)
                with k1:
                    kpi_card("Mean dNDVI", f"{veg_d.get('mean_dndvi', '—')}", "Spectral greenness delta")
                with k2:
                    kpi_card("Mean dNDMI", f"{veg_d.get('mean_dndmi', '—')}", "Moisture index delta")
                with k3:
                    kpi_card("Mean dNBR", f"{veg_d.get('mean_dnbr', '—')}", "2-date assessment (NOT long-term recovery)")
                cc = veg_d.get("change_classes") or []
                if cc:
                    st.dataframe(pd.DataFrame(cc)[["code", "label", "pixels", "pct_of_valid"]], width="stretch", hide_index=True)
                arts = sel_v4["artifacts"]
                vc = st.columns(2)
                if arts.get("dndvi_png"):
                    vc[0].image(arts["dndvi_png"], caption="dNDVI Change Map", width="stretch")
                if arts.get("dndmi_png"):
                    vc[1].image(arts["dndmi_png"], caption="dNDMI Change Map", width="stretch")
                aud = load_demo_audit_summaries()
                if "veg_audit_md" in aud:
                    with st.expander("Module 2 Independent Scientific Verification Audit", expanded=False):
                        st.markdown(aud["veg_audit_md"])
                        if "veg_formula_df" in aud:
                            st.dataframe(aud["veg_formula_df"], width="stretch", hide_index=True)
            else:
                st.info("No demo vegetation snapshots found in `demo_data/`.")
        elif not veg_runs:
            st.info("No saved Module 2 vegetation change runs found in local `pyroterra.db`.")
        else:
            vsel = st.selectbox("Select saved vegetation change analysis", veg_runs, format_func=lambda r: f"{r['name']} — {r['sensor']} ({r['id']})")
            vs = vsel.get("summary") or {}
            tl = vs.get("timeline") or []
            if tl:
                vdf = pd.DataFrame(tl)
                st.dataframe(vdf, width="stretch", hide_index=True)
            varts = vsel.get("artifacts") or {}
            for key, cap in [("dndvi_png", "dNDVI Change Map"), ("change_classes_png", "Vegetation Change Classes")]:
                p = varts.get(key)
                if p and Path(p).exists():
                    st.image(p, caption=cap, width="stretch")

    with tab_cat:
        st.markdown("**Available Multi-Sensor Datasets (Zero locked test data):**")
        cat_rows = [] if DEMO_MODE else [{"id": d["id"], "name": d["name"], "sensor": d["sensor"], "res_m": d["native_res_m"], "has_thermal_lst": d.get("has_thermal_lst", False)} for d in build_severity_catalog()]
        if cat_rows:
            st.dataframe(pd.DataFrame(cat_rows), width="stretch", hide_index=True)
        else:
            st.caption("Local raw multi-sensor GeoTIFF catalog is mounted only in local/Docker deployments. Reference-label audit metadata is shown below.")
        st.markdown("**Reference-Label Audit:**")
        st.dataframe(pd.DataFrame(REFERENCE_LABEL_AUDIT["datasets"]), width="stretch", hide_index=True)


# ══════════════════════════════════════════════════════════════════════════════
# PAGE 5: SIMILIPAL UNIFIED HUB (2021 vs 2023)
# ══════════════════════════════════════════════════════════════════════════════
elif page == "Similipal Hub (2021 vs 2023)":
    render_brand_header(
        "Similipal Unified Wildfire Hub",
        "Switch between verified Similipal 2021 & 2023 workflows with strict 5-category separation of predictions, refinement, coarse context, and spectral severity.",
    )
    render_demo_banner()

    wfs = load_demo_workflows() if DEMO_MODE else safe_list_workflows()
    if not wfs:
        st.warning("No saved Similipal workflows found.")
        st.stop()

    active = st.selectbox("Active Workflow", wfs, format_func=lambda w: f"{w['season_id']} · {w['name']} ({w['id']})")
    s = active.get("summary") or {}
    det = s.get("detection") or {}
    ref = s.get("refinement") or {}
    sev = s.get("severity_s2") or {}
    veg = s.get("vegetation_s2") or {}
    mcd = det.get("coarse_mcd64a1_comparison") or {}

    k1, k2, k3, k4, k5 = st.columns(5)
    with k1:
        kpi_card("1. Zero-Shot Predicted", f"{det.get('burned_area_ha', 0):,.1f} ha", f"{det.get('model_id','')} s{det.get('seed','')} · Unvalidated")
    with k2:
        kpi_card("2. Refined (M1)", f"{ref.get('refined_burned_ha', 0):,.1f} ha", f"+{ref.get('added_pixels',0)} / -{ref.get('removed_pixels',0)} px", "#eef2ef")
    with k3:
        kpi_card("3. MCD64A1 Context", f"IoU {mcd.get('iou', '—')}", "500 m context ONLY · NOT truth", "#38bdf8")
    with k4:
        kpi_card("4. Spectral Severity", f"dNBR {sev.get('mean_dnbr', '—')}", f"High: {sev.get('high_ha', 0):,.0f} ha (USGS ref)", "#fb923c")
    with k5:
        kpi_card("5. Validated Truth", "UNAVAILABLE", f"dNDVI {veg.get('mean_dndvi','—')} · dNDMI {veg.get('mean_dndmi','—')}", "#fca5a5")

    _linked = s.get("linked_analyses") or {}
    _s2_dates = (s.get("dates") or {}).get("sentinel2") or ["pre", "post"]
    st.caption(
        f"**Severity Provenance:** Workflow `{active['id']}` → Linked S2 Severity Run `{_linked.get('sev_s2','—')}` · "
        f"`Sentinel-2 L2A (20 m, EPSG:32645, 1660×1667)` · `{_s2_dates[0]} → {_s2_dates[-1]}` · "
        f"`dNBR = NBR_pre − NBR_post` · Companion Landsat/MODIS runs (`{_linked.get('sev_landsat','—')}`, `{_linked.get('sev_modis','—')}`) are separate sensors/resolutions."
    )

    arts = active.get("artifacts") or {}
    b_wgs = active.get("bounds_wgs84")
    overlays = []
    for k, lbl, op in [
        ("severity_png", "S2 dNBR Severity (USGS ref)", 0.78),
        ("refined_mask_png", "Refined Burned Mask (M1)", 0.85),
        ("pred_mask_png", "Zero-Shot Pred Mask", 0.80),
        ("refinement_diff_png", "Refinement Diff (Added/Removed)", 0.85),
    ]:
        p = arts.get(k)
        if p and Path(p).exists() and b_wgs:
            overlays.append({"image": np.array(Image.open(p)), "bounds_wgs84": b_wgs, "name": lbl, "opacity": op, "show": (k == "severity_png")})
    gj_layers = []
    rp = arts.get("refined_polygons_geojson")
    if rp and Path(rp).exists():
        gj_layers.append({"data": json.loads(Path(rp).read_text()), "name": "Refined Polygons", "color": "#ff6a1a", "show": True})
    gp = arts.get("globfire_geojson")
    if gp and Path(gp).exists():
        gj_layers.append({"data": json.loads(Path(gp).read_text()), "name": "GlobFire 2021 (500 m ref)", "color": "#f5a623", "show": False})

    if b_wgs:
        st_folium(make_folium_map(bounds_wgs84=b_wgs, overlays=overlays, geojson_layers=gj_layers), width=None, height=480, returned_objects=[])

    if arts.get("refinement_accounting_csv") and Path(arts["refinement_accounting_csv"]).exists():
        with st.expander("Phase 1 Refinement Accounting Table (by Severity Class)", expanded=False):
            st.dataframe(pd.read_csv(arts["refinement_accounting_csv"]), width="stretch", hide_index=True)

    st.markdown(f"**Exports for `{active['id']}` ({active['season_id']}):**")
    export_specs = [
        ("report_pdf", "PDF Report", "application/pdf"),
        ("assessment_csv", "Summary CSV", "text/csv"),
        ("assessment_json", "Manifest JSON", "application/json"),
        ("refinement_accounting_csv", "Refinement CSV", "text/csv"),
        ("refined_mask_tif", "Refined GeoTIFF", "image/tiff"),
        ("dnbr_tif", "dNBR GeoTIFF", "image/tiff"),
    ]
    avail_exports = [(k, lbl, mime) for k, lbl, mime in export_specs if arts.get(k) and Path(arts[k]).exists()]
    if avail_exports:
        dcols = st.columns(len(avail_exports))
        for col, (k, lbl, mime) in zip(dcols, avail_exports):
            p = arts[k]
            col.download_button(lbl, Path(p).read_bytes(), file_name=f"{active['id']}_{Path(p).name}", mime=mime, width="stretch")


# ══════════════════════════════════════════════════════════════════════════════
# PAGE 6: BENCHMARKS & STREAMLIT CLOUD DEPLOYMENT NOTES
# ══════════════════════════════════════════════════════════════════════════════
elif page == "Benchmarks & Cloud Guide":
    render_brand_header(
        "Model Benchmarks & Deployment Architecture",
        "Verified CaBuAr Harmonized V1 validation-cohort comparison (never locked test split) and Streamlit Community Cloud resource constraints.",
    )
    render_demo_banner()

    b_dir = BENCHMARKS_DIR / "cabuar_val_a1_a3_a5_a7"
    rank_csv = b_dir / "model_ranking.csv"
    if rank_csv.exists():
        st.subheader("CaBuAr Harmonized V1 Validation Ranking (A1 / A3 / A5 / A7)")
        rdf = pd.read_csv(rank_csv)
        st.dataframe(rdf, width="stretch", hide_index=True)
        figs = sorted((b_dir / "figures").glob("*.png")) if (b_dir / "figures").exists() else []
        if figs:
            fcols = st.columns(min(2, len(figs)))
            for idx, fp in enumerate(figs[:4]):
                fcols[idx % 2].image(str(fp), caption=fp.name, width="stretch")
    else:
        st.info("Local benchmark artifacts not mounted on this host.")

    ref_csv = BENCHMARKS_DIR / "refinement_val_cohort" / "config_summary.csv"
    if ref_csv.exists():
        with st.expander("Module 1 Full-Cohort Boundary Refinement Summary (CaBuAr Val)", expanded=False):
            st.dataframe(pd.read_csv(ref_csv), width="stretch", hide_index=True)

    st.divider()
    st.subheader("GPU, Memory & Storage Reality Check (Streamlit Community Cloud)")
    st.markdown(
        """
        | Constraint | Streamlit Community Cloud (Free) | PyroTerra Full Local Stack | Recommendation |
        |---|---|---|---|
        | **RAM** | ~1 GB (shared CPU) | 4–8 GB recommended for `torch` + `rasterio` tiling | Good for previews/charts & small 512×512 CPU inference; large `1660×1667` scenes need a **4–8 GB VM / Hugging Face Spaces / Docker host**. |
        | **GPU** | None (CPU-only) | Apple MPS / CUDA / CPU | `MTU-Net` & `Siamese U-Net (A1)` run on CPU in seconds for `512×512` patches; full-scene inference is slower on CPU. |
        | **Checkpoints** | Not in Git (`367.8 MB` total) | Local `wildfire_v2/results/v29_model_training/` | Host frozen `.pt` files in private R2/S3 or Hugging Face Hub and download on startup with SHA-256 verification. |
        | **Satellite Archives** | Ephemeral small disk | `~15 GB` total (`similipal_gee`, `cabuar`, `phase2`, `gabam_2021`) | Never commit raw imagery/zips to Git; mount read-only volume or serve COGs from Cloudflare R2 / S3. |
        """
    )
