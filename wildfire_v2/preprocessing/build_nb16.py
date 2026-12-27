"""Build Notebook 16 for PyroTerra V2.7A (FireSR audit & sample verification)."""

from __future__ import annotations

from pathlib import Path
import nbformat as nbf

NB_PATH = Path(__file__).resolve().parents[1] / "notebooks" / "16_v27_firesr_collection_preprocessing.ipynb"

cells = [
    nbf.v4.new_markdown_cell(
        "# PyroTerra V2.7A — FireSR Dataset Collection, Compatibility Audit & Preprocessing\n\n"
        "Audits the official **`FireSR`** Zenodo dataset (`10.5281/zenodo.13384289`, `CC-BY-4.0`, "
        "Eric Brune / KTH, `2024-08-28`) across all **`1,079`** Canadian wildfire events (`2017–2023`, >2,000 ha, NBAC), "
        "plus two verified complete sample tuples (`CA_2017_AB_204`, `CA_2017_AB_2418`) extracted via HTTP Range `200 MiB` "
        "stream-peek **without** downloading the infeasible `73.417 GB` monolithic `.tar.gz` archive (free disk: `100 GiB`).\n\n"
        "**Strict boundaries:** Zero model training, zero architecture edits, zero fabricated bands or pre-fire imagery."
    ),
    nbf.v4.new_code_cell(
        "import json, sys\n"
        "from pathlib import Path\n"
        "import numpy as np\n"
        "import pandas as pd\n"
        "import matplotlib\n"
        "matplotlib.use('Agg')\n"
        "import matplotlib.pyplot as plt\n"
        "from matplotlib.colors import ListedColormap\n"
        "import rasterio\n"
        "import torch\n\n"
        "PROJECT_ROOT = Path('/Users/pragya/Downloads/Papers major/wildfire_project')\n"
        "V2_ROOT = PROJECT_ROOT / 'wildfire_v2'\n"
        "if str(PROJECT_ROOT) not in sys.path:\n"
        "    sys.path.insert(0, str(PROJECT_ROOT))\n\n"
        "RES_DIR = V2_ROOT / 'results' / 'v27_firesr'\n"
        "FIG_DIR = RES_DIR / 'figures'\n"
        "FIG_DIR.mkdir(parents=True, exist_ok=True)\n"
        "SAMP_RAW = V2_ROOT / 'data' / 'raw' / 'firesr' / 'verified_samples'\n"
        "SAMP_TER = V2_ROOT / 'data' / 'processed' / 'firesr' / 'verified_samples_terrain'\n\n"
        "summary = json.loads((RES_DIR / 'firesr_prefix_audit_summary.json').read_text())\n"
        "ter_sum = json.loads((RES_DIR / 'firesr_sample_terrain_summary.json').read_text())\n"
        "df = pd.read_csv(RES_DIR / 'firesr_event_split_manifest.csv')\n"
        "print(f'Total events: {len(df)} | All pre==post==MODIS: {summary[\"all_1079_exact_match_pre_post_modis\"]}')\n"
        "print(f'MODIS NaN events: {summary[\"events_with_modis_nans\"]} ({summary[\"total_modis_nan_px\"]} px)')\n"
        "print(f'Internal overlaps (IoU>=0.1): {summary[\"internal_overlap_pairs_iou_ge_0_1\"]} (cross-split: {summary[\"internal_cross_split_overlap_pairs_iou_ge_0_1\"]})')\n"
        "print(f'Cross-dataset overlaps: {summary[\"cross_dataset_overlap_counts\"]}')"
    ),
    nbf.v4.new_markdown_cell("## 1. Verified Real Sample QA (S2 Post 3-band, MODIS 250 m, NBAC Pre/Post Masks)"),
    nbf.v4.new_code_cell(
        "def stretch3(arr_3hw, pmin=2, pmax=98):\n"
        "    out = np.zeros((arr_3hw.shape[1], arr_3hw.shape[2], 3), dtype=np.float32)\n"
        "    for i in range(3):\n"
        "        v = arr_3hw[i]\n"
        "        fin = v[np.isfinite(v)]\n"
        "        lo, hi = np.percentile(fin, [pmin, pmax])\n"
        "        out[..., i] = np.clip((np.nan_to_num(v, nan=lo) - lo) / max(hi - lo, 1e-6), 0, 1)\n"
        "    return out\n\n"
        "fig, axes = plt.subplots(2, 4, figsize=(18, 8.5))\n"
        "for r, eid in enumerate(['CA_2017_AB_204', 'CA_2017_AB_2418']):\n"
        "    with rasterio.open(SAMP_RAW / 'S2/post' / f'{eid}.tif') as s: s2 = s.read()\n"
        "    with rasterio.open(SAMP_RAW / 'MODIS' / f'{eid}.tif') as s: mod = s.read()\n"
        "    with rasterio.open(SAMP_RAW / 'mask/pre' / f'{eid}.tif') as s: mp = s.read(1)\n"
        "    with rasterio.open(SAMP_RAW / 'mask/post' / f'{eid}.tif') as s: mq = s.read(1)\n"
        "    axes[r,0].imshow(stretch3(s2)); axes[r,0].set_title(f'{eid} S2/post (B12,B08,B04, 20m)')\n"
        "    axes[r,1].imshow(stretch3(mod)); axes[r,1].set_title(f'MODIS (B7,B2,B1, 250m, NaN={int((~np.all(np.isfinite(mod),0)).sum())})')\n"
        "    axes[r,2].imshow(mp, cmap=ListedColormap(['#1f2937','#f59e0b']), vmin=0, vmax=1); axes[r,2].set_title(f'NBAC mask/pre ({int(mp.sum()):,} px)')\n"
        "    axes[r,3].imshow(mq, cmap=ListedColormap(['#1f2937','#ef4444']), vmin=0, vmax=1); axes[r,3].set_title(f'NBAC mask/post ({int(mq.sum()):,} px)')\n"
        "    for c in range(4): axes[r,c].axis('off')\n"
        "plt.tight_layout()\n"
        "p1 = FIG_DIR / 'qa_firesr_sample_s2_modis_masks.png'\n"
        "plt.savefig(p1, dpi=150, bbox_inches='tight'); plt.close(fig)\n"
        "print('Saved', p1)"
    ),
    nbf.v4.new_markdown_cell("## 2. Aligned Copernicus DEM GLO-30 & HydroBASINS L12 (CA_2017_AB_2418 — Rockies)"),
    nbf.v4.new_code_cell(
        "eid = 'CA_2017_AB_2418'\n"
        "tdir = SAMP_TER / eid\n"
        "with rasterio.open(tdir / 'terrain_features.tif') as ts: ter = ts.read()\n"
        "with rasterio.open(tdir / 'watershed_hybas_l12.tif') as hs: ws = hs.read(1); ws_dt = hs.dtypes[0]\n"
        "fig, axes = plt.subplots(2, 3, figsize=(16, 10))\n"
        "titles = ['Elevation (m, GLO-30 30m→20m)', 'Slope (deg, UTM 32611 Horn 3×3)', 'Aspect sin(θ)', 'Aspect cos(θ)', 'Relative Elevation / TPI (990 m)']\n"
        "cmaps = ['terrain', 'magma', 'coolwarm', 'coolwarm', 'PuOr_r']\n"
        "for i in range(5):\n"
        "    ax = axes.ravel()[i]\n"
        "    im = ax.imshow(ter[i], cmap=cmaps[i]); ax.set_title(titles[i]); ax.axis('off')\n"
        "    plt.colorbar(im, ax=ax, fraction=0.046)\n"
        "uniq = np.unique(ws[ws > 0])\n"
        "vis = np.zeros_like(ws, dtype=np.float32)\n"
        "for k, uid in enumerate(uniq, 1): vis[ws == uid] = k\n"
        "axes[1,2].imshow(vis, cmap='tab20')\n"
        "axes[1,2].set_title(f'HydroBASINS L12 ({ws_dt}, {len(uniq)} basins, max={int(ws.max())})')\n"
        "axes[1,2].axis('off')\n"
        "plt.tight_layout()\n"
        "p2 = FIG_DIR / 'qa_firesr_sample_terrain_watersheds.png'\n"
        "plt.savefig(p2, dpi=150, bbox_inches='tight'); plt.close(fig)\n"
        "print('Saved', p2)"
    ),
    nbf.v4.new_markdown_cell("## 3. All 1,079 Canadian FireSR Events — Map, Temporal Split & Distributions"),
    nbf.v4.new_code_cell(
        "fig, axes = plt.subplots(1, 3, figsize=(18, 5))\n"
        "colors = {'train':'#2563eb', 'val':'#f59e0b', 'test':'#dc2626'}\n"
        "for sp in ['train','val','test']:\n"
        "    s = df[df['proposed_split']==sp]\n"
        "    axes[0].scatter(0.5*(s['lon_min']+s['lon_max']), 0.5*(s['lat_min']+s['lat_max']), s=16, alpha=0.75, color=colors[sp], label=f'{sp} ({len(s)})')\n"
        "axes[0].set_title('All 1,079 FireSR Events Across Canada\\n(0 overlap w/ FLOGA, CaBuAr, Wildfires-CEMS)')\n"
        "axes[0].set_xlabel('Longitude'); axes[0].set_ylabel('Latitude'); axes[0].grid(alpha=0.3); axes[0].legend()\n"
        "ct = pd.crosstab(df['year'], df['proposed_split'])[['train','val','test']]\n"
        "ct.plot(kind='bar', stacked=True, ax=axes[1], color=['#2563eb','#f59e0b','#dc2626'])\n"
        "axes[1].set_title('Events by Year (2017–2023)\\nProposed: 2017–2021 train / 2022 val / 2023 test')\n"
        "axes[1].set_xlabel('Year'); axes[1].set_ylabel('Events')\n"
        "axes[2].hist(df['burned_pct'], bins=25, color='#dc2626', alpha=0.8, edgecolor='white')\n"
        "axes[2].axvline(df['burned_pct'].median(), color='black', ls='--', label=f'Median {df[\"burned_pct\"].median():.1f}%')\n"
        "axes[2].set_title('NBAC Burned Fraction (1,079 Events)')\n"
        "axes[2].set_xlabel('Burned Pixels (%)'); axes[2].set_ylabel('Events'); axes[2].legend()\n"
        "plt.tight_layout()\n"
        "p3 = FIG_DIR / 'qa_firesr_1079_events_overview.png'\n"
        "plt.savefig(p3, dpi=150, bbox_inches='tight'); plt.close(fig)\n"
        "print('Saved', p3)"
    ),
    nbf.v4.new_markdown_cell("## 4. Strict Model-Incompatibility Refusal Verification"),
    nbf.v4.new_code_cell(
        "from wildfire_v2.preprocessing.firesr_io import REFUSED_CANONICAL_V24_MODES, validate_firesr_mode, FIRESR_S2_3_BANDS, FIRESR_MISSING_FROM_CANONICAL_9\n"
        "print('FireSR S2 bands:', FIRESR_S2_3_BANDS)\n"
        "print('Missing from CANONICAL_S2_9 (7/9):', FIRESR_MISSING_FROM_CANONICAL_9)\n"
        "for bad in REFUSED_CANONICAL_V24_MODES:\n"
        "    try:\n"
        "        validate_firesr_mode(bad)\n"
        "        raise AssertionError(f'{bad} should have raised ValueError!')\n"
        "    except ValueError as e:\n"
        "        print(f'[REFUSED OK] {bad}: {str(e)[:75]}...')\n"
        "print('NOTEBOOK 16 COMPLETE.')"
    ),
]

nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}})
NB_PATH.parent.mkdir(parents=True, exist_ok=True)
nbf.write(nb, NB_PATH)
print(f"Wrote {NB_PATH} ({len(cells)} cells)")
