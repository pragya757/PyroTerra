"""Build Notebook 19 for PyroTerra V2.9 Stage 1 — CaBuAr Verification."""

from __future__ import annotations

from pathlib import Path
import nbformat as nbf

NB_PATH = Path(__file__).resolve().parents[1] / "notebooks" / "19_v29_stage1_cabuar_verification.ipynb"

cells = [
    nbf.v4.new_markdown_cell(
        "# PyroTerra V2.9 — Stage 1: CaBuAr Dataset & Event-Level Split Verification\n\n"
        "Complete read-only verification of **CaBuAr** before launching Stage 2 (`MTUNet` training smoke test). "
        "Reconciles `602` patches / `318` events / `424` paired / **`422` paired+terrain (`66` in test)**, "
        "verifies all `424` NPZs + `422` terrain GeoTIFFs, audits `162` cross-split fixed-grid overlaps, "
        "checks normalization provenance, and runs `batch_size=2` forward-pass smoke checks on **CPU + Apple MPS**.\n\n"
        "**Strict safeguards:** Zero training, zero tuning, zero edits to datasets, splits, norm configs, or models."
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
        "import torch\n"
        "from torch.utils.data import DataLoader\n\n"
        "PROJECT_ROOT = Path('/Users/pragya/Downloads/Papers major/wildfire_project')\n"
        "V2_ROOT = PROJECT_ROOT / 'wildfire_v2'\n"
        "if str(PROJECT_ROOT) not in sys.path:\n"
        "    sys.path.insert(0, str(PROJECT_ROOT))\n\n"
        "PROC_ROOT = V2_ROOT / 'data/processed/cabuar'\n"
        "SPLIT_CSV = PROC_ROOT / 'metadata/cabuar_split_manifest.csv'\n"
        "SPEC_NORM = V2_ROOT / 'configs/cabuar_train_norm_stats.json'\n"
        "TER_NORM = V2_ROOT / 'configs/cabuar_terrain_norm_stats.json'\n"
        "OUT_DIR = V2_ROOT / 'results/v29_stage1_cabuar_verification'\n"
        "FIG_DIR = OUT_DIR / 'figures'\n"
        "FIG_DIR.mkdir(parents=True, exist_ok=True)\n\n"
        "split_df = pd.read_csv(OUT_DIR / 'cabuar_split_reverification.csv')\n"
        "elig_df = pd.read_csv(OUT_DIR / 'model_specific_sample_eligibility.csv')\n"
        "chk_df = pd.read_csv(OUT_DIR / 'data_integrity_check.csv')\n"
        "ver = json.loads((OUT_DIR / 'v29_stage1_verification.json').read_text())\n"
        "print('=== Split Reverification ===')\n"
        "print(split_df.to_string(index=False))\n"
        "print('\\n=== Model-Specific Eligibility ===')\n"
        "print(elig_df.to_string(index=False))\n"
        "print(f\"\\nVerification status: {ver['status']} ({ver['checks_passed']}/{ver['checks_total']} PASS)\")"
    ),
    nbf.v4.new_markdown_cell("## 1. Sample Pre-Fire, Post-Fire, Mask, Terrain & HydroBASINS L12 QA Visualization"),
    nbf.v4.new_code_cell(
        "from wildfire_v2.preprocessing.cabuar_io import CaBuArDataset\n"
        "ds_wst = CaBuArDataset(PROC_ROOT, SPLIT_CSV, 'train', 'wst_mtunet', SPEC_NORM, TER_NORM)\n"
        "# Pick a train sample with substantial burned pixels\n"
        "mf = ds_wst.manifest\n"
        "pick_idx = int(mf['burned_px'].idxmax())\n"
        "s = ds_wst[pick_idx]\n"
        "print('Sample:', s['sample_id'], '| event:', s['event_id'], '| x_pre:', tuple(s['x_pre'].shape), '| x_terrain:', tuple(s['x_terrain'].shape), '| ws_dtype:', s['watershed_ids'].dtype)\n\n"
        "def fcc(x9):\n"
        "    # Canonical 9 bands: B12=8, B8A=6, B04=2\n"
        "    arr = x9[[8, 6, 2]].numpy()\n"
        "    out = np.zeros((arr.shape[1], arr.shape[2], 3), dtype=np.float32)\n"
        "    for i in range(3):\n"
        "        lo, hi = np.percentile(arr[i], [2, 98])\n"
        "        out[..., i] = np.clip((arr[i] - lo) / max(hi - lo, 1e-6), 0, 1)\n"
        "    return out\n\n"
        "fig, axes = plt.subplots(2, 4, figsize=(17, 8.5))\n"
        "axes[0,0].imshow(fcc(s['x_pre'])); axes[0,0].set_title(f\"Pre-fire SWIR FCC\\n{s['sample_id'][:14]}\")\n"
        "axes[0,1].imshow(fcc(s['x_post'])); axes[0,1].set_title('Post-fire SWIR FCC (B12/B8A/B04)')\n"
        "axes[0,2].imshow(s['mask'][0].numpy(), cmap=ListedColormap(['#1f2937','#ef4444']), vmin=0, vmax=1); axes[0,2].set_title('CAL FIRE Binary Mask')\n"
        "axes[0,3].imshow(s['valid_mask'].numpy(), cmap='gray', vmin=0, vmax=1); axes[0,3].set_title('Valid Pixel Mask')\n"
        "axes[1,0].imshow(s['x_terrain'][0].numpy(), cmap='terrain'); axes[1,0].set_title('Elevation (z-scored)')\n"
        "axes[1,1].imshow(s['x_terrain'][1].numpy(), cmap='magma'); axes[1,1].set_title('Slope (z-scored)')\n"
        "axes[1,2].imshow(s['x_terrain'][4].numpy(), cmap='PuOr_r'); axes[1,2].set_title('Relative Elev / TPI (z-scored)')\n"
        "ws = s['watershed_ids'].numpy()\n"
        "uniq = np.unique(ws[ws > 0])\n"
        "vis = np.zeros_like(ws, dtype=np.float32)\n"
        "for k, uid in enumerate(uniq, 1): vis[ws == uid] = k\n"
        "axes[1,3].imshow(vis, cmap='tab20'); axes[1,3].set_title(f'HydroBASINS L12 (int64, {len(uniq)} basins)')\n"
        "for ax in axes.ravel(): ax.axis('off')\n"
        "plt.tight_layout()\n"
        "p_fig = FIG_DIR / 'v29_stage1_cabuar_sample_qa.png'\n"
        "plt.savefig(p_fig, dpi=150, bbox_inches='tight'); plt.close(fig)\n"
        "print('Saved', p_fig)"
    ),
    nbf.v4.new_markdown_cell("## 2. Normalization Check & Integrity Table"),
    nbf.v4.new_code_cell(
        "sn = json.loads(SPEC_NORM.read_text())['cabuar_s2_l2a_9band']\n"
        "tn = json.loads(TER_NORM.read_text())['cabuar_terrain_5band_land_only']\n"
        "print('Spectral norm:', sn['computed_from_split'], '| val/test:', sn['uses_val_or_test_pixels'], '| scale:', sn['reflectance_scale_factor'], '| px:', f\"{sn['valid_pixels']:,}\")\n"
        "print('Terrain norm :', tn['computed_from_split'], '| val/test:', tn['uses_val_or_test_pixels'], '| hybas_norm:', tn['hybas_id_normalized'])\n"
        "print('\\n=== All 17 Automated Integrity Checks ===')\n"
        "print(chk_df.to_string(index=False))\n"
        "print('\\nNOTEBOOK 19 COMPLETE — READY FOR STAGE 2 REVIEW (NO TRAINING STARTED).')"
    ),
]

nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}})
NB_PATH.parent.mkdir(parents=True, exist_ok=True)
nbf.write(nb, NB_PATH)
print(f"Wrote {NB_PATH} ({len(cells)} cells)")
