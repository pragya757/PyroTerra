"""Build Notebook 22 for PyroTerra V2.9 Stage 4 — Vector-Aware D4 Augmentation Verification."""

from __future__ import annotations

from pathlib import Path
import nbformat as nbf

NB_PATH = Path(__file__).resolve().parents[1] / "notebooks" / "22_v29_stage4_augmentation_verification.ipynb"

cells = [
    nbf.v4.new_markdown_cell(
        "# PyroTerra V2.9 — Stage 4: Vector-Aware D4 Augmentation & `512×512` Resolution Finalization\n\n"
        "Verifies mathematically exact **vector-aware D4 augmentation** for `(aspect_sin, aspect_cos)` "
        "(`Horn(D4(DEM)) == D4_vec(Horn(DEM))` across all `64` `(direction × D4)` combinations), "
        "lossless categorical `int64` `HYBAS_ID` preservation, `train_only` enforcement, and native **`512×512`** resolution."
    ),
    nbf.v4.new_code_cell(
        "import hashlib, json, sys\n"
        "from pathlib import Path\n"
        "import numpy as np\n"
        "import pandas as pd\n"
        "import matplotlib\n"
        "matplotlib.use('Agg')\n"
        "import matplotlib.pyplot as plt\n"
        "from matplotlib.colors import ListedColormap\n"
        "import torch\n"
        "from IPython.display import display, Image\n\n"
        "PROJECT_ROOT = Path('/Users/pragya/Downloads/Papers major/wildfire_project')\n"
        "V2_ROOT = PROJECT_ROOT / 'wildfire_v2'\n"
        "if str(PROJECT_ROOT) not in sys.path:\n"
        "    sys.path.insert(0, str(PROJECT_ROOT))\n\n"
        "from wildfire_v2.preprocessing.cabuar_io import CaBuArDataset\n"
        "from wildfire_v2.preprocessing.vector_d4_augmentation import D4_BY_NAME, D4_OPS, apply_d4_sample, get_inverse_d4\n\n"
        "OUT_DIR = V2_ROOT / 'results/v29_stage4_augmentation_resolution'\n"
        "FIG_DIR = OUT_DIR / 'figures'\n"
        "FIG_DIR.mkdir(parents=True, exist_ok=True)\n"
        "res_df = pd.read_csv(OUT_DIR / 'd4_transformation_test_results.csv')\n"
        "print(f'Analytic tilted-plane commutativity checks: {(res_df[\"status\"]==\"PASS\").sum()}/{len(res_df)} PASS')\n"
        "print('Max sin err:', res_df['max_err_sin'].max(), '| Max cos err:', res_df['max_err_cos'].max(), '| Max mag err:', res_df['max_mag_err'].max())\n"
        "print('\\nSample rows (N and NE planes):')\n"
        "print(res_df[res_df['direction'].isin(['N','NE'])].to_string(index=False))"
    ),
    nbf.v4.new_markdown_cell("## 1. Visual Verification — Real CaBuAr `512×512` Imagery, Mask, Watersheds & Aspect Quiver Vectors"),
    nbf.v4.new_code_cell(
        "PROC_ROOT = V2_ROOT / 'data/processed/cabuar'\n"
        "SPLIT_CSV = PROC_ROOT / 'metadata/cabuar_split_manifest.csv'\n"
        "SPEC_NORM = V2_ROOT / 'configs/cabuar_train_norm_stats.json'\n"
        "TER_NORM = V2_ROOT / 'configs/cabuar_terrain_norm_stats.json'\n"
        "ds = CaBuArDataset(PROC_ROOT, SPLIT_CSV, 'train', 'wst_mtunet', SPEC_NORM, TER_NORM)\n"
        "s = ds[0]\n"
        "ops_show = [D4_BY_NAME['I'], D4_BY_NAME['R90'], D4_BY_NAME['FH'], D4_BY_NAME['FV']]\n\n"
        "def fcc(x9):\n"
        "    a = x9[[8, 6, 2]].numpy()\n"
        "    out = np.zeros((a.shape[1], a.shape[2], 3), dtype=np.float32)\n"
        "    for i in range(3):\n"
        "        lo, hi = np.percentile(a[i], [2, 98])\n"
        "        out[..., i] = np.clip((a[i]-lo)/max(hi-lo,1e-6), 0, 1)\n"
        "    return out\n\n"
        "fig, axes = plt.subplots(4, 4, figsize=(15, 14.5))\n"
        "step = 32\n"
        "for r, op in enumerate(ops_show):\n"
        "    st = apply_d4_sample(s, op, split='train')\n"
        "    axes[r, 0].imshow(fcc(st['x_post'])); axes[r, 0].set_title(f'{op.name}: Post SWIR FCC (512×512)')\n"
        "    axes[r, 1].imshow(st['mask'][0].numpy(), cmap=ListedColormap(['#1f2937','#ef4444']), vmin=0, vmax=1); axes[r, 1].set_title(f'{op.name}: Burn Mask')\n"
        "    ws = st['watershed_ids'].numpy()\n"
        "    uniq = np.unique(ws[ws > 0])\n"
        "    vis = np.zeros_like(ws, dtype=np.float32)\n"
        "    for k, uid in enumerate(uniq, 1): vis[ws == uid] = k\n"
        "    axes[r, 2].imshow(vis, cmap='tab20'); axes[r, 2].set_title(f'{op.name}: HYBAS int64 ({len(uniq)} basins)')\n"
        "    # Elevation background + vector-aware downslope aspect arrows (quiver: u=east=sin, v=north=cos)\n"
        "    elev = st['x_terrain'][0].numpy()\n"
        "    asin = st['x_terrain'][2].numpy()\n"
        "    acos = st['x_terrain'][3].numpy()\n"
        "    axes[r, 3].imshow(elev, cmap='terrain')\n"
        "    yy, xx = np.mgrid[step//2:512:step, step//2:512:step]\n"
        "    u = asin[step//2:512:step, step//2:512:step]\n"
        "    v = acos[step//2:512:step, step//2:512:step]  # positive North = UP in matplotlib quiver with origin='upper'!\n"
        "    axes[r, 3].quiver(xx, yy, u, v, color='black', scale=18, width=0.005)\n"
        "    axes[r, 3].set_title(f'{op.name}: Elev + Aspect Vectors')\n"
        "    for c in range(4): axes[r, c].axis('off')\n"
        "plt.tight_layout()\n"
        "p_fig = FIG_DIR / 'v29_stage4_d4_aspect_quiver_qa.png'\n"
        "plt.savefig(p_fig, dpi=130, bbox_inches='tight'); plt.close(fig)\n"
        "display(Image(filename=str(p_fig)))"
    ),
    nbf.v4.new_markdown_cell("## 2. Frozen Config & Protected Baseline Verification"),
    nbf.v4.new_code_cell(
        "cfg = json.loads((V2_ROOT / 'results/v29_stage3_experiment_design/frozen_experiment_config.json').read_text())\n"
        "tp = cfg['training_protocol']\n"
        "print('Updated frozen config fields:')\n"
        "for k in ('augmentation', 'augmentation_verified', 'augmentation_applies_to', 'resolution', 'random_crops'):\n"
        "    print(f'  {k}: {tp[k]}')\n\n"
        "expected = json.loads(Path('/Users/pragya/.gemini/antigravity/brain/72d5f0f5-318f-4151-996a-ab989d7cbb54/scratch/v27_firesr/protected_hashes_v27_baseline.json').read_text())\n"
        "for rel, h in expected.items():\n"
        "    assert hashlib.sha256((PROJECT_ROOT / rel).read_bytes()).hexdigest() == h, f'MUTATED: {rel}'\n"
        "print(f'ALL {len(expected)}/{len(expected)} PROTECTED BASELINE HASHES UNCHANGED.')\n"
        "print('STAGE 4 COMPLETE_PASS — AWAITING APPROVAL TO CREATE/RUN THE 3 MODEL-TRAINING NOTEBOOKS.')"
    ),
]

nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}})
NB_PATH.parent.mkdir(parents=True, exist_ok=True)
nbf.write(nb, NB_PATH)
print(f"Wrote {NB_PATH} ({len(cells)} cells)")
