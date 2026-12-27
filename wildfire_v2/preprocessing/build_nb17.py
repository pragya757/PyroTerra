"""Build Notebook 17 for PyroTerra V2.8 — Cross-Dataset Scientific Audit & Unified Experiment Design."""

from __future__ import annotations

from pathlib import Path
import nbformat as nbf

NB_PATH = Path(__file__).resolve().parents[1] / "notebooks" / "17_v28_cross_dataset_scientific_audit.ipynb"

cells = [
    nbf.v4.new_markdown_cell(
        "# PyroTerra V2.8 — Cross-Dataset Scientific Audit & Unified Experiment Design\n\n"
        "Read-only scientific audit unifying all **5** PyroTerra datasets (`FLOGA`, `CaBuAr`, "
        "`Wildfires-CEMS`, `FireSR`, `burn2scar`) and all **3** unmodified V2.4 architectures "
        "(`MTUNet`, `SiameseUNet`, `WSTMTUNet`).\n\n"
        "**Strict safeguards:** No training, no tuning, no architecture changes, no raw/processed "
        "data edits, no full FireSR download, no GitHub push."
    ),
    nbf.v4.new_code_cell(
        "import hashlib, json, sys\n"
        "from pathlib import Path\n"
        "import numpy as np\n"
        "import pandas as pd\n"
        "import matplotlib\n"
        "matplotlib.use('Agg')\n"
        "import matplotlib.pyplot as plt\n\n"
        "PROJECT_ROOT = Path('/Users/pragya/Downloads/Papers major/wildfire_project')\n"
        "V2_ROOT = PROJECT_ROOT / 'wildfire_v2'\n"
        "OUT_DIR = V2_ROOT / 'results' / 'v28_cross_dataset_audit'\n"
        "FIG_DIR = OUT_DIR / 'figures'\n"
        "FIG_DIR.mkdir(parents=True, exist_ok=True)\n\n"
        "cap = pd.read_csv(OUT_DIR / 'dataset_capability_matrix.csv')\n"
        "comp = pd.read_csv(OUT_DIR / 'model_dataset_compatibility_matrix.csv')\n"
        "ov = json.loads((OUT_DIR / 'pairwise_overlap_summary.json').read_text())\n"
        "b2s = json.loads((OUT_DIR / 'burn2scar_internal_audit.json').read_text())\n"
        "print('=== Dataset Capability Matrix ===')\n"
        "print(cap.iloc[:, :7].to_string(index=False))\n"
        "print('\\n=== burn2scar Internal Audit ===')\n"
        "print(json.dumps({k: b2s[k] for k in ['phase5b_patches','phase5b_events','internal_overlap_pairs_gt0','internal_cross_split_overlap_pairs_gt0','age_days_min_med_max']}, indent=2))"
    ),
    nbf.v4.new_markdown_cell("## 1. Model–Dataset Compatibility Matrix & Track Assignments"),
    nbf.v4.new_code_cell(
        "print(comp[['dataset','model','status','input_shape','target_heads']].to_string(index=False))"
    ),
    nbf.v4.new_markdown_cell("## 2. Complete 5×5 Cross-Dataset Geographic Overlap Heatmap"),
    nbf.v4.new_code_cell(
        "names = ['FLOGA', 'CaBuAr', 'Wildfires-CEMS', 'FireSR', 'burn2scar']\n"
        "mat = np.zeros((5, 5), dtype=int)\n"
        "iou_mat = np.zeros((5, 5), dtype=float)\n"
        "for i in range(5):\n"
        "    for j in range(i+1, 5):\n"
        "        k = f'{names[i]} <-> {names[j]}'\n"
        "        mat[i,j] = mat[j,i] = ov[k]['overlap_pairs']\n"
        "        iou_mat[i,j] = iou_mat[j,i] = ov[k]['max_bbox_iou']\n\n"
        "fig, axes = plt.subplots(1, 2, figsize=(13, 5))\n"
        "im0 = axes[0].imshow(mat, cmap='YlOrRd')\n"
        "axes[0].set_title('5×5 Overlapping BBox Pair Counts\\n(7/10 pairs completely disjoint = 0)')\n"
        "im1 = axes[1].imshow(iou_mat, cmap='PuRd', vmin=0, vmax=0.2)\n"
        "axes[1].set_title('5×5 Maximum BBox IoU\\n(highest: CEMS ↔ burn2scar = 0.163)')\n"
        "for ax, data, fmt in [(axes[0], mat, '{:d}'), (axes[1], iou_mat, '{:.3f}')]:\n"
        "    ax.set_xticks(range(5)); ax.set_xticklabels(names, rotation=30, ha='right')\n"
        "    ax.set_yticks(range(5)); ax.set_yticklabels(names)\n"
        "    for i in range(5):\n"
        "        for j in range(5):\n"
        "            val = '—' if i == j else fmt.format(data[i,j])\n"
        "            ax.text(j, i, val, ha='center', va='center', fontsize=9, fontweight='bold')\n"
        "plt.colorbar(im0, ax=axes[0], fraction=0.046)\n"
        "plt.colorbar(im1, ax=axes[1], fraction=0.046)\n"
        "plt.tight_layout()\n"
        "p_fig = FIG_DIR / 'v28_5x5_overlap_matrix.png'\n"
        "plt.savefig(p_fig, dpi=150, bbox_inches='tight'); plt.close(fig)\n"
        "print('Saved', p_fig)"
    ),
    nbf.v4.new_markdown_cell("## 3. Normalization Statistics Comparison (Canonical 9 Bands, Train-Only)"),
    nbf.v4.new_code_cell(
        "configs = [\n"
        "    ('FLOGA V2 (L2A Pre+Post)', PROJECT_ROOT/'wildfire_v2/configs/floga_v2_train_norm_stats.json', 'floga_v2_s2_l2a_9band'),\n"
        "    ('CaBuAr (L2A Pre+Post)', PROJECT_ROOT/'wildfire_v2/configs/cabuar_train_norm_stats.json', 'cabuar_s2_l2a_9band'),\n"
        "    ('Wildfires-CEMS (L2A Post)', PROJECT_ROOT/'wildfire_v2/configs/wildfires_cems_train_norm_stats.json', 'wildfires_cems_s2_l2a_9band'),\n"
        "    ('burn2scar (L1C TOA Post)', PROJECT_ROOT/'datasets/phase5_patches/norm_stats.json', 'burn2scar_s2_l1c_9band'),\n"
        "]\n"
        "bands = ['B02','B03','B04','B05','B06','B07','B8A','B11','B12']\n"
        "fig, ax = plt.subplots(figsize=(11, 5))\n"
        "for label, path, key in configs:\n"
        "    d = json.loads(path.read_text())[key]\n"
        "    assert d['computed_from_split'] == 'train_only', f'{label} not train_only!'\n"
        "    assert d.get('uses_val_or_test_pixels', False) is False, f'{label} leaked val/test!'\n"
        "    m = np.array(d['mean']); s = np.array(d['std'])\n"
        "    ax.errorbar(range(9), m, yerr=s, marker='o', capsize=3, lw=1.8, label=label)\n"
        "ax.set_xticks(range(9)); ax.set_xticklabels(bands)\n"
        "ax.set_ylabel('Mean Reflectance ± 1 Std (unit scale)')\n"
        "ax.set_title('Train-Only Spectral Distributions Across Canonical 9-Band Datasets\\n(KEEP DATASET-SPECIFIC NORMALIZATION SEPARATE — never share across L1C/L2A/regions!)')\n"
        "ax.grid(alpha=0.3); ax.legend()\n"
        "plt.tight_layout()\n"
        "p_norm = FIG_DIR / 'v28_spectral_norm_comparison.png'\n"
        "plt.savefig(p_norm, dpi=150, bbox_inches='tight'); plt.close(fig)\n"
        "print('Saved', p_norm)"
    ),
    nbf.v4.new_markdown_cell("## 4. Protected Baseline SHA-256 Verification (12/12 Files)"),
    nbf.v4.new_code_cell(
        "expected = json.loads(Path('/Users/pragya/.gemini/antigravity/brain/72d5f0f5-318f-4151-996a-ab989d7cbb54/scratch/v27_firesr/protected_hashes_v27_baseline.json').read_text())\n"
        "ok = 0\n"
        "for rel, h in expected.items():\n"
        "    act = hashlib.sha256((PROJECT_ROOT / rel).read_bytes()).hexdigest()\n"
        "    assert act == h, f'HASH MISMATCH: {rel}'\n"
        "    ok += 1\n"
        "print(f'PROTECTED BASELINES VERIFIED: {ok}/{len(expected)} EXACT SHA-256 MATCH.')\n"
        "print('NOTEBOOK 17 COMPLETE — ZERO TRAINING, ZERO MODIFICATIONS.')"
    ),
]

nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}})
NB_PATH.parent.mkdir(parents=True, exist_ok=True)
nbf.write(nb, NB_PATH)
print(f"Wrote {NB_PATH} ({len(cells)} cells)")
