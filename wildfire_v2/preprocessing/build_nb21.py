"""Build Notebook 21 for PyroTerra V2.9 Stage 3 — Experiment Design & Config Freeze."""

from __future__ import annotations

from pathlib import Path
import nbformat as nbf

NB_PATH = Path(__file__).resolve().parents[1] / "notebooks" / "21_v29_stage3_experiment_design.ipynb"

cells = [
    nbf.v4.new_markdown_cell(
        "# PyroTerra V2.9 — Stage 3: Experimental Design Review & Configuration Freeze\n\n"
        "Freezes the controlled three-model **CaBuAr Track A2** benchmark comparing unmodified V2.4 "
        "**`MTUNet` (`18`-ch)**, **`SiameseUNet` (`9+9`-ch)**, and **`WSTMTUNet` (`9+9+5+int64 HYBAS_ID`)** "
        "across seeds **`42, 123, 2024`** on the identical terrain-ready cohort (**`293 train / 63 val / 66 locked test`**).\n\n"
        "**Strict safeguards:** Zero training, zero tuning, zero test-set evaluation, zero code/dataset edits."
    ),
    nbf.v4.new_code_cell(
        "import hashlib, json\n"
        "from pathlib import Path\n"
        "import pandas as pd\n"
        "import matplotlib\n"
        "matplotlib.use('Agg')\n"
        "import matplotlib.pyplot as plt\n"
        "from IPython.display import display, Image\n\n"
        "PROJECT_ROOT = Path('/Users/pragya/Downloads/Papers major/wildfire_project')\n"
        "DESIGN_DIR = PROJECT_ROOT / 'wildfire_v2/results/v29_stage3_experiment_design'\n"
        "FIG_DIR = DESIGN_DIR / 'figures'\n"
        "FIG_DIR.mkdir(parents=True, exist_ok=True)\n\n"
        "cfg = json.loads((DESIGN_DIR / 'frozen_experiment_config.json').read_text())\n"
        "cc = cfg['dataset']['common_cohort']\n"
        "split_tbl = pd.DataFrame([\n"
        "    {'split':'train', 'samples':cc['train_samples'], 'events':cc['train_events'], 'role':'Optimization + norm stats'},\n"
        "    {'split':'val', 'samples':cc['val_samples'], 'events':cc['val_events'], 'role':'Ckpt, LR, early stop, tau*'},\n"
        "    {'split':'test (LOCKED)', 'samples':cc['test_samples_locked'], 'events':cc['test_events_locked'], 'role':'One-time final eval only'},\n"
        "])\n"
        "print('=== Frozen Common Cohort (422 Paired+Terrain Samples) ===')\n"
        "print(split_tbl.to_string(index=False))\n"
        "print('\\nExcluded no-terrain test samples:', cc['excluded_no_terrain_test_samples'])"
    ),
    nbf.v4.new_markdown_cell("## 1. Model Input Specifications & Parameter Budgets"),
    nbf.v4.new_code_cell(
        "mrows = []\n"
        "for k, v in cfg['models'].items():\n"
        "    mrows.append({\n"
        "        'model': k, 'loader_mode': v['loader_mode'], 'base_filters': v['base_filters'],\n"
        "        'params': v['trainable_params'], 'output': v['output'],\n"
        "        'fp32_mb': round(v['trainable_params']*4/1024**2, 2),\n"
        "        'est_ckpt_mb': round(v['trainable_params']*12/1024**2, 1),\n"
        "    })\n"
        "mdf = pd.DataFrame(mrows)\n"
        "print(mdf.to_string(index=False))\n"
        "print('\\n=== Frozen Training Protocol ===')\n"
        "print(json.dumps(cfg['training_protocol'], indent=2))"
    ),
    nbf.v4.new_markdown_cell("## 2. Parameter Count & Estimated Compute Budget Visualization"),
    nbf.v4.new_code_cell(
        "fig, axes = plt.subplots(1, 2, figsize=(12, 4.3))\n"
        "names = ['MTUNet\\n(18-ch)', 'SiameseUNet\\n(9+9-ch)', 'WSTMTUNet\\n(9+9+5+WS)']\n"
        "params_m = [7.854, 8.901, 15.366]\n"
        "est_hr_lo = [2.2, 3.0, 4.8]\n"
        "est_hr_hi = [3.5, 4.8, 10.0]\n"
        "cols = ['#2563eb', '#0f766e', '#ea580c']\n"
        "axes[0].bar(names, params_m, color=cols)\n"
        "axes[0].set_ylabel('Trainable Parameters (Millions)')\n"
        "axes[0].set_title('Frozen Architecture Sizes (base_filters=32)')\n"
        "axes[0].grid(axis='y', alpha=0.3)\n"
        "for i, v in enumerate(params_m): axes[0].text(i, v+0.25, f'{v:.2f}M', ha='center', fontweight='bold')\n\n"
        "mids = [(lo+hi)/2 for lo, hi in zip(est_hr_lo, est_hr_hi)]\n"
        "errs = [(hi-lo)/2 for lo, hi in zip(est_hr_lo, est_hr_hi)]\n"
        "axes[1].bar(names, mids, yerr=errs, capsize=6, color=cols, alpha=0.85)\n"
        "axes[1].set_ylabel('Est. Hours for 3 Seeds (MPS, 512×512)')\n"
        "axes[1].set_title('Rough 3-Seed Compute Budget (Total ~10–18 hr)')\n"
        "axes[1].grid(axis='y', alpha=0.3)\n"
        "plt.tight_layout()\n"
        "p_fig = FIG_DIR / 'v29_stage3_params_and_budget.png'\n"
        "plt.savefig(p_fig, dpi=150, bbox_inches='tight'); plt.close(fig)\n"
        "display(Image(filename=str(p_fig)))"
    ),
    nbf.v4.new_markdown_cell("## 3. Output Scaffold & Protected Baseline Hash Verification (12/12)"),
    nbf.v4.new_code_cell(
        "out_root = PROJECT_ROOT / cfg['output_root']\n"
        "subs = sorted(p.name for p in out_root.iterdir() if p.is_dir())\n"
        "print('Prepared output folders:', subs)\n"
        "assert set(cfg['subdirectories']).issubset(set(subs))\n\n"
        "expected = json.loads(Path('/Users/pragya/.gemini/antigravity/brain/72d5f0f5-318f-4151-996a-ab989d7cbb54/scratch/v27_firesr/protected_hashes_v27_baseline.json').read_text())\n"
        "for rel, h in expected.items():\n"
        "    assert hashlib.sha256((PROJECT_ROOT / rel).read_bytes()).hexdigest() == h, f'MUTATED: {rel}'\n"
        "print(f'ALL {len(expected)}/{len(expected)} PROTECTED BASELINE SHA-256 HASHES MATCH.')\n"
        "print('STAGE 3 COMPLETE_PASS — AWAITING EXPLICIT USER APPROVAL BEFORE TRAINING.')"
    ),
]

nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}})
NB_PATH.parent.mkdir(parents=True, exist_ok=True)
nbf.write(nb, NB_PATH)
print(f"Wrote {NB_PATH} ({len(cells)} cells)")
