"""Build Notebook 20 for PyroTerra V2.9 Stage 2 — MTUNet Training Pipeline Smoke Test."""

from __future__ import annotations

from pathlib import Path
import nbformat as nbf

NB_PATH = Path(__file__).resolve().parents[1] / "notebooks" / "20_v29_stage2_mtunet_smoke_test.ipynb"

cells = [
    nbf.v4.new_markdown_cell(
        "# PyroTerra V2.9 — Stage 2: `MTUNet` Training Pipeline Smoke Test\n\n"
        "Controlled 3-epoch pipeline verification of the unmodified V2.4 **`MTUNet` (`18`-ch, `base_filters=32`, "
        "`7.85M` params)** on a deterministic subset (`8 train / 4 val`, `batch_size=2`, native `512×512`) of the "
        "verified **CaBuAr** common terrain-ready cohort (`293 train / 63 val`; **locked `test` `66` untouched!**).\n\n"
        "**Devices verified independently:** `CPU` and Apple Silicon `MPS` (no silent fallback).\n"
        "**Disclaimer:** Validation metrics below are **smoke-test pipeline checks ONLY**, NOT research benchmarks."
    ),
    nbf.v4.new_code_cell(
        "import json\n"
        "from pathlib import Path\n"
        "import pandas as pd\n"
        "from IPython.display import display, Image\n\n"
        "OUT_DIR = Path('/Users/pragya/Downloads/Papers major/wildfire_project/wildfire_v2/results/v29_stage2_mtunet_smoke_test')\n"
        "cfg = json.loads((OUT_DIR / 'smoke_test_config.json').read_text())\n"
        "metrics = json.loads((OUT_DIR / 'smoke_test_metrics.json').read_text())\n"
        "ckpt = json.loads((OUT_DIR / 'checkpoint_reload_verification.json').read_text())\n"
        "logs = pd.read_csv(OUT_DIR / 'training_log.csv')\n"
        "comp = pd.read_csv(OUT_DIR / 'device_comparison.csv')\n\n"
        "print('=== Configuration ===')\n"
        "print(json.dumps({k: cfg[k] for k in ['model','input_shape','loss','optimizer','epochs','batch_size','seed','torch_version','mps_available','test_set_accessed']}, indent=2))\n"
        "print('\\nTrain subset IDs:', cfg['smoke_train_sample_ids'])\n"
        "print('Val subset IDs  :', cfg['smoke_val_sample_ids'])"
    ),
    nbf.v4.new_markdown_cell("## 1. Epoch-by-Epoch Training & Validation Log (`CPU` vs. `MPS`)"),
    nbf.v4.new_code_cell(
        "print(logs.to_string(index=False))"
    ),
    nbf.v4.new_markdown_cell("## 2. Device Comparison, Speedup & Checkpoint Reload Verification"),
    nbf.v4.new_code_cell(
        "print('=== Device Comparison ===')\n"
        "print(comp.to_string(index=False))\n"
        "print('\\n=== CPU vs. MPS Agreement & Speedup ===')\n"
        "print(json.dumps(metrics['cpu_vs_mps'], indent=2))\n"
        "print('\\n=== Checkpoint Save & Reload Exactness ===')\n"
        "print(json.dumps(ckpt, indent=2))\n"
        "print(f\"\\nFINAL STATUS: {metrics['status']} | Protected hashes: {metrics['protected_hashes_ok']}/{metrics['protected_hashes_total']}\")"
    ),
    nbf.v4.new_markdown_cell("## 3. Loss Curves & Smoke-Test Validation Predictions"),
    nbf.v4.new_code_cell(
        "p_loss = OUT_DIR / 'figures/v29_stage2_loss_curves.png'\n"
        "p_pred = OUT_DIR / 'figures/v29_stage2_val_predictions.png'\n"
        "assert p_loss.exists() and p_pred.exists(), 'Missing smoke test figures!'\n"
        "display(Image(filename=str(p_loss)))\n"
        "display(Image(filename=str(p_pred)))\n"
        "print('Displayed both QA figures. NOTEBOOK 20 COMPLETE — NO TEST EVALUATION OR FULL TRAINING PERFORMED.')"
    ),
]

nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}})
NB_PATH.parent.mkdir(parents=True, exist_ok=True)
nbf.write(nb, NB_PATH)
print(f"Wrote {NB_PATH} ({len(cells)} cells)")
