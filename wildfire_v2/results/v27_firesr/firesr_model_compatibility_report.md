# FireSR Model Compatibility Report (PyroTerra V2.7A)

**Adapter:** `wildfire_v2/preprocessing/firesr_io.py` (`FireSRDataset`)  
**Policy:** Zero modifications to unmodified V2.4 architectures (`MTUNet`, `SiameseUNet`, `WSTMTUNet`).

## 1. Compatibility Verdict

| Architecture / Mode | Input Contract | FireSR Compatible? | Adapter Behavior (`firesr_io.py`) | Reason |
|---|---|:---:|---|---|
| `MTUNet` (`floga`, `18`-ch) | `9` pre + `9` post canonical | **NO** | **Raises `ValueError`** | Missing `7/9` canonical bands (`B02,B03,B05,B06,B07,B8A,B11`) + `S2/pre` not downloaded |
| `MTUNet` (`burn2scar`, `9`-ch) | `9` post canonical | **NO** | **Raises `ValueError`** | Missing `7/9` canonical bands; never substitute `B08` for `B8A` or zero-pad |
| `SiameseUNet` (`9+9`-ch) | `9` pre + `9` post canonical | **NO** | **Raises `ValueError`** | Missing `7/9` canonical bands |
| `WSTMTUNet` (`9+9+5`-ch + `HYBAS_ID`) | `9` pre + `9` post + `5` ter + `int64` WS | **NO** | **Raises `ValueError`** | Missing `7/9` canonical bands (terrain + `int64` WS **are** compatible) |
| **Future 3-band track** (`firesr_s2_post_3ch`, `firesr_s2_pair_3ch`, `firesr_s2_modis_pair`, `firesr_s2_pair_with_terrain`) | `3` ch (`B12, B08, B04`) | **Compatible with new 3-ch model** | **Supported** | Cleanly separated in `FireSRDataset`; requires dedicated 3-ch/6-ch architecture + `>= 250 GiB` storage for full archive |

## 2. Smoke-Test Verification

- **All `7` refused canonical V2.4 mode aliases** verified to raise `ValueError` inside both `test_v27_firesr.py` and executed Notebook 16.
- **Unmodified V2.4 `MTUNet`, `SiameseUNet`, `WSTMTUNet`** remain `100%` unchanged and pass all existing `CPU` + Apple Silicon `MPS` tests (`test_v24_*`, `test_v25_*`, `test_v26_*`).
- **No synthetic smoke test is reported as real-world segmentation accuracy.**
