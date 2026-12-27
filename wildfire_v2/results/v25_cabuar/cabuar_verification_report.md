# CaBuAr Verification Report (PyroTerra V2.5A)

**Overall Status:** **`COMPLETE_PASS`**  
**Executed Notebook:** `wildfire_v2/notebooks/14_v25_cabuar_collection_preprocessing.ipynb`  
**Verification JSON:** `wildfire_v2/results/v25_cabuar/cabuar_verification.json`  
**Automated Test Suite:** **`40 / 40 PASS` (`3.476 s`, `CPU` + Apple Silicon `MPS`)**

## 1. Quality Assurance Checklist (`16 / 16 PASS`)

| # | Check | Status | Verified Value / Evidence |
|---:|---|---|---|
| 1 | HDF5 files readable & checksums match | **PASS** | `512x512.hdf5` & `chabud_test.h5` MD5 + SHA-256 exact match |
| 2 | Sample inventory complete | **PASS** | `602` patches / `318` unique `uuid`s (`424` paired, `178` post-only) |
| 3 | Source 12-band order verified | **PASS** | TorchGeo + spectral reflectance curve + `dNBR` physics |
| 4 | 9-band canonical mapping verified | **PASS** | Indices `(1,2,3,4,5,6,8,10,11)` = `B02..B07,B8A,B11,B12` |
| 5 | Pre/post dimensions match | **PASS** | `424 / 424` exact `(512, 512)` |
| 6 | Mask values strictly valid binary | **PASS** | `{0, 1}` only (`uint16` in `512x512`, `bool` in `chabud_test`) |
| 7 | No mask inversion | **PASS** | `dNBR` burned `+0.3111` vs. unburned `+0.0443` |
| 8 | Zero `NaN` or `Inf` | **PASS** | Checked across all extracted tensors & terrain rasters |
| 9 | Invalid pixels masked & zeroed post-norm | **PASS** | Verified in `cabuar_io.py` & `test_v25_cabuar.py` |
| 10 | Normalization `train_only` | **PASS** | Zero `val`/`test` pixels; `HYBAS_ID` excluded |
| 11 | Event splits leakage-safe | **PASS** | `0` overlapping `uuid`s (`246 train / 52 val / 20 test`) |
| 12 | Sub-patch georeferencing & terrain alignment | **PASS** | `600 / 602` verified (`594` rescued from upstream suffix bug; `0` coastal mismatches `> 0.5`) |
| 13 | Watershed IDs categorical integer | **PASS** | Native lossless `int64` (`712xxxxxxx`), never normalized |
| 14 | Terrain values physically plausible | **PASS** | `elev ∈ [-19.17, 4408.60] m`, `slope ∈ [0, 77.53]°`, `aspect ∈ [-1, 1]` |
| 15 | All 3 model input configs load on CPU + MPS | **PASS** | `mtu_temporal`, `siamese`, `wst_mtunet` + `mtu_post_only` |
| 16 | Existing datasets, splits & architectures untouched | **PASS** | All `6` protected legacy & V2.1–V2.3 SHA-256 hashes match |

## 2. Full Automated Test Suite

```text
python -m unittest discover -s wildfire_v2/tests -v
Ran 40 tests in 3.476s — OK
```

- `test_v21_pipeline.py`: `7/7 PASS`
- `test_v22_quality_review.py`: `8/8 PASS`
- `test_v23_terrain.py`: `7/7 PASS`
- `test_v24_mtu_net.py`: `4/4 PASS`
- `test_v24_siamese_unet.py`: `4/4 PASS`
- `test_v24_wst_mtunet.py`: `4/4 PASS`
- `test_v25_cabuar.py`: `6/6 PASS`

## 3. Strict Boundary Attestation

Zero model training, zero hyperparameter tuning, zero real-data accuracy/evaluation runs, zero modifications to `FLOGA`, `burn2scar`, or V2.4 architectures, and zero large data files pushed to GitHub.
