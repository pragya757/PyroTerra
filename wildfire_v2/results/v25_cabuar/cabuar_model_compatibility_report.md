# CaBuAr Model Compatibility Report (V2.5A)

**Adapter Module:** `wildfire_v2/preprocessing/cabuar_io.py` (`CaBuArDataset`)  
**Architectures Modified:** **NONE** (`MTUNet`, `SiameseUNet`, `WSTMTUNet` untouched)  
**Training / Evaluation Performed:** **NONE** (shape-only `torch.no_grad()` compatibility verified on `CPU` & `MPS`)

## Supported Input Configurations

| Mode (`CaBuArDataset`) | Target Model | Input Tensors | Target & Masks | `train` Samples | `val` Samples | `test` Samples | Verified Devices |
|---|---|---|---|---:|---:|---:|---|
| `mtu_temporal` | `MTUNet(dataset_mode="floga")` | `x`: `[18, 512, 512]` (`9` pre + `9` post) | `mask`: `[1, 512, 512]`, `valid_mask` | `293` | `63` | `68` | `CPU`, `MPS` |
| `siamese` | `SiameseUNet(9)` | `x_pre`, `x_post`: `[9, 512, 512]` each | `mask`: `[1, 512, 512]`, `valid_mask` | `293` | `63` | `68` | `CPU`, `MPS` |
| `wst_mtunet` | `WSTMTUNet(9, 5)` | `x_pre`, `x_post`, `x_terrain [5, 512, 512]`, `watershed_ids` (`int64`), `watershed_valid_mask` (`uint8`) | `mask`: `[1, 512, 512]`, `valid_mask` | `293` | `63` | `68` | `CPU`, `MPS` |
| `mtu_post_only` | `MTUNet(dataset_mode="burn2scar", enable_scar_age=False)` *(separate post-only track!)* | `x`: `[9, 512, 512]` (post only) | `mask`: `[1, 512, 512]`, `valid_mask` | `440` | `94` | `68` | `CPU` |

## Scientific Track Separation

- All **`424` paired samples** (`293 train / 63 val / 68 test`) are **100% georeferenced and terrain-ready**, supporting fair head-to-head comparison across `MTU-Net`, `Siamese U-Net`, and `WST-MTUNet`.
- **`178` post-fire-only samples** (`147 train / 31 val`) are **strictly excluded** from temporal `mtu_temporal`, `siamese`, and `wst_mtunet` modes and kept only for optional separate post-fire-only experiments.
- The **`2` unverified-coordinate patches** (`ee31cbad..._1`, `ee31cbad..._13`) are post-fire-only and marked `terrain_available=False`, so they never enter `wst_mtunet` mode.
- **`watershed_ids`** remain categorical integer (`int64`) tensors — never normalized and never passed as a 6th continuous terrain channel.
