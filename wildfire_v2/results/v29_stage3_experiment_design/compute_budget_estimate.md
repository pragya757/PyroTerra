# Compute Budget Estimate (PyroTerra V2.9 Stage 3)

> **Caveat:** Estimates extrapolate roughly from the single Stage 2 **`MTUNet` MPS smoke test** (`8 train / 4 val`, `512×512`, `batch_size=2`, `2.00 s/ep`, `3,309.2 MiB` driver memory). Actual wall-clock times depend on thermal throttling, `DataLoader` I/O, and MPS kernel behavior for `SiameseUNet` and `WSTMTUNet`'s `torch.unique`/`index_add_` watershed pooling. **Run a quick 1-epoch timing check for `SiameseUNet` and `WSTMTUNet` before launching all 3 seeds!**

## 1. Per-Model Rough Estimates (`293 train / 63 val`, `512×512`, `batch_size=2`, Apple Silicon `MPS`)

| Model | Params | Rough `sec/epoch` (MPS) | Est. `40–50 ep` (1 seed) | Est. 3 Seeds (`42,123,2024`) | Est. Peak Mem (MPS) | Ckpt Storage (`3` seeds × `best+last`) |
|---|---:|---:|---:|---:|---:|---:|
| **`MTUNet`** | `7.85M` | `~65–85 s` | `~45–70 min` | `~2.2–3.5 hr` | `~3.3–4.0 GiB` | `~0.56 GiB` |
| **`SiameseUNet`** | `8.90M` | `~85–120 s` | `~60–95 min` | `~3.0–4.8 hr` | `~4.0–5.0 GiB` | `~0.64 GiB` |
| **`WSTMTUNet`** | `15.37M` | `~140–240 s` *(unique/pool overhead!)* | `~95–200 min` | `~4.8–10.0 hr` | `~5.5–8.0 GiB` | `~1.10 GiB` |
| **Primary Total (`9` runs)** | — | — | — | **`~10–18 hr`** *(early stopping may shorten)* | `≤ 8 GiB` | **`~2.3 GiB`** (`+ ~1.5 GiB` preds/plots) |

## 2. Batch Size & Disk Safety Recommendation

- **Initial `batch_size = 2`:** **YES — safest initial setting**, verified cleanly on `MTUNet` (`3.31 GiB`) and leaves safe unified-memory margin for `WST-MTUNet` (`2` temporal encoders + `1` terrain encoder + `5` FiLM + `5` watershed pools at `512×512`).
- **Disk check:** **`100 GiB` free** right now — `~4 GiB` for all 9 runs + artifacts leaves **`~96 GiB` free** (plenty of headroom).
- **Speedup note (if desired before freezing):** Training on random `256×256` crops would speed up all 9 runs by `~3–4×` (`~3–5 hr`), though full `512×512` preserves larger multi-basin watershed context.
