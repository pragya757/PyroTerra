# PyroTerra V2.9 — Immutable Reference Manifest (A1 & A5)

- **Created (UTC):** `2026-12-25T14:54:48.369042+00:00`
- **Manifest JSON:** `reference_manifest_A1_A5.json` (SHA-256: `875dbf7556af801785a9a28d76f9baabe1c09e31f1cb08ff8d1e60972ed6ec7f`)
- **Policy:** Original A1 and A5 directories are preserved **in-place** (no large checkpoint/NPZ/GeoTIFF duplication, no modifications, no retraining).
- **Verification sample:** Validation sample `0` (`split='val'`, locked test NOT touched during reload check).

## Reference Experiments

| ID | Architecture | Source Directory | Params | Files Hashed | GeoTIFFs Hashed | Reload Parity (CPU, 3 Seeds) |
|---|---|---|---:|---:|---:|---|
| **A1** | `SiameseUNet` (`9+9` ch, `concat_diff`) | `siamese_unet_harmonized_v1/` | `8,900,865` | `55` | `198` | `0.0` (all 3 seeds PASS) |
| **A5** | `WSTMTUNet` (`9+9` + `5` ter FiLM + L12 WS) | `wst_mtunet_harmonized_v1/` | `15,365,537` | `57` | `198` | `0.0` (all 3 seeds PASS) |

## Verified Checkpoints (Best Epoch, Locked Val `τ*`, Val `rComp`)

| Exp | Seed | Best Ep | Val `τ*` | Val `rComp` | Params | CPU Load Diff |
|---|---:|---:|---:|---:|---:|---:|
| A1 | `42` | `23` | `0.75` | `0.771643` | `8,900,865` | `0.0` |
| A1 | `123` | `15` | `0.60` | `0.775584` | `8,900,865` | `0.0` |
| A1 | `2024` | `27` | `0.60` | `0.773164` | `8,900,865` | `0.0` |
| A5 | `42` | `20` | `0.45` | `0.785995` | `15,365,537` | `0.0` |
| A5 | `123` | `30` | `0.40` | `0.773779` | `15,365,537` | `0.0` |
| A5 | `2024` | `22` | `0.80` | `0.769971` | `15,365,537` | `0.0` |

## Remaining Ablations (Locked Test Untouched Until A1–A5 Ready)
- **A2:** Siamese + terrain concatenation (to run next).
- **A3:** Siamese + terrain FiLM (blocked until A2 reviewed).
- **A4:** Siamese + watershed context (blocked until A2 reviewed).
