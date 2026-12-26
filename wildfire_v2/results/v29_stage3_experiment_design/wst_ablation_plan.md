# WST-MTUNet Ablation Plan (PyroTerra V2.9 Stage 3)

**Policy:** Baseline V2.4 architectures (`MTUNet`, `SiameseUNet`, `WSTMTUNet`) remain **strictly unmodified**. Any new ablation variant will live in a separate module under `wildfire_v2/models/ablations/` **after** user approval (NOT implemented in Stage 3!).

## 1. Five-Step Controlled Ablation Matrix

| ID | Variant | Temporal Branch | Terrain Conditioning | Watershed Pooling | Already Exists in V2.4? | Code Change Needed? |
|---:|---|---|---|---|:---:|---|
| **A1** | **`SiameseUNet` (Baseline)** | Shared 9+9 enc (`concat_diff`) | None | None | **YES** | None — reuse primary runs! |
| **A2** | **Siamese + Terrain Concat** | Shared 9+9 enc (`concat_diff`) | Simple 5-ch concat to fused temporal features (`1×1` proj) — no FiLM, no separate terrain enc | None | **NO** | Proposed: `SiameseTerrainConcatUNet` |
| **A3** | **Siamese + Terrain FiLM Only** | Shared 9+9 enc (`concat_diff`) | Separate 5-ch terrain enc + identity-init FiLM at all 5 levels | **Disabled** (omit `watershed_pool` & `tri_fusion`, pass `f_film` directly) | **NO** | Proposed: `WSTMTUNetAblation(use_film=True, use_ws=False)` |
| **A4** | **Siamese + Watershed Only** | Shared 9+9 enc (`concat_diff`) | None (no terrain enc, no FiLM) | **Enabled** (`watershed_pool` on `f_temp`, fuse `[f_temp, f_ws]`) | **NO** | Proposed: `WSTMTUNetAblation(use_film=False, use_ws=True)` |
| **A5** | **Full `WSTMTUNet`** | Shared 9+9 enc (`concat_diff`) | Separate 5-ch terrain enc + identity-init FiLM | **Enabled** (`tri_fusion` on `[f_temp, f_film, f_ws]`) | **YES** | None — reuse primary runs! |

## 2. Scientific Question Answered by Each Comparison

- **A2 vs A1:** Does raw terrain information help at all?
- **A3 vs A2:** Does **FiLM modulation** add value beyond simple concatenation?
- **A4 vs A1:** Does **categorical HydroBASINS L12 context pooling** help without terrain slopes/elevation?
- **A5 vs A3 & A4:** Are **FiLM + watershed pooling** complementary/synergistic (justifying the full `15.37M`-param `WST-MTUNet`)?

## 3. Fair Ablation Rule

Run all new variants (`A2, A3, A4`) on the exact same frozen `293 / 63 / 66` CaBuAr cohort, seeds `42, 123, 2024`, loss, optimizer, scheduler, and evaluation protocol — reusing A1 and A5 checkpoints directly without re-running!
