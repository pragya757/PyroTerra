# V2 Architecture Comparison — Audited Repositories vs. Current Project

**Date:** 2026-12-22  
**Status:** Verified from actual source code inspected on 2026-12-22.

> **Important finding:** Only **three** of the five audited repositories implement deep-learning architectures (`FLOGA`, `forest_change_detection`, `maclean-burned-area-segmentation`). The other two (`witra/post-fire-recovery-monitoring`, `JanHuizman/WildfireRecovery`) are **rule-based spectral-index remote-sensing workflows** with zero neural networks.

---

## 1. Side-by-Side Architecture Matrix

| Dimension | `witra/post-fire-recovery-monitoring` | `JanHuizman/WildfireRecovery` | `Orion-AI-Lab/FLOGA` (`BAM_CD`) | `QuantuMobileSoftware/forest_change_detection` | `links-ads/maclean-burned-area-segmentation` | **Legacy Project `MultiTaskUNet` (Phase 6A.2–6B.4)** |
|---|---|---|---|---|---|---|
| **Architecture type** | Rule-based EO + LLM agent (`qwen2.5:7b` via FastMCP/LangGraph) | Rule-based GEE script | Siamese / Pseudo-Siamese Encoder-Decoder (`SMP`-style `UnetDecoder`) + 9 benchmark baselines | `SiamUnet_diff`, `SiamUnet_conc`, `UNet-diff`, `UNet-CH`, `UNet3D`, `UNet-LSTM` | `CustomEncoderDecoder` (MMseg): `SegFormer` (`MiT-B0/B3/B5`), `UPerNet` (`RN50`/`ViT-S`) | Shared 4-stage U-Net encoder + bottleneck + task-specific decoders (`ConvTranspose2d`) |
| **Temporal design** | Median pre/post/`t` composites | 4 annual median windows (pre, 1y, 2y, 3y) | **Bitemporal** (`x_pre`, `x_post` → twin encoders) | Mono, **Bitemporal** (pair), or Sequence (`T=3..5`) | **Mono-temporal** (post-fire S2 only) | Mono (`burn2scar`, 9 ch) or early-stacked bitemporal (`FLOGA`, 18 ch) |
| **Backbone / channels** | N/A | N/A | Default `resnet101` (`pretrained=false`); decoder `[256,128,64,32,16]` (`×2` if `conc`) | `[16, 32, 64, 128]` (Daudt et al. 2018); `Dropout2d(0.2)` every conv | `MiT-B3`, `ResNet-50`, `ViT-S` (ImageNet pretrained & non-pretrained configs) | `[32, 64, 128, 256]`, bottleneck `512` (`Dropout2d(0.2)`) |
| **Feature fusion** | Scalar `dNBR = NBR_pre - NBR_post` | Scalar `dNBR` + `NDVI_3yr/NDVI_pre` | Multi-scale **`torch.cat((x1,x2),1)`** (`conc`) OR **signed `x2 - x1`** (`diff`) | Early `[t1,t2,t2-t1]`; skip **`abs(x1-x2)`** (`SiamUnet_diff`); concat (`SiamUnet_conc`) | Single-date only (no temporal fusion) | Early channel concatenation (`[pre, post]`, 18 ch) |
| **Attention** | N/A | N/A | **`SCSEModule`** (`cSE` channel + `sSE` spatial squeeze-excitation) in decoder | None in `SiamUnet`; ECAM in `SNUNet` (only in FLOGA) | Self-attention in `MiT`/`ViT`; PPM in `UPerNet` | None |
| **Upsampling** | N/A | N/A | `F.interpolate(mode="nearest", scale_factor=2)` | `ConvTranspose2d(k=3,s=2,p=1,op=1)` *(plus 3×3 `ConvTranspose2d` in conv blocks)* | Bilinear interpolation (`align_corners=True`) | `ConvTranspose2d(k=2, s=2)` |
| **Multi-task heads?** | No | No | No (single binary burn head; 2-ch CE logits) | Optional binary image-level **classification head** (`UNet-CH`) | **Yes:** **1 shared decoder** → `conv_seg` (1-ch `DEL`) + `conv_seg_aux` (`ESA_LC` multiclass) | **Yes (dual-decoder):** `burn` (1-ch sigmoid) + `scar_age` (4-ch softmax, `burn2scar` only) |
| **Terrain / watershed conditioning?** | **No** | **No** | **No** *(uses CLC only for metric logging)* | **No** | **No** *(uses ESA LC only as aux target)* | **Not yet** *(DEM + HydroBASINS prepared for Similipal; planned for WST-MTUNet)* |
| **Parameters** | N/A | N/A | ResNet-101 pseudo-siamese: very large (~80M+ params, *not measured locally*) | Small (~1.3–1.8M params for `[16..128]`, *not measured locally*) | MiT-B3 / RN50: ~25–66M params (*not measured locally*) | `7.77M` (`floga_1task_burn`); `10.81M` (`burn2scar_2task`) |

---

## 2. Detailed Architectural Observations & Verified Bugs

### A. `Orion-AI-Lab/FLOGA` (`models/bam_cd/`)
- **Strengths verified in code:**
  - Clean separation of **Siamese (`siamese=True`)** vs. **Pseudo-Siamese (`siamese=False`, V2 default)** encoders in `model.py:62-81`.
  - Multi-scale **signed difference `x2 - x1`** (`model.py:158`) preserves burn direction (unlike `abs(x1-x2)`!).
  - **`SCSEModule`** (`modules.py:49-62`) adds negligible parameters while re-weighting both informative spectral bands (e.g., SWIR2/NIR) and spatial scar locations.
  - `check_input_shape()` prevents silent stride misalignment.
- **Weaknesses verified in code:**
  - `resnet101` with `pretrained=false` is **far too large** for small event counts (our 9-event `FLOGA` subset already overfits `7.77M` params by Epoch 17!).
  - `losses/bce_and_dice.py:12-13` crashes if `weights=None` (`torch.Tensor(None)`) and hardcodes `ignore_index=2` in `DiceLoss`.
  - `configs/method/bam_cd.json:6-7` uses `weight_decay=0.0` and `lr_schedule=null`.

### B. `QuantuMobileSoftware/forest_change_detection` (`time_dependent/segmentation/pytorch/models/`)
- **Strengths verified in code:**
  - Compact **`[16, 32, 64, 128]`** encoder + **`Dropout2d(0.2)`** throughout (`siamese.py:18-50`) offers strong inductive regularisation for scarce labels.
  - Explicitly compares early fusion (`UNet-diff`), unsigned late-diff (`SiamUnet_diff`), and concat (`SiamUnet_conc`), plus `UNet-CH` (image-level presence gate — useful concept for empty/unburned tiles!).
- **Weaknesses & bugs verified in code:**
  - `torch.abs(x1 - x2)` (`siamese.py:146,154,162,169`) **erases change polarity** — cannot distinguish vegetation loss (burn) from green-up/regrowth!
  - Uses **`ConvTranspose2d` for regular 3×3 convolutions** (`siamese.py:54-90`), an unnecessary quirk of the Daudt et al. (2018) port.
  - **`LovaszHingeLoss` bug (`losses.py:215-217`):** applies `F.sigmoid(inputs)` before passing to `lovasz_hinge()`, which expects raw logits `(-∞, +∞)`.
  - **`FocalLoss` bug (`losses.py:44-53`):** computes `(1 - exp(-BCE_mean))^γ * BCE_mean` at the **batch scalar level** instead of per-pixel focal weighting.
  - Legacy PyTorch 1.4 / Catalyst 19.05 / `Variable(...)` stack is incompatible with modern PyTorch/MPS.

### C. `links-ads/maclean-burned-area-segmentation` (`src/baseg/`)
- **Strengths verified in code:**
  - **Shared-decoder dual-head MTL (`heads/base.py:92-95` + `modules/multi.py:64-67`):** far fewer extra parameters than dual decoders — smart design when burned pixels are scarce!
  - **`mask_lc=True` (`multi.py:62-63`):** excludes burned pixels (`y_del == 1`) from the auxiliary land-cover loss so burnt scars don't corrupt unburned land-cover representations!
  - **Clean sliding-window `tiler` (`multi.py:137`)** for full-scene inference.
- **Weaknesses & bugs verified in code:**
  - **Mono-temporal only** (post-fire S2 L2A): lacks pre-fire context needed to separate bare soil (`SCL==5`) from fresh burns (directly tied to our Phase 6B.4 `2020/743489_37` finding!).
  - **`SoftBCEWithLogitsLoss` masking bug (`losses/soft_bce.py:71-76`):** multiplies loss by `not_ignored_mask` and then calls `loss.mean()` (dividing by **all pixels including ignored pixels**), distorting loss scale and gradients on cloudy/padded tiles!
  - Heavy dependency coupling (`mmengine`, `mmcv>=2.0`, `mmsegmentation>=1.0`, `pytorch_lightning`).

### D. `witra/post-fire-recovery-monitoring` & `JanHuizman/WildfireRecovery`
- **No deep learning:** Both use `dNBR` and `NDVI`-based indices directly.
- **Key architectural takeaway:** Their **post-processing decision & recovery layers** (polygon aggregation, `rNDVI`, annual recovery windows, unburned control buffer) belong **strictly downstream** in V2's `impact_assessment/` and `recovery_analysis/` modules — **never** conflated with supervised burned-area segmentation or falsely used as pixel-level ground-truth severity labels.

---

## 3. Architectural Takeaway for Our V2 Three-Model Benchmark

| Idea | Adopt? | Target V2 Module |
|---|---|---|
| Shared-encoder **signed feature difference** (`f_post - f_pre`) + **concatenation** ablation (`[f_pre, f_post, f_post - f_pre]` vs. `f_post - f_pre`) | **YES** (ablate vs `abs`!) | `models/siamese_unet/` & `models/wst_mtunet/` |
| Lightweight **`SCSE` (channel + spatial) attention** in decoder | **YES** (optional toggle, ablate) | All 3 models (controlled ablation) |
| **Compact capacity option (`base_filters=16` or `24`) + `GroupNorm` + `Dropout2d`** | **YES** (for `B=4` and small-N events) | Shared building blocks |
| **Shared-decoder dual-head vs. dual-decoder MTL** ablation | **YES** (keep burn/scar-age task separation clean) | `models/mtu_net/` |
| **`mask_lc=True`** auxiliary land-cover supervision concept | **Future** (only if independent LC layer exists for train events, e.g., ESA WorldCover / FLOGA CLC) | Optional `mtu_net` extension |
| **FiLM / gated cross-modal conditioning** for DEM + watershed features | **YES (new V2 design)** — zero external repo implements this! | `models/wst_mtunet/` |
| `abs(x1-x2)` unsigned diff, `ConvTranspose2d` 3×3 blocks, `resnet101` from scratch, buggy `SoftBCE.mean()`, buggy `FocalLoss`/`Lovasz` | **NO** | Rejected |
