# Phase 6A: Multi-Task U-Net (MTU-Net) — Architecture Design & Verification Report

**Date:** 2026-12-21
**Scope:** Exclusively **Multi-Task U-Net (MTU-Net)** architecture design, implementation, and synthetic forward/gradient verification. *(NO Siamese U-Net, NO WST-MTUNet, NO training, NO fake checkpoints, NO Phase 1–5B modifications.)*
**Companion Deliverables:**
- Project data audit: [phase6a_project_data_audit.md](file:///Users/pragya/Downloads/Papers%20major/wildfire_project/results/phase6a_project_data_audit.md)
- PyTorch module: [multi_task_unet.py](file:///Users/pragya/Downloads/Papers%20major/wildfire_project/models/multi_task_unet.py)
- Configuration JSON: [multi_task_unet_config.json](file:///Users/pragya/Downloads/Papers%20major/wildfire_project/models/multi_task_unet_config.json)
- Architecture diagram (Mermaid): [architecture_diagram.mmd](file:///Users/pragya/Downloads/Papers%20major/wildfire_project/results/phase6a_architecture/architecture_diagram.mmd)
- Verification script: [verify_multi_task_unet.py](file:///Users/pragya/Downloads/Papers%20major/wildfire_project/models/verify_multi_task_unet.py)
- Verification results JSON: [shape_verification.json](file:///Users/pragya/Downloads/Papers%20major/wildfire_project/results/phase6a_architecture/shape_verification.json)

---

## 1. Scientific Task-Feasibility Verdict (Part 2 — Critical Finding)

| Candidate Task | Input Req. | Independent GT Available? | Supported Mode | Verdict |
| :--- | :--- | :---: | :--- | :--- |
| **1. Burned-area segmentation** | Post-fire S2 (`9` ch) or Pre+Post (`18` ch) | **YES** (`burn2scar` EFFIS masks; `FLOGA` Hellenic Fire Service masks) | `[B, 1, H, W]`, `sigmoid`, BCE+Dice | **SUPPORTED** (both datasets) |
| **2. Burn-severity classification** | Pre+Post imagery | **NO** (zero field CBI / severity surveys!) | — | **UNSUPPORTED / FUTURE** *(using `dNBR` thresholds would be circular!)* |
| **3. Vegetation-impact estimation** | Pre+Post imagery | **NO** (zero field canopy/biomass loss GT!) | — | **UNSUPPORTED / FUTURE** *(using `ΔNDVI` would be circular!)* |
| **4. Vegetation-recovery estimation** | Multi-year time series | **NO** (zero multi-year field recovery GT!) | — | **UNSUPPORTED / FUTURE** *(`burn2scar` `old/older` are date-age only!)* |
| ***Aux:* Post-fire scar-age class (`scar_age`)** | Post-fire S2 (`9` ch) | **EFFIS date metadata (`burn2scar` ONLY)** | `[B, 4, H, W]`, `softmax`, masked CE (`0`=non-burn, `1`=fresh 0–90 d, `2`=old 90–365 d, `3`=older >365 d) | **SUPPORTED on `burn2scar` ONLY** *(absent in `FLOGA`; **NOT** severity or recovery!)* |

> [!IMPORTANT]
> **Explicit Honesty Statement:**
> - Across the **4 originally listed candidate tasks**, **ONLY 1 (`Burned-Area Segmentation`) has independent ground-truth labels across both datasets**. The other 3 (`burn_severity`, `vegetation_impact`, `vegetation_recovery`) are **NOT supported** and are **explicitly blocked with `ValueError`** inside `MultiTaskUNet` (**zero dummy heads created!**).
> - We **do NOT** silently present a single-head U-Net as a 4-task MTU-Net. Instead, `MultiTaskUNet` implements two honest, verified configurations:
>   1. **`burn2scar` 2-Task MTU-Net (`active_tasks = ["burn", "scar_age"]`, `in_channels = 9`):** Genuinely multi-task using `burn2scar`'s real EFFIS binary burn mask **plus** real EFFIS temporal scar-age class (`0–90 d`, `90–365 d`, `>365 d`).
>   2. **`FLOGA` 1-Task Binary Mode (`active_tasks = ["burn"]`, `in_channels = 18`):** Single-task burned-area baseline using stacked pre+post S2 (honestly labeled 1-task, NOT multi-task).

---

## 2. Final Architecture & Layer Justification (Parts 3 & 9)

*Base width `base_filters = 32` (chosen for fast, low-memory Apple Silicon MPS experiments; configurable to `64`).*

### 2.1 Layer-by-Layer Tensor Flow (`B = 2, H = 256, W = 256`)

| Block | Operation | Kernel / Stride / Pad | Norm / Act / Drop | Output Shape (`burn2scar` `in=9`) | Why Used |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **Input** | Multi-band S2 (`×0.0001`, train-only z-score at train time) | — | Masked by `valid_mask` | `[B, 9, 256, 256]` *(or `18` for `FLOGA`)* | Named 9-band canonical S2 intersection (`B02..B07,B8A,B11,B12`) |
| **Enc 1 (`e1`)** | `Conv2d(C_in→32)` × 2 | `3×3`, `s=1`, `p=1` | BN + ReLU | `[B, 32, 256, 256]` | Preserves fine burn-edge boundaries |
| **Pool 1** | `MaxPool2d` | `2×2`, `s=2` | — | `[B, 32, 128, 128]` | Translation invariance & receptive field growth |
| **Enc 2 (`e2`)** | `Conv2d(32→64)` × 2 | `3×3`, `s=1`, `p=1` | BN + ReLU | `[B, 64, 128, 128]` | Local texture & vegetation/char contrast |
| **Pool 2** | `MaxPool2d` | `2×2`, `s=2` | — | `[B, 64, 64, 64]` | Multi-scale context |
| **Enc 3 (`e3`)** | `Conv2d(64→128)` × 2 | `3×3`, `s=1`, `p=1` | BN + ReLU | `[B, 128, 64, 64]` | Patch-level scar morphology |
| **Pool 3** | `MaxPool2d` | `2×2`, `s=2` | — | `[B, 128, 32, 32]` | Broader landscape context |
| **Enc 4 (`e4`)** | `Conv2d(128→256)` × 2 | `3×3`, `s=1`, `p=1` | BN + ReLU | `[B, 256, 32, 32]` | High-level fire vs. bare-soil/water disambiguation |
| **Pool 4** | `MaxPool2d` | `2×2`, `s=2` | — | `[B, 256, 16, 16]` | Entry to bottleneck |
| **Bottleneck (`b`)** | `Conv2d(256→512)` × 2 | `3×3`, `s=1`, `p=1` | BN + ReLU + `Dropout2d(0.2)` | `[B, 512, 16, 16]` | Shared global context; dropout mitigates overfitting on small `FLOGA` / `359` `burn2scar` train patches |
| **Dec Stage 4** *(per task)* | `ConvTranspose2d(512→256)` + `cat(e4)` → `Conv(512→256)` × 2 | `2×2 s=2` / `3×3 p=1` | BN + ReLU | `[B, 256, 32, 32]` | Restores spatial resolution with `e4` skip |
| **Dec Stage 3** *(per task)* | `ConvTranspose2d(256→128)` + `cat(e3)` → `Conv(256→128)` × 2 | `2×2 s=2` / `3×3 p=1` | BN + ReLU | `[B, 128, 64, 64]` | Restores scar shape with `e3` skip |
| **Dec Stage 2** *(per task)* | `ConvTranspose2d(128→64)` + `cat(e2)` → `Conv(128→64)` × 2 | `2×2 s=2` / `3×3 p=1` | BN + ReLU | `[B, 64, 128, 128]` | Sharpens medium edges with `e2` skip |
| **Dec Stage 1** *(per task)* | `ConvTranspose2d(64→32)` + `cat(e1)` → `Conv(64→32)` × 2 | `2×2 s=2` / `3×3 p=1` | BN + ReLU | `[B, 32, 256, 256]` | Pixel-exact boundary recovery with `e1` skip |
| **Burn Head** | `Conv2d(32→1, 1×1)` + `sigmoid` | `1×1`, `s=1`, `p=0` | Sigmoid (`thr=0.5`) | `[B, 1, 256, 256]` | Binary burned-area probability map |
| **Scar-Age Head** *(`burn2scar` only)* | `Conv2d(32→4, 1×1)` + `softmax(dim=1)` | `1×1`, `s=1`, `p=0` | Softmax | `[B, 4, 256, 256]` | 4-class temporal scar-age probabilities |

---

## 3. Mathematical Formulation (Part 4)

Given input tensor $\mathbf{X} \in \mathbb{R}^{B \times C_{\text{in}} \times H \times W}$ and boolean validity mask $\mathbf{M} \in \{0,1\}^{B \times H \times W}$:

1. **Shared Encoder:** For stage $l \in \{1, 2, 3, 4\}$ with $\mathbf{h}_0 = \mathbf{X}$:
   $$\mathbf{e}_l = f_{\text{enc}}^{(l)}(\mathbf{h}_{l-1}), \qquad \mathbf{h}_l = \operatorname{MaxPool}_{2\times 2}(\mathbf{e}_l)$$
2. **Bottleneck:**
   $$\mathbf{b} = \operatorname{Dropout2d}_{0.2}\!\big(f_{\text{bn}}(\mathbf{h}_4)\big) \in \mathbb{R}^{B \times 512 \times H/16 \times W/16}$$
3. **Task-Specific Decoders & Skip Connections:** For each active task $t \in \mathcal{T}$ (where $\mathcal{T} = \{\text{burn}, \text{scar\_age}\}$ on `burn2scar`, or $\{\text{burn}\}$ on `FLOGA`), setting $\mathbf{d}_4^{(t)} = \mathbf{b}$ and stepping $l = 4, 3, 2, 1$:
   $$\mathbf{d}_{l-1}^{(t)} = f_{\text{dec}, l}^{(t)}\!\Big(\big[\operatorname{Up}_{2\times}(\mathbf{d}_l^{(t)}) \;\|\; \mathbf{e}_l\big]\Big)$$
   $$\mathbf{z}^{(t)} = \operatorname{Conv}_{1\times 1}^{(t)}(\mathbf{d}_0^{(t)}), \qquad \hat{\mathbf{y}}^{\text{burn}} = \sigma(\mathbf{z}^{\text{burn}}), \quad \hat{\mathbf{y}}^{\text{age}} = \operatorname{softmax}(\mathbf{z}^{\text{age}})$$
4. **Masked Individual Losses (strictly over valid pixels $\Omega = \{(i,y,x) : M_{i,y,x}=1\}$):**
   - **Burned-area loss (Weighted BCE + Soft Dice):**
     $$\mathcal{L}_{\text{burn}} = (1-\alpha)\,\frac{1}{|\Omega|}\sum_{\Omega}\operatorname{BCE}_w(z^{\text{burn}}, y^{\text{burn}}) + \alpha\!\left(1 - \frac{2\sum_{\Omega}\hat{y}^{\text{burn}} y^{\text{burn}} + \epsilon}{\sum_{\Omega}\hat{y}^{\text{burn}} + \sum_{\Omega} y^{\text{burn}} + \epsilon}\right)$$
   - **Scar-age loss (Masked Cross-Entropy, `ignore_index=-100` on invalid pixels):**
     $$\mathcal{L}_{\text{age}} = -\frac{1}{|\Omega|}\sum_{\Omega} \log \hat{y}^{\text{age}}_{y^{\text{age}}}$$
5. **Combined Multi-Task Loss (ONLY active supported tasks included!):**
   $$\mathcal{L}_{\text{total}} = \lambda_{\text{burn}} \mathcal{L}_{\text{burn}} + \lambda_{\text{age}} \mathcal{L}_{\text{age}} \qquad (\text{defaults: } \lambda_{\text{burn}}=1.0,\;\lambda_{\text{age}}=0.5)$$
   *(Terms $\lambda_{\text{severity}}\mathcal{L}_{\text{severity}}$ and $\lambda_{\text{vegetation}}\mathcal{L}_{\text{vegetation}}$ are **omitted** until independent ground-truth labels exist. Task weights should later be tuned on validation PR-AUC / Dice or via homoscedastic uncertainty weighting.)*

---

## 4. Verification Results (Executed on Synthetic Tensors — NO Training)

**Environment:** PyTorch **`2.16.0`**, Python **`3.14.4`**, `mps_built = True`, **`mps_available = True`**, `cuda_available = False`.

| Test Configuration | Device | Input Shape | Output Shapes | Total / Trainable Params | FP32 Weight Mem | Est. `B=8` Train Mem | Finite? | Gradient Flow (Enc / BN / Dec) |
| :--- | :---: | :---: | :--- | :---: | ---: | ---: | :---: | :---: |
| **`burn2scar_2task`** | CPU | `[2, 9, 256, 256]` | `burn [2,1,256,256]`, `scar_age [2,4,256,256]` | **`10,813,701`** | `41.25 MB` | `~677.0 MB` | **PASS** | **True / True / `{burn: True, scar_age: True}`** |
| **`burn2scar_2task`** | **MPS** | `[2, 9, 256, 256]` | `burn [2,1,256,256]`, `scar_age [2,4,256,256]` | **`10,813,701`** | `41.25 MB` | `~677.0 MB` | **PASS** | **True / True / `{burn: True, scar_age: True}`** |
| **`floga_1task_burn`** | CPU | `[2, 18, 256, 256]` | `burn [2,1,256,256]` | **`7,767,361`** | `29.63 MB` | `~630.5 MB` | **PASS** | **True / True / `{burn: True}`** |
| **`floga_1task_burn`** | **MPS** | `[2, 18, 256, 256]` | `burn [2,1,256,256]` | **`7,767,361`** | `29.63 MB` | `~630.5 MB` | **PASS** | **True / True / `{burn: True}`** |

- **Unsupported-task guard checks:** `burn_severity` → **PASS (`ValueError`)** · `vegetation_impact` → **PASS (`ValueError`)** · `vegetation_recovery` → **PASS (`ValueError`)**.
- **Trained checkpoint saved?** **NO** (`trained: false`; zero epochs, zero optimizer steps).

---

## 5. Dataset Compatibility, Limitations & Future Improvements

- **Compatible now:**
  - `burn2scar` (`train`: `359`, `val`: `120`, `test`: `118` valid tiles; `in_channels = 9`, `active_tasks = ["burn", "scar_age"]`, L1C TOA).
  - `FLOGA` (`train`: `208`, `val`: `197` valid, `test`: `426` valid; `in_channels = 18` pre+post stacked, `active_tasks = ["burn"]`, L2A BOA).
  - Similipal `S2 20m` (`1,029` patches): compatible for **inference only** (`18` ch pre+post with `FLOGA` L2A model, or `9` ch post-fire with `burn2scar` model — **note L1C/L2A domain shift!**).
- **Limitations & future work:**
  1. Only **burned-area segmentation** is shared across both datasets; **burn severity, vegetation impact, and recovery** require independent field/expert labels before adding decoder heads.
  2. `scar_age` reflects **EFFIS date windows**, not optical scar persistence (README warns only ~42% of `old_burn` still shows `dNBR ≥ 0.05`).
  3. Stacked `pre+post` (`18` ch) in `FLOGA` mode is an early-fusion baseline — proper bitemporal feature differencing belongs in a future **Siamese U-Net** stage (explicitly out of scope for Phase 6A).
  4. `ConvTranspose2d` can occasionally cause checkerboard artifacts; `upsample_mode="bilinear"` is already built in for ablation.
  5. Consider `norm="group"` if small batch sizes (`B ≤ 2`) degrade `BatchNorm2d` stability on MPS.
