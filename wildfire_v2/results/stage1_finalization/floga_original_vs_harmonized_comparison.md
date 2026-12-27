# PyroTerra — Consolidated Original vs FLOGA-Harmonized V1 External Validation Report

> **Document Role:** Consolidates the frozen unharmonized baseline evaluations (`NB29`, `NB30`), the ESA PB `N0500` radiometric provenance investigation, and the controlled `FLOGA-Harmonized-V1` zero-shot evaluation into one publication-ready reference document. All numbers are drawn verbatim from frozen CSVs/reports.

---

## 1. Research Background

Zero-shot cross-region transfer tests whether wildfire segmentation models trained on one biome and sensor archive (here, California `CaBuAr` Sentinel-2 L2A) generalize reliably to geographically independent regions (Mediterranean Greece/Aegean `FLOGA V2`, zero bounding-box overlap, `IoU = 0.000000`). In Sentinel-2 L2A archives, **processing-baseline inconsistencies** (notably ESA's `+1000 DN` `BOA_ADD_OFFSET` introduced in PB `04.00` and retroactively applied across `2015–2023` in Collection-1 PB `05.00`) create a systematic `+0.1000` surface-reflectance shift if raw DN values are divided by `10,000` without subtracting `1,000`. Under frozen training-set z-score normalization, such an unharmonized offset shifts every optical band by `+1.1σ` to `+1.6σ`, confounding genuine biogeographic domain shift with an encoding mismatch.

---

## 2. Original Unharmonized FLOGA Evaluation (`NB29` & `NB30`)

Two frozen evaluations established the original unharmonized baseline (`floga_io.py`: `rho = DN / 10000.0`, no offset subtraction) over `44` non-test FLOGA V2 events (`43` non-zero: `6 × 20 m` native-resolution matched + `37 × 60 m` cross-resolution; zero-burned `2020/743489_37` excluded from macro averages):

- **`NB29` source:** `MTU-Net`, `A1: Siamese`, `A5: WST-MTUNet`, `A7: A5-Lite` *(raw `TP/FP/TN/FN` not persisted in NB29 CSV)*.
- **`NB30` source:** `A3: Terrain FiLM`, `A6: Cap-Matched` *(raw `TP/FP/TN/FN` persisted)*.

| Model (Source) | `ALL 43` PR-AUC | `ALL 43` Dice `@τ*` | `ALL 43` Dice `@0.50` | `20 m (n=6)` PR-AUC | `60 m (n=37)` PR-AUC | Unharmonized Rank (`ALL 43` PR-AUC) |
|---|---:|---:|---:|---:|---:|---:|
| **A3: Terrain FiLM** (`NB30`) | `0.3881 ± 0.0602` | `0.3319 ± 0.0765` | `0.3252` | `0.4106` | `0.3845` | **1** |
| **A5: WST-MTUNet** (`NB29`) | `0.3859 ± 0.0545` | `0.3272 ± 0.0658` | `0.3298` | `0.3618` | `0.3898` | **2** |
| **A7: A5-Lite** (`NB29`) | `0.3545 ± 0.1118` | `0.2811 ± 0.1052` | `0.2875` | `0.3174` | `0.3605` | **3** |
| **A1: Siamese** (`NB29`) | `0.3017 ± 0.1222` | `0.2137 ± 0.1129` | `0.2225` | `0.3242` | `0.2981` | **4** |
| **A6: Cap-Matched** (`NB30`) | `0.2862 ± 0.0709` | `0.2427 ± 0.0702` | `0.2511` | `0.3106` | `0.2822` | **5** |
| **MTU-Net** (`NB29`) | `0.2639 ± 0.1732` | `0.2259 ± 0.1596` | `0.2273` | `0.3271` | `0.2537` | **6** |

---

## 3. Radiometric Provenance Investigation

Two sequential forensic audits established why the original scores suffered a severe radiometric shift:

1. **Metadata evidence (`floga_radiometric_provenance_audit`):** **`2,347 / 2,347` (`100%`)** of rows in official `FLOGA-annotations/polygons/v2/fb_<YEAR>_final_images_4326.dbf` (`2017–2021`) cite reprocessed ESA Collection-1 **`N0500` (`PB 05.00`)** `.SAFE` products. Local GeoTIFFs store `uint16` DN (`nodata=65535`, `scale=1.0`, `offset=0.0`). Clear coastal sea pixels (`SCL = 6`, `200,023,573` px) peak sharply around `DN ≈ 1000`.
2. **Direct GEE pixel-to-pixel verification (`floga_upstream_lineage_verification`):** Matched `5` representative training scenes spanning `2017–2021` (`20 m` & `60 m`, `160,180` matched pixels/band) against `COPERNICUS/S2_SR` and `COPERNICUS/S2_SR_HARMONIZED`:
   - **Overall median `(FLOGA_DN − GEE_S2_SR_HARMONIZED_DN) = +1000.0 DN`** (`0.01%–0.03%` within `50 DN` of `0`).
   - On the two scenes where GEE also hosts `PB 05.00` (`2017/517631_378`, `2019/662850_102`), `median(FLOGA_DN − GEE_S2_SR_RAW_DN) = 0.0 DN` (`IQR = 0.0` across `B05–B12`).
   - **Final classification:** **`A — ORIGINAL OFFSET RETAINED`**.
3. **Scope & limitations:** Original `.SAFE` `MTD_MSIL2A.xml` headers are **not** bundled locally (`0` XML files), and direct GEE pixel matching covered `5` representative training scenes (`2017–2021`), not all `46` scenes individually. Because all `2,347/2,347` DBF rows uniformly reference `N0500`, applying the ESA PB `N0500` offset via a **separate versioned adapter** (`FLOGA-Harmonized-V1`) was scientifically justified while leaving NB29/NB30 frozen as historical unharmonized baselines.

---

## 4. `FLOGA-Harmonized-V1` Methodology

- **Lazy read-only adapter:** `wildfire_v2/preprocessing/floga_harmonized_v1.py` (`floga_io.py` and all `88` original non-test GeoTIFFs remain untouched).
- **Exact formula:** `rho = (DN - 1000.0) / 10000.0` (`float32`, computed in `float64` first).
- **Invalid-pixel handling:** `DN == 0`, `DN == 65535`, and non-finite remain `NaN`/invalid; `1` single partial-band `DN = 0` pixel in `2021/877515_493` (`1 / 6,241,268 = 0.000016%`, `0` burned pixels affected) is masked as `NaN`.
- **Negative reflectance:** Preserved without `[0, 1]` clipping.
- **Double-correction guard:** Rejects floating-point inputs, `already_harmonized=True`, and non-Sentinel-2 sensors.
- **Frozen protocol:** Exact same `18` CaBuAr-trained checkpoints, frozen CaBuAr train-only spectral (`cabuar_harmonized_v1_norm_stats.json`) and terrain (`cabuar_terrain_norm_stats.json`) z-score stats, locked `τ*` thresholds, `512 × 512` tiling, and masks. Zero retraining, zero fine-tuning, zero FLOGA fitting.

---

## 5. Original vs Harmonized Results

### A. Per-Band Radiometric Alignment (`143,989,416` Valid Land Observations / Band)

| Band | FLOGA Orig | FLOGA Harm | CaBuAr Train | `Orig − CaBuAr` | `Harm − CaBuAr` |
|---|---:|---:|---:|---:|---:|
| `B02` | `0.1645` | `0.0645` | `0.0648` | `+0.0996` | **`-0.0004`** |
| `B03` | `0.1917` | `0.0917` | `0.0879` | `+0.1038` | **`+0.0038`** |
| `B04` | `0.2049` | `0.1049` | `0.1061` | `+0.0988` | **`-0.0012`** |
| `B05` | `0.2490` | `0.1490` | `0.1354` | `+0.1135` | `+0.0135` |
| `B06` | `0.3277` | `0.2277` | `0.1843` | `+0.1434` | `+0.0434` |
| `B07` | `0.3577` | `0.2577` | `0.2053` | `+0.1524` | `+0.0524` |
| `B8A` | `0.3825` | `0.2825` | `0.2253` | `+0.1571` | `+0.0571` |
| `B11` | `0.3498` | `0.2498` | `0.2333` | `+0.1164` | `+0.0164` |
| `B12` | `0.2690` | `0.1690` | `0.1712` | `+0.0978` | **`-0.0022`** |

### B. Event-Macro `ALL 43` Non-Zero Events (`Orig` → `Harm`)

| Model | `Orig` PR-AUC | `Harm` PR-AUC | `Δ PR-AUC` | `p_holm` | `Orig` Dice `@τ*` | `Harm` Dice `@τ*` | `Δ Dice` | `p_holm` | `Harm` Dice `@0.50` | Rank (`Orig → Harm`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **A5: WST-MTUNet** | `0.3859` | **`0.5647`** | `+0.1787` | `<0.0001`* | `0.3272` | **`0.4961`** | `+0.1689` | `<0.0001`* | **`0.4925`** | `2 →` **`1`** |
| **A1: Siamese** | `0.3017` | **`0.5479`** | `+0.2462` | `<0.0001`* | `0.2137` | `0.4599` | `+0.2461` | `<0.0001`* | `0.4540` | `4 →` **`2`** |
| **A7: A5-Lite** | `0.3545` | `0.5434` | `+0.1889` | `<0.0001`* | `0.2811` | `0.4686` | `+0.1874` | `0.0001`* | `0.4664` | `3 →` **`3`** |
| **A3: Terrain FiLM** | `0.3881` | `0.5433` | `+0.1551` | `<0.0001`* | `0.3319` | `0.4434` | `+0.1114` | `0.0073`* | `0.4594` | `1 →` **`4`** |
| **A6: Cap-Matched** | `0.2862` | `0.5381` | `+0.2519` | `<0.0001`* | `0.2427` | `0.4546` | `+0.2119` | `0.0002`* | `0.4382` | `5 →` **`5`** |
| **MTU-Net** | `0.2639` | `0.5167` | `+0.2528` | `<0.0001`* | `0.2259` | `0.4505` | `+0.2246` | `<0.0001`* | `0.4477` | `6 →` **`6`** |

### C. Resolution-Stratified Results: `20 m` Native (`n = 6`) vs `60 m` Cross-Resolution (`n = 37`)

| Model | `20 m` PR-AUC (`Orig → Harm`, `Δ`, `p_holm`) | `20 m` Dice `@τ*` (`Orig → Harm`, `Δ`) | `60 m` PR-AUC (`Orig → Harm`, `Δ`, `p_holm`) | `60 m` Dice `@τ*` (`Orig → Harm`, `Δ`, `p_holm`) |
|---|---|---|---|---|
| **A5: WST-MTUNet** | `0.3618 →` **`0.4434`** (`+0.0816`, `0.4688`) | `0.3250 → 0.3922` (`+0.0673`) | `0.3898 →` **`0.5843`** (`+0.1945`, `<0.0001`*) | `0.3275 →` **`0.5129`** (`+0.1854`, `0.0001`*) |
| **A1: Siamese** | `0.3242 → 0.4095` (`+0.0853`, `0.4688`) | `0.2862 → 0.3728` (`+0.0867`) | `0.2981 → 0.5703` (`+0.2722`, `<0.0001`*) | `0.2020 → 0.4740` (`+0.2720`, `<0.0001`*) |
| **A7: A5-Lite** | `0.3174 → 0.4276` (`+0.1101`, `0.1875`) | `0.2798 →` **`0.3948`** (`+0.1150`) | `0.3605 → 0.5622` (`+0.2017`, `<0.0001`*) | `0.2813 → 0.4805` (`+0.1992`, `0.0002`*) |
| **A3: Terrain FiLM** | `0.4106 → 0.4326` (`+0.0221`, `1.0000`) | `0.3591 → 0.3462` (`-0.0129`) | `0.3845 → 0.5612` (`+0.1767`, `<0.0001`*) | `0.3275 → 0.4591` (`+0.1316`, `0.0049`*) |
| **A6: Cap-Matched** | `0.3106 → 0.3768` (`+0.0662`, `0.1875`) | `0.2774 → 0.3714` (`+0.0940`) | `0.2822 → 0.5643` (`+0.2821`, `<0.0001`*) | `0.2371 → 0.4681` (`+0.2311`, `0.0004`*) |
| **MTU-Net** | `0.3271 → 0.3958` (`+0.0687`, `0.2812`) | `0.2900 → 0.3636` (`+0.0736`) | `0.2537 → 0.5363` (`+0.2826`, `<0.0001`*) | `0.2155 → 0.4646` (`+0.2491`, `<0.0001`*) |

### D. Pooled Pixel-Level Results (`ALL 43` Non-Zero Events)

| Model | Condition | Pooled Dice `@τ*` | Pooled IoU `@τ*` | Pooled Prec | Pooled Rec | Pooled FPR | Pooled Dice `@0.50` |
|---|---|---:|---:|---:|---:|---:|---:|
| **A1: Siamese** | `Harm` | `0.2248 ± 0.0621` | `0.1276` | `0.1324` | `0.8248` | `0.00345` | `0.2189` |
| **MTU-Net** | `Harm` | `0.2073 ± 0.0055` | `0.1157` | `0.1182` | `0.8452` | `0.00366` | `0.2064` |
| **A5: WST-MTUNet** | `Harm` | `0.1975 ± 0.0038` | `0.1096` | `0.1117` | `0.8510` | `0.00392` | `0.1967` |
| **A7: A5-Lite** | `Harm` | `0.1941 ± 0.0251` | `0.1076` | `0.1095` | `0.8625` | `0.00413` | `0.1924` |
| **A3: Terrain FiLM** | `Orig → Harm` | `0.2190 → 0.1827` | `0.1231 → 0.1006` | `0.1370 → 0.1020` | `0.5589 → 0.8783` | `0.00204 → 0.00451` | `0.2303 → 0.1920` |
| **A6: Cap-Matched** | `Orig → Harm` | `0.1660 → 0.1650` | `0.0953 → 0.0901` | `0.1214 → 0.0914` | `0.3177 → 0.8704` | `0.00233 → 0.00514` | `0.1603 → 0.1582` |

### E. Key Paired Cross-Model Contrasts (`ALL 43`, Holm-Adjusted)

| Contrast | `Orig` `Δ PR-AUC` (`p_holm`) | `Harm` `Δ PR-AUC` (`p_holm`) | `Harm` `Δ Dice @τ*` (`p_holm`) | Takeaway |
|---|---:|---:|---:|---|
| **`A3 − A6`** | `+0.1019` (**`0.0057*`**) | `+0.0051` (`0.9313`, NS) | `-0.0113` (`1.0000`, NS) | Earlier FiLM > Capacity advantage **collapsed** |
| **`A5 − A6`** | `+0.0997` (**`0.0001*`**) | **`+0.0265` (`0.0203*`)** | **`+0.0414` (`0.0062*`)** | `A5` remains significantly ahead of `A6` |
| **`A5 − A3`** | `-0.0022` (`0.7176`, NS) | `+0.0214` (`0.3113`, NS) | **`+0.0527` (`0.0005*`)** | `A5` leads Dice strongly; PR-AUC NS |
| **`A5 − A7`** | `+0.0314` (**`0.0304*`**) | `+0.0212` (`0.2726`, NS) | **`+0.0275` (`0.0078*`)** | `A5` leads Dice; PR-AUC NS |

---

## 6. Main Scientific Findings

1. **Removing the `+1000 DN` offset drove massive event-macro gains across every architecture (`+0.155` to `+0.253` PR-AUC, all `p_holm < 0.0001`)** — with zero retraining — proving that unharmonized processing baselines can severely depress and distort zero-shot OOD benchmarks.
2. **Model rankings changed materially:** Spectral-only baselines (`MTU-Net`, `A1`, `A6`) recovered the most (`+0.246` to `+0.253` PR-AUC), moving `A1` from `#4 → #2` while `A3` dropped from `#1 → #4` and **`A5: WST-MTUNet`** rose to **`#1`** across `ALL 43`, `20 m`, and `60 m`.
3. **Why the earlier `A3 vs A6` advantage disappeared:** Under unharmonized `+0.1000 ρ` inputs, `A3`'s terrain conditioning buffered the offset shift far better than spectral-only `A6` (`+0.1019*`). Once radiometric baselines matched, `A3 − A6` collapsed to `+0.0051` (`p_holm = 0.9313`).
4. **Why `A5` remains strong after harmonization:** Full watershed + terrain conditioning (`A5`) delivers the highest event-macro PR-AUC (`0.5647`) and Dice (`0.4961`, `Dice @0.50 = 0.4925`), retaining Holm-significant edges over `A6` (both PR-AUC & Dice) and over `A3`/`A7` (Dice `@τ*`).
5. **Why pooled metrics tell a different story from event-macro metrics:** On `ALL 43` pooled pixels, harmonization boosted recall (`0.56 → 0.88` for `A3`, `0.32 → 0.87` for `A6`) while roughly doubling FPR (`0.0020 → 0.0045`, `0.0023 → 0.0051`). Because huge unburned backgrounds dominate pooled counts on a few large `20 m` scenes, **pooled Dice declined for `A3` (`0.2190 → 0.1827`)** — demonstrating that improved sensitivity **must** be weighed alongside false-positive control.
6. **Why `20 m` and `60 m` must be reported separately:** All `6/6` models gain strongly and significantly on `60 m` (`n = 37`, all `p_holm ≤ 0.0049`), while `20 m` (`n = 6`) shows consistent descriptive PR-AUC gains (`+0.022` to `+0.110`) with wide CIs and no Holm significance (`p_holm ≥ 0.1875`).

---

## 7. Remaining Limitations

- **Residual spectral domain shift:** Even post-harmonization, Mediterranean `FLOGA` remains brighter than California `CaBuAr` in Red-Edge/NIR/SWIR1 (`B05: +0.0135`, `B06: +0.0434`, `B07: +0.0524`, `B8A: +0.0571`, `B11: +0.0164`).
- **Biogeographic & terrain shift:** Mean elevation drops `-0.79σ` (`916 m → 341 m`), alongside vegetation, soil, and fire-regime differences between California and Greece.
- **Resolution & sample-size imbalance:** `37/43` non-zero events are `60 m` cross-resolution; only **`6`** are native `20 m`.
- **Shared source scene pairs:** `3` pairs of `train` `60 m` events share identical GeoTIFF SHA-256 digests (`40` unique scene pairs out of `43`; sensitivity test confirms all conclusions hold unchanged).
- **SCL masking asymmetry:** `FLOGA` excludes `SCL` clouds/shadows/cirrus and sea; `CaBuAr` lacks upstream cloud/shadow QA masks.
- **Unassessed tasks/regions:** No independent burn-severity validation, no validated post-fire vegetation-recovery assessment, and no Similipal / Indian forest external validation yet.

---

## 8. Publication-Ready Conclusions

### Claims Supported by Current Evidence
- Published `FLOGA-GeoTIFFs` retain the ESA PB `N0500` `+1000 DN` `BOA_ADD_OFFSET` (verified by `2,347/2,347` DBF records + 5-scene GEE pixel-to-pixel comparison).
- Correcting that offset *without retraining* significantly improves zero-shot event-macro `PR-AUC` (`+0.155` to `+0.253`, `p_holm < 0.0001`) and `Dice @τ*` (`+0.111` to `+0.246`, `p_holm ≤ 0.0073`) across all `6` architectures on `ALL 43` (and `n = 40` deduplicated scene pairs).
- Unharmonized baselines can invert model rankings and exaggerate apparent robustness gains (`A3 − A6` collapsed from `+0.1019*` to `+0.0051` NS).
- Post-harmonization, **`A5: WST-MTUNet`** ranks #1 on event-macro external `PR-AUC` (`0.5647`) and `Dice @τ*` (`0.4961`), staying statistically ahead of capacity-matched spectral-only `A6`.

### Claims Requiring Additional Validation
- Generalization to **native `20 m`** external imagery (`n = 6` currently underpowered).
- Whether `A5` beats `A3` or `A7` on threshold-free external `PR-AUC` (currently NS).
- Transferability to Indian tropical deciduous forests (Similipal Biosphere Reserve), burn severity, and post-fire recovery monitoring.

### Claims That Must NOT Be Made
- Do **not** claim radiometric harmonization solves cross-region domain shift (residual NIR/Red-Edge shift and pooled FPR increase remain).
- Do **not** claim `A3` FiLM outperforms `A6` on harmonized external data.
- Do **not** claim the system predicts wildfire ignition, occurrence, or future fire spread.
- Do **not** claim burn-severity or ecological recovery accuracy without independent reference labels.
