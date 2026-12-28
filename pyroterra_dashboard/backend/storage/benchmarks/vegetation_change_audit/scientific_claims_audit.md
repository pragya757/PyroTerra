# Scientific Claims & Wording Audit — Module 2

| Area | Existing Text / Behavior | Audit Finding | Classification | Recommended / Applied Fix |
|---|---|---|---|---|
| **Ecological recovery caveat** | Explicit caveat banner in UI & PDF: *"An increase in NDVI reflects increased spectral greenness only..."* | Accurate & cautious | **PASS** | Retain unchanged |
| **Two-date restriction** | CaBuAr 2-date run labeled *"Two-Date Vegetation Change Assessment (not long-term recovery)"* | Accurate & cautious | **PASS** | Retain unchanged |
| **Sign convention disclosure** | `dNDVI = post − pre`, `dNDMI = post − pre`, `dNBR = pre − post` shown in UI, JSON, and PDF | Accurate & prevents confusion between `dNDVI` and `dNBR` | **PASS** | Add explicit classification variable (`dNDVI`) note directly on Change Classes tab/chart |
| **Similipal 2023-03 date label** | Labeled `"long_term_post_fire"` relative to `2021-02-06` | **Misleading**: `2023-03` is the post-fire scene of a **separate 2023 fire event**! Comparing `2021-02 → 2023-03` conflates two fires + 2 yr recovery | **FAIL** | Relabel as `2023 fire-season post-fire`, add separate single-event `2021` & `2023` catalog entries, and refuse naive linear recovery extrapolation across a subsequent fire drop |
| **Fire-caused loss attribution** | Change classes say *"Strong vegetation decline"* (not *"Severe burn"*) | Appropriately neutral — decline can include phenology, drought, or snow/shadow | **PASS** | Explicitly mention non-fire confounders (phenology/moisture/cloud-shadow residuals) in UI warning |
| **Biomass / productivity / burn severity** | Not claimed anywhere; LST explicitly excluded for Sentinel-2 | Accurate | **PASS** | Retain unchanged |
