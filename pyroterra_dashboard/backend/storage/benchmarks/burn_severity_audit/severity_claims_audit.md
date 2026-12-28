# PyroTerra Module 3 — Scientific Claims & Non-Fabrication Audit

| Claim / Requirement | Verified Status | Evidence |
|---|---|---|
| Binary burned-area masks NOT treated as severity truth | PASS | CaBuAr, FLOGA, MCD64A1, CEMS `DEL` explicitly flagged `is_severity_truth=False` |
| `burn2scar` scar-age NOT equated to burn severity | PASS | Flagged `scar_age_label`, `eligible_bitemporal_dnbr=no` |
| Wildfires-CEMS `GRA` (312/433 scenes) audited honestly | PASS | Verified on disk; flagged as post-fire-only rapid satellite damage grading (0/433 pre-fire), NOT field CBI truth |
| Thermal LST NOT fabricated from S2, MODIS, or L8/9 SR exports | PASS | `has_thermal_lst=False` everywhere (`ST_B10` absent locally) |
| Threshold-derived classes NOT claimed as validated accuracy | PASS | Zero accuracy/F1/confidence metrics shown; explicit warning banner in UI & PDF |
| Multi-sensor comparison aligns finer -> coarsest (no fake upsampling detail) | PASS | `Resampling.average` down to 500 m MODIS grid; inter-sensor `r/rho/kappa` labeled agreement only |
| Unrelated fire events blocked from single-event comparison | PASS | Live HTTP 400 returned comparing `similipal_2021` vs `cabuar_val_c90b185b_2` |
| Locked CaBuAr test split never accessed | PASS | Only `val` sample `c90b185b-3b2f-4e6a-a62b-8b847f0f7628_2` registered |
