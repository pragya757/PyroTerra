# Wildfire Project V2 — Updated Roadmap

**Updated:** 2026-12-22 (after V2.0 + V2.1 completion; stopped awaiting approval for V2.2+)

| Phase | Scope | Status | Gate / Next Decision |
|---|---|---|---|
| **V2.0** | Clean `wildfire_v2/` scaffold, docs, references, config pointers (zero dataset copy) | **DONE** | Complete |
| **V2.1** | Deduplicated on-the-fly crop sampler, two-tier validation reporting, 3-epoch rolling composite checkpoint selector, 6 executed notebooks, synthetic test suite | **DONE** | Review verification report |
| **V2.2** | Optional selective `FLOGA` expansion (more footprint-disjoint 20 m + 60 m events, incl. `2018`) | **PENDING** | Requires user approval & storage estimate |
| **V2.3** | `Copernicus DEM GLO-30` + `HydroBASINS L12` alignment for `FLOGA` (required before `WST-MTUNet`!) | **PENDING** | Requires user approval & GEE export estimate |
| **V2.4** | Clean-room implementation & synthetic verification of `MTU-Net`, `Siamese U-Net`, `WST-MTUNet` | **PENDING** | After V2.2/V2.3 decision |
| **V2.5** | Controlled 3-seed benchmark + ablations on locked `FLOGA` split | **PENDING** | After V2.4 |
| **V2.6** | Single-pass locked `FLOGA test` evaluation across all 3 models | **PENDING** | After V2.5 frozen |
| **V2.7** | Separate `burn2scar` 2-task track (`burn + scar_age`) | **PENDING** | Independent milestone |
| **V2.8** | Decoupled `Similipal` inference, cross-sensor comparison & watershed recovery analysis | **PENDING** | After V2.6 |
