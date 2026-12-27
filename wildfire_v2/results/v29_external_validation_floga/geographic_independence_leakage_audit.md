# Geographic Independence & Leakage Audit (External Validation)

- **CaBuAr ↔ FLOGA V2:** **`0` overlapping bounding boxes (`max IoU = 0.000000`)** — completely disjoint continents (California, USA `2015–2022` vs. Greece/Aegean `2017–2021`).
- **CaBuAr ↔ Wildfires-CEMS:** `0` pairs (`IoU = 0.000000`), but CEMS is post-only (incompatible with temporal V2.9 models) and contains duplicate upstream event `EMSR226_AOI01_01 == EMSR247_AOI01_01`.
- **CaBuAr ↔ FireSR:** `0` pairs (`IoU = 0.000000`), but FireSR lacks 7/9 canonical bands and full `73.4 GB` archive is unacquired.
- **CaBuAr ↔ burn2scar:** `0` pairs (`IoU = 0.000000`), but burn2scar is `L1C TOA`, post-only, no terrain/watersheds, and scar-age labels.
- **FLOGA locked test protection:** Both FLOGA locked test events (`2019/637342_48` and `2021/887929_754`) were **strictly excluded** from this external evaluation (`44` non-test events evaluated).
- **Zero CaBuAr test access:** CaBuAr's `66`-sample locked test set was **NOT** touched during this audit.
