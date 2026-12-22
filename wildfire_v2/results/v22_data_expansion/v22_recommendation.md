# V2.2 — Final Recommendation & Approval Gate

**Date:** 2026-12-22  
**Status:** **STOPPED after audit & planning** — awaiting explicit user approval before downloading any bytes.

## Recommended Decision: **Approve Tier B Hybrid Expansion (`34` New Events, `~16.8 GB` Disk)**

1. **Why Tier B over Tier A (`8.8 GB`) or Tier C (`34.3 GB`)?**
   - **Solves our #1 Phase 6B.4 bottleneck:** jumps `FLOGA train` from **`9` → `37` independent wildfire events** (`4.1×` more fires!), adds the missing **`2018`** year (`+6` events across `train`+`val`), and jumps **`sen2_20` `train` events from `1` → `5`** (breaking `2019/662850_102`'s `83.1%` pixel monopoly!).
   - **Strengthens validation reliability:** jumps `FLOGA val` from **`5` → `11` events** across two brand-new island regions (`Cyclades` + `East Aegean`), reducing single-event `PR-AUC` variance.
   - **Zero leakage:** verified `max IoU = 0.000000` vs. locked `test`, existing `val`, existing `train`, and between `new_train` vs. `new_val` — **deduplicated strictly by `(Year, ID)` fire key** (avoiding FLOGA's duplicate `_suffix` tar copies!).
   - **Safe storage:** **`~16.77 GB`** fits cleanly inside a **`20 GB`** cap and leaves **`~63 GiB`** free disk space (optional **S2-only without MODIS** drops it further to **`~12.70 GB`**!).
2. **Optional question before approving V2.2 download:**
   - Do you want **MODIS included** (`16.77 GB`) or **S2 + masks only** (`12.70 GB`) for the 34 new events?
   - Do you want to keep the **existing 2-event `test` split untouched** (recommended for strict Phase 6B comparability) **or** also reserve 2–3 `Kythira_South_Pelop` / `Central_Mainland` events for a more representative **multi-footprint V2 test split**? *(Nothing changed without your approval!)*
3. **Technical honesty note:** Because 33 of the 34 chosen events lie outside Phase 1's 11 scanned tar shards, their exact **cloud cover %**, **valid pixel counts**, and **tar shard offsets** are verified **during Stage 1–2 of the selective download** (before pulling full 259 MB / 2.25 GB imagery!) — any candidate failing the cloud/valid-pos pre-gate is automatically replaced by a same-region reserve event from `candidate_event_ranking.csv`.

*No datasets downloaded, no splits modified, no models trained. Waiting for your explicit approval to execute Tier B (or Tier A / Tier B S2-only).*
