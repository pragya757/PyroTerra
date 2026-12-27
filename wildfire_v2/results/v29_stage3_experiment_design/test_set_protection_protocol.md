# Locked Test-Set Protection Protocol (PyroTerra V2.9 Stage 3)

## 1. Protected Splits Across PyroTerra

| Dataset | Locked Test Set | Status | Access Rule |
|---|---|---|---|
| **CaBuAr (Track A2)** | **`66` paired+terrain samples (`20` events)** *(subset of `68` `chabud_test.h5`)* | **LOCKED** | **ZERO access during training, LR scheduling, early stopping, or threshold tuning.** Evaluated **once** per frozen checkpoint at its val-calibrated threshold `τ*`. |
| **FLOGA V2 (Track A1)** | `2` events (`2019/637342_48`, `2021/887929_754`) | **LOCKED** | Untouched by Track A2; reserved for Track A1 / Track A3 zero-shot evaluation only. |
| **Wildfires-CEMS (Track B1)** | `99` scenes (`27` EMSR events) | **LOCKED** | Untouched by Track A2 (note `EMSR226`=`EMSR247` duplicate caveat). |
| **burn2scar (Track B2)** | `118` tiles (`60` fires) | **LOCKED** | Untouched by Track A2 (exclude `effis_54719` if ever combined w/ FLOGA!). |

## 2. Hard Programmatic Guards Required in Future Training Notebooks

1. Training scripts/notebooks MUST instantiate `CaBuArDataset(..., split="train")` and `CaBuArDataset(..., split="val")` ONLY inside the training loop.
2. Checkpoint selection (`best_composite`, `best_pooled_prauc`), `ReduceLROnPlateau`, early stopping, and threshold calibration (`τ* ∈ [0.10, 0.90]`) operate **exclusively** on `val` (`63` samples).
3. Test evaluation lives in a **separate read-only final cell / script** that loads the frozen `best_composite_seed<SEED>.pth` + frozen `val_threshold_seed<SEED>.json` and writes predictions & metrics once (never feeds back into hyperparameters or re-runs!).
4. Every test metric JSON records `"test_evaluated_once": true`, `"threshold_source": "val_only"`, and the exact SHA-256 of the frozen checkpoint and split manifest.
