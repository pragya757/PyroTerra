"""Phase 5B independent verification script.

Audits every generated .npz patch in results/phase5b_patch_manifest.csv:
  - Existence, readability, exact keys, shapes, dtypes, band names & order
  - Zero NaN/Inf inside valid_mask == True pixels
  - Zero corrupted or empty (zero-valid) patches
  - burn2scar official split zero-leakage check (fire_id & 0.5-deg block) + 3 empty tiles excluded
  - FLOGA approved split check (exact event assignments, max bbox IoU = 0.000000, no val/test rebalancing)
  - Similipal strictly inference_only (no label/mask keys inside any Similipal .npz!)
  - Positive vs negative counts & per-event statistics
Saves results/phase5b_quality_report.json.
"""

from pathlib import Path
import csv
import json
import numpy as np
import pandas as pd
import rasterio

PROJ = Path("/Users/pragya/Downloads/Papers major/wildfire_project")
RESULTS = PROJ / "results"
MANIFEST = RESULTS / "phase5b_patch_manifest.csv"
REJECTED = RESULTS / "phase5b_rejected_patches.csv"
OUT_JSON = RESULTS / "phase5b_quality_report.json"

EXPECTED_B2S_BANDS = ["B02", "B03", "B04", "B05", "B06", "B07", "B8A", "B11", "B12"]
EXPECTED_FLOGA_BANDS = ["B02", "B03", "B04", "B05", "B06", "B07", "B8A", "B11", "B12"]
EXPECTED_SIM_S2_BANDS = ["B2", "B3", "B4", "B5", "B6", "B7", "B8A", "B11", "B12"]
EXPECTED_SIM_L89_BANDS = ["SR_B2", "SR_B3", "SR_B4", "SR_B5", "SR_B6", "SR_B7"]
EXPECTED_SIM_MOD_BANDS = ["sur_refl_b03", "sur_refl_b04", "sur_refl_b01", "sur_refl_b02", "sur_refl_b06", "sur_refl_b07", "sur_refl_b05"]

APPROVED_FLOGA = {
    "train": {
        "2019/662850_102", "2021/869475_233", "2021/882005_641",
        "2017/519057_417", "2017/501230_16", "2020/786481_337",
        "2020/742837_34", "2020/744130_40", "2021/881961_635",
    },
    "val": {
        "2017/499999_8", "2020/743489_37", "2021/869091_219",
        "2020/786775_345", "2020/794018_404",
    },
    "test": {
        "2021/887929_754", "2019/637342_48",
    },
}


def bbox_iou(a, b):
    ix0, iy0 = max(a[0], b[0]), max(a[1], b[1])
    ix1, iy1 = min(a[2], b[2]), min(a[3], b[3])
    if ix1 <= ix0 or iy1 <= iy0:
        return 0.0
    inter = (ix1 - ix0) * (iy1 - iy0)
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter)


def main():
    df = pd.read_csv(MANIFEST)
    rej = pd.read_csv(REJECTED) if REJECTED.exists() else pd.DataFrame()
    print(f"Verifying {len(df)} generated patches (rejected={len(rej)})...")

    corrupted = []
    empty_valid = []
    bad_bands = []
    bad_dtypes = []
    bad_shapes = []
    nan_on_valid = []
    similipal_has_labels = []

    for _, r in df.iterrows():
        p = Path(r["path"])
        ds = r["dataset"]
        if not p.exists():
            corrupted.append({"patch_id": r["patch_id"], "err": "missing"})
            continue
        try:
            with np.load(p, allow_pickle=False) as z:
                keys = set(z.files)
                vm = z["valid_mask"]
                if vm.dtype != np.bool_ or not np.any(vm):
                    empty_valid.append(r["patch_id"])
                bnames = list(z["band_names"].tolist())

                if ds == "burn2scar":
                    img, idx, msk, age = z["image"], z["indices"], z["mask"], z["age"]
                    if bnames != EXPECTED_B2S_BANDS:
                        bad_bands.append(r["patch_id"])
                    if img.shape != (9, 256, 256) or idx.shape != (2, 256, 256) or msk.shape != (256, 256) or age.shape != (256, 256) or vm.shape != (256, 256):
                        bad_shapes.append(r["patch_id"])
                    if img.dtype != np.float32 or idx.dtype != np.float32 or msk.dtype != np.uint8:
                        bad_dtypes.append(r["patch_id"])
                    if not np.all(np.isfinite(img[:, vm])) or not np.all(np.isfinite(idx[:, vm])):
                        nan_on_valid.append(r["patch_id"])

                elif ds == "floga_s2":
                    pre, post, lbl, dn = z["pre"], z["post"], z["label"], z["dnbr"]
                    if bnames != EXPECTED_FLOGA_BANDS:
                        bad_bands.append(r["patch_id"])
                    if pre.shape != (9, 256, 256) or post.shape != (9, 256, 256) or lbl.shape != (256, 256) or dn.shape != (256, 256) or vm.shape != (256, 256):
                        bad_shapes.append(r["patch_id"])
                    if pre.dtype != np.float32 or post.dtype != np.float32 or lbl.dtype != np.uint8:
                        bad_dtypes.append(r["patch_id"])
                    if not np.all(np.isfinite(pre[:, vm])) or not np.all(np.isfinite(post[:, vm])) or not np.all(np.isfinite(dn[vm])):
                        nan_on_valid.append(r["patch_id"])

                else:
                    if "label" in keys or "mask" in keys:
                        similipal_has_labels.append(r["patch_id"])
                    pre, post, dn = z["pre"], z["post"], z["dnbr"]
                    exp_b = EXPECTED_SIM_S2_BANDS if ds == "similipal_s2" else (EXPECTED_SIM_L89_BANDS if ds == "similipal_landsat" else EXPECTED_SIM_MOD_BANDS)
                    if bnames != exp_b:
                        bad_bands.append(r["patch_id"])
                    if pre.dtype != np.float32 or post.dtype != np.float32 or dn.dtype != np.float32:
                        bad_dtypes.append(r["patch_id"])
                    if not np.all(np.isfinite(pre[:, vm])) or not np.all(np.isfinite(post[:, vm])):
                        nan_on_valid.append(r["patch_id"])
        except Exception as exc:
            corrupted.append({"patch_id": r["patch_id"], "err": repr(exc)})

    # ---- Split leakage checks ----
    # 1. burn2scar fire_id & 0.5-deg block check
    b2s_idx = pd.read_csv(PROJ / "datasets/burn2scar/index.csv")
    b2s_df = df[df["dataset"] == "burn2scar"].copy()
    b2s_meta = b2s_idx[["fire_id", "block", "split"]].drop_duplicates()
    b2s_merged = b2s_df[["event_id", "split"]].drop_duplicates().merge(b2s_meta, left_on="event_id", right_on="fire_id", suffixes=("_patch", "_official"))
    b2s_split_mismatch = int((b2s_merged["split_patch"] != b2s_merged["split_official"]).sum())
    b_fids = {sp: set(b2s_df[b2s_df["split"] == sp]["event_id"]) for sp in ("train", "val", "test")}
    b_blks = {sp: set(b2s_merged[b2s_merged["split_patch"] == sp]["block"]) for sp in ("train", "val", "test")}
    b2s_overlap = {
        "fire_tr_va": len(b_fids["train"] & b_fids["val"]),
        "fire_tr_te": len(b_fids["train"] & b_fids["test"]),
        "fire_va_te": len(b_fids["val"] & b_fids["test"]),
        "block_tr_va": len(b_blks["train"] & b_blks["val"]),
        "block_tr_te": len(b_blks["train"] & b_blks["test"]),
        "block_va_te": len(b_blks["val"] & b_blks["test"]),
        "official_split_mismatches": b2s_split_mismatch,
        "empty_tiles_present": len(set(b2s_df["patch_id"]) & {"effis_19794/2020-11-21T11-53-40", "effis_207480/2023-02-08T10-38-38", "effis_289770/2026-07-06T11-09-10"}),
    }

    # 2. FLOGA exact split membership + pairwise bbox IoU
    fl_df = df[df["dataset"] == "floga_s2"].copy()
    fl_actual = {sp: set(fl_df[fl_df["split"] == sp]["event_id"]) for sp in ("train", "val", "test")}
    fl_matches_approved = all(fl_actual[sp] == APPROVED_FLOGA[sp] for sp in ("train", "val", "test"))
    fq = json.loads((RESULTS / "floga_phase1_quality.json").read_text())
    ev_box = {}
    for e in fq["events"]:
        lbl_p = sorted(Path(e["dir"]).glob("*SEN2_2a_*_label.tiff"))[0]
        with rasterio.open(lbl_p) as s:
            b = s.bounds
            ev_box[e["event_id"]] = (b.left, b.bottom, b.right, b.top)
    fl_max_iou = {}
    for s1, s2 in (("train", "val"), ("train", "test"), ("val", "test")):
        fl_max_iou[f"{s1}_vs_{s2}"] = round(max(bbox_iou(ev_box[e1], ev_box[e2]) for e1 in fl_actual[s1] for e2 in fl_actual[s2]), 6)
    fl_val_test_modes = sorted(set(fl_df[fl_df["split"].isin(["val", "test"])]["sampling_mode"]))

    # Per-dataset & per-split summary
    summary_by_ds_split = {}
    for (ds, sp), g in df.groupby(["dataset", "split"]):
        summary_by_ds_split[f"{ds}__{sp}"] = {
            "patches": int(len(g)),
            "events": int(g["event_id"].nunique()),
            "pos_patches": int((g["is_positive"] == 1).sum()),
            "neg_patches": int((g["is_positive"] == 0).sum()),
            "valid_px": int(g["valid_px"].sum()),
            "burned_px": int(max(0, g["burned_px"].sum())) if (g["burned_px"] >= 0).all() else None,
            "unburned_px": int(max(0, g["unburned_px"].sum())) if (g["unburned_px"] >= 0).all() else None,
            "other_fire_px": int(g["other_fire_px"].sum()),
            "cloud_shadow_px": int(g["cloud_shadow_px"].sum()),
            "nodata_px": int(g["nodata_px"].sum()),
            "size_mb": round(float(g["size_bytes"].sum()) / 1e6, 2),
        }

    # Per-event FLOGA stats
    fl_per_event = []
    for (sp, ev), g in fl_df.groupby(["split", "event_id"]):
        fl_per_event.append({
            "split": sp, "event_id": ev, "patches": int(len(g)),
            "pos_patches": int((g["is_positive"] == 1).sum()),
            "neg_patches": int((g["is_positive"] == 0).sum()),
            "valid_px": int(g["valid_px"].sum()),
            "burned_px": int(g["burned_px"].sum()),
            "unburned_px": int(g["unburned_px"].sum()),
            "other_fire_px": int(g["other_fire_px"].sum()),
            "modes": sorted(set(g["sampling_mode"])),
        })

    norm_stats = json.loads((PROJ / "datasets/phase5_patches/norm_stats.json").read_text())

    out = {
        "total_patches": int(len(df)),
        "total_rejected": int(len(rej)),
        "rejected_by_reason": rej.groupby(["dataset", "reason"]).size().to_dict() if len(rej) else {},
        "total_size_gb": round(float(df["size_bytes"].sum()) / 1e9, 4),
        "checks": {
            "corrupted": corrupted,
            "empty_valid": empty_valid,
            "bad_bands": bad_bands,
            "bad_dtypes": bad_dtypes,
            "bad_shapes": bad_shapes,
            "nan_on_valid": nan_on_valid,
            "similipal_has_labels": similipal_has_labels,
        },
        "burn2scar_split_audit": b2s_overlap,
        "floga_split_audit": {
            "matches_approved_assignments": fl_matches_approved,
            "max_bbox_iou": fl_max_iou,
            "val_test_sampling_modes": fl_val_test_modes,
            "event_counts": {sp: len(fl_actual[sp]) for sp in ("train", "val", "test")},
        },
        "summary_by_dataset_split": summary_by_ds_split,
        "floga_per_event": fl_per_event,
        "norm_stats_keys_and_splits": {k: {"split": v["computed_from_split"], "valid_pixels": v["valid_pixels"], "bands": v["bands"]} for k, v in norm_stats.items()},
    }
    # Convert tuple keys in rejected_by_reason to strings for JSON
    out["rejected_by_reason"] = {f"{k[0]}__{k[1]}": int(v) for k, v in out["rejected_by_reason"].items()}
    OUT_JSON.write_text(json.dumps(out, indent=2))
    print(json.dumps({
        "total_patches": out["total_patches"],
        "total_rejected": out["total_rejected"],
        "total_size_gb": out["total_size_gb"],
        "check_counts": {k: len(v) for k, v in out["checks"].items()},
        "burn2scar_split_audit": out["burn2scar_split_audit"],
        "floga_split_audit": out["floga_split_audit"],
    }, indent=2))


if __name__ == "__main__":
    main()
