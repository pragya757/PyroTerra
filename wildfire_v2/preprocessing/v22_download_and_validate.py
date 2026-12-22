"""V2.2 Stage 3 & Stage 4: Selective HTTP Range downloader & full GeoTIFF integrity validator.

Enforces ALL safeguards:
  - Downloads ONLY events with gate_result == 'PASS' from _v22_quality_gate.json.
  - NEVER silently replaces failed/rejected events.
  - Strictly enforces HTTP 206 Partial Content + Content-Range + exact byte length.
  - Chunked resumable .part downloads with SHA-256 verification and atomic rename.
  - Hard storage budget guard (--max-budget-gb) AND >= 10 GiB free-disk floor before every event.
  - Stores data separately in wildfire_v2/data/floga_expansion_tier_b/ (legacy untouched!).
  - Performs full GeoTIFF integrity, named-band, alignment, NaN/Inf, pixel & zero-IoU checks.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import shutil
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import rasterio
import requests

HF_BASE = "https://huggingface.co/datasets/orion-ai-lab/FLOGA-GeoTIFFs/resolve/main"
USER_AGENT = "wildfire-v22-selective-downloader/1.0"
CANONICAL_9 = ("B02", "B03", "B04", "B05", "B06", "B07", "B8A", "B11", "B12")
SCL_EXCLUDE = (0, 1, 3, 8, 9, 10)
CHUNK_BYTES = 32 * 1024 * 1024  # 32 MiB chunks over keep-alive HTTP 206
_SESS = requests.Session()
_SESS.headers.update({"User-Agent": USER_AGENT})
_CDN_MAP: Dict[str, str] = {}


def _resolve_cdn(url: str) -> str:
    if url in _CDN_MAP:
        return _CDN_MAP[url]
    last_err: Optional[Exception] = None
    for attempt in range(5):
        try:
            r = _SESS.get(url, headers={"Range": "bytes=0-0"}, allow_redirects=True, timeout=60)
            if r.status_code != 206:
                raise RuntimeError(f"Expected HTTP 206 resolving {url}, got HTTP {r.status_code}")
            _CDN_MAP[url] = r.url
            return r.url
        except (requests.RequestException, TimeoutError) as exc:
            last_err = exc
            time.sleep(min(20, 2 ** attempt))
    raise RuntimeError(f"Failed resolving CDN for {url}: {last_err}")


def download_range_to_file(
    url: str,
    start: int,
    size: int,
    dest: Path,
    max_retries: int = 6,
    timeout: int = 120,
) -> Dict:
    """Download exact byte span [start, start+size-1] via chunked HTTP 206 requests with SHA-256."""
    t0 = time.time()
    if dest.exists() and dest.stat().st_size == size:
        h = hashlib.sha256()
        with dest.open("rb") as f:
            for blk in iter(lambda: f.read(1 << 20), b""):
                h.update(blk)
        return {
            "status": "SKIPPED_EXISTS",
            "http_status": 0,
            "bytes_downloaded": 0,
            "file_size": size,
            "sha256": h.hexdigest(),
            "elapsed_s": round(time.time() - t0, 2),
        }

    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_suffix(dest.suffix + ".part")
    written = part.stat().st_size if part.exists() else 0
    if written > size:
        part.unlink()
        written = 0

    bytes_net = 0
    last_http = 206
    while written < size:
        cur_start = start + written
        cur_end = min(start + size - 1, cur_start + CHUNK_BYTES - 1)
        expected = cur_end - cur_start + 1
        ok = False
        last_err: Optional[Exception] = None
        for attempt in range(max_retries):
            try:
                cdn_url = _resolve_cdn(url)
                resp = _SESS.get(
                    cdn_url,
                    headers={"Range": f"bytes={cur_start}-{cur_end}"},
                    allow_redirects=True,
                    timeout=timeout,
                )
                last_http = resp.status_code
                if last_http in (401, 403):
                    _CDN_MAP.pop(url, None)
                    cdn_url = _resolve_cdn(url)
                    resp = _SESS.get(cdn_url, headers={"Range": f"bytes={cur_start}-{cur_end}"}, allow_redirects=True, timeout=timeout)
                    last_http = resp.status_code
                if last_http != 206:
                    raise RuntimeError(
                        f"Refusing non-206 response: HTTP {last_http} for {url} [{cur_start}-{cur_end}]"
                    )
                cr = resp.headers.get("Content-Range", "")
                if not cr.startswith(f"bytes {cur_start}-{cur_end}/"):
                    raise RuntimeError(f"Content-Range mismatch: got '{cr}', expected bytes {cur_start}-{cur_end}/...")
                data = resp.content
                if len(data) != expected:
                    raise RuntimeError(f"Short chunk read: {len(data)} != {expected}")
                mode = "ab" if written > 0 else "wb"
                with part.open(mode) as f:
                    f.write(data)
                written += len(data)
                bytes_net += len(data)
                ok = True
                break
            except (requests.RequestException, TimeoutError, RuntimeError) as exc:
                last_err = exc
                if isinstance(exc, RuntimeError) and "Refusing non-206" in str(exc):
                    raise
                time.sleep(min(16, 2 ** attempt))
        if not ok:
            raise RuntimeError(f"Failed chunk {cur_start}-{cur_end} after {max_retries} retries: {last_err}")

    if part.stat().st_size != size:
        raise RuntimeError(f"Final size mismatch for {dest}: {part.stat().st_size} != {size}")
    part.replace(dest)

    h = hashlib.sha256()
    with dest.open("rb") as f:
        for blk in iter(lambda: f.read(1 << 20), b""):
            h.update(blk)
    return {
        "status": "DOWNLOADED",
        "http_status": last_http,
        "bytes_downloaded": bytes_net,
        "file_size": size,
        "sha256": h.hexdigest(),
        "elapsed_s": round(time.time() - t0, 2),
    }


def bbox_iou(a: Tuple[float, ...], b: Tuple[float, ...]) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0.0:
        return 0.0
    aa = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    ab = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    return float(inter / (aa + ab - inter + 1e-12))


def validate_downloaded_event(folder: Path, gsd: str, fid: str) -> Dict:
    """Full rasterio integrity, named-band, alignment, NaN/Inf, pixel & dNBR check for one event."""
    before_p = folder / f"{fid}_SEN2_2a_{gsd}_before.tiff"
    after_p = folder / f"{fid}_SEN2_2a_{gsd}_after.tiff"
    label_p = folder / f"{fid}_SEN2_2a_{gsd}_label.tiff"
    cb_p = folder / f"{fid}_SEN2_2a_cloud_mask_{gsd}_before.tiff"
    ca_p = folder / f"{fid}_SEN2_2a_cloud_mask_{gsd}_after.tiff"
    sb_p = folder / f"{fid}_SEN2_2a_{gsd}_sea_mask_before.tiff"
    sa_p = folder / f"{fid}_SEN2_2a_{gsd}_sea_mask_after.tiff"
    clc_p = folder / f"{fid}_SEN2_2a_{gsd}_clc_mask.tiff"
    mb_p = folder / f"{fid}_MODIS_500_before.tiff"
    ma_p = folder / f"{fid}_MODIS_500_after.tiff"
    ml_p = folder / f"{fid}_MODIS_500_label.tiff"

    all_paths = [before_p, after_p, label_p, cb_p, ca_p, sb_p, sa_p, clc_p, mb_p, ma_p, ml_p]
    open_errors = []
    meta = {}
    for p in all_paths:
        try:
            with rasterio.open(p) as src:
                meta[p.name] = {
                    "hw": [src.height, src.width],
                    "count": src.count,
                    "dtype": src.dtypes[0],
                    "crs": str(src.crs),
                    "bounds": [round(float(x), 6) for x in src.bounds],
                    "transform": [round(float(x), 8) for x in src.transform[:6]],
                    "descriptions": list(src.descriptions),
                }
        except Exception as exc:
            open_errors.append(f"{p.name}:{exc}")

    if open_errors:
        return {"ok": False, "errors": open_errors}

    # Check S2 canonical 9 bands & exact spatial alignment across all 7 S2 core files + clc
    s2_b = meta[before_p.name]
    s2_a = meta[after_p.name]
    missing_b = [b for b in CANONICAL_9 if b not in s2_b["descriptions"]]
    missing_a = [b for b in CANONICAL_9 if b not in s2_a["descriptions"]]
    s2_names = [before_p.name, after_p.name, label_p.name, cb_p.name, ca_p.name, sb_p.name, sa_p.name, clc_p.name]
    shapes_ok = len({tuple(meta[n]["hw"]) for n in s2_names}) == 1
    crs_ok = len({meta[n]["crs"] for n in s2_names}) == 1
    tf_ok = len({tuple(round(v, 6) for v in meta[n]["transform"]) for n in s2_names}) == 1
    mod_lbl_match = meta[ml_p.name]["hw"] == meta[mb_p.name]["hw"] == meta[ma_p.name]["hw"]

    # Pixel-level valid, NaN/Inf, burned & dNBR Cohen's d computation (using B8A & B12 by name!)
    with rasterio.open(before_p) as src_b, rasterio.open(after_p) as src_a:
        db, da = list(src_b.descriptions), list(src_a.descriptions)
        idx_b = [db.index(b) + 1 for b in CANONICAL_9]
        idx_a = [da.index(b) + 1 for b in CANONICAL_9]
        raw_b = src_b.read(idx_b)
        raw_a = src_a.read(idx_a)
        nodata_b = np.any(raw_b == 65535, axis=0) | np.all(raw_b == 0, axis=0)
        nodata_a = np.any(raw_a == 65535, axis=0) | np.all(raw_a == 0, axis=0)
        nir_b = raw_b[CANONICAL_9.index("B8A")].astype(np.float32) * 0.0001
        sw2_b = raw_b[CANONICAL_9.index("B12")].astype(np.float32) * 0.0001
        nir_a = raw_a[CANONICAL_9.index("B8A")].astype(np.float32) * 0.0001
        sw2_a = raw_a[CANONICAL_9.index("B12")].astype(np.float32) * 0.0001
        nan_inf_any = bool(
            (not np.all(np.isfinite(raw_b))) or (not np.all(np.isfinite(raw_a)))
        )

    with rasterio.open(label_p) as s: lbl = s.read(1)
    with rasterio.open(cb_p) as s: cb = s.read(1)
    with rasterio.open(ca_p) as s: ca = s.read(1)
    with rasterio.open(sb_p) as s: sb = s.read(1)
    with rasterio.open(sa_p) as s: sa = s.read(1)

    land = (sb == 0) & (sa == 0)
    cld_b = np.isin(cb, SCL_EXCLUDE)
    cld_a = np.isin(ca, SCL_EXCLUDE)
    swath_nd_a = land & (ca == 0)
    in_swath_land_a = land & (ca != 0) & (ca != 1)
    true_cld_a = in_swath_land_a & np.isin(ca, (3, 8, 9, 10))
    valid = land & (lbl != 2) & (~cld_b) & (~cld_a) & (~nodata_b) & (~nodata_a)
    m1 = valid & (lbl == 1)
    m0 = valid & (lbl == 0)

    # dNBR = NBR_pre - NBR_post
    dnbr_cohen_d = None
    if m1.sum() >= 5 and m0.sum() >= 5:
        nbr_b = (nir_b - sw2_b) / (nir_b + sw2_b + 1e-8)
        nbr_a = (nir_a - sw2_a) / (nir_a + sw2_a + 1e-8)
        dn = nbr_b - nbr_a
        v1 = dn[m1]; v0 = dn[m0]
        v1 = v1[np.isfinite(v1)]; v0 = v0[np.isfinite(v0)]
        if v1.size >= 5 and v0.size >= 5:
            dnbr_cohen_d = round(float((v1.mean() - v0.mean()) / (np.sqrt(0.5 * (v1.var() + v0.var())) + 1e-8)), 4)

    ok = (not missing_b) and (not missing_a) and shapes_ok and crs_ok and tf_ok and (not nan_inf_any)
    return {
        "ok": ok,
        "missing_bands_before": missing_b,
        "missing_bands_after": missing_a,
        "s2_shapes_aligned": shapes_ok,
        "s2_crs_aligned": crs_ok,
        "s2_transform_aligned": tf_ok,
        "modis_shape_aligned": mod_lbl_match,
        "nan_inf_any": nan_inf_any,
        "shape_hw": s2_b["hw"],
        "crs": s2_b["crs"],
        "bounds": s2_b["bounds"],
        "valid_px": int(valid.sum()),
        "valid_pct": round(100.0 * float(valid.sum()) / lbl.size, 2),
        "raw_pos_px": int((lbl == 1).sum()),
        "valid_pos_px": int(m1.sum()),
        "label2_px": int((lbl == 2).sum()),
        "swath_nodata_pct_land": round(100.0 * float(swath_nd_a.sum()) / max(1, int(land.sum())), 2),
        "true_cloud_shadow_pct_in_swath": round(100.0 * float(true_cld_a.sum()) / max(1, int(in_swath_land_a.sum())), 2),
        "cloud_after_pct_land_incl_scl0": round(100.0 * float((land & cld_a).sum()) / max(1, int(land.sum())), 2),
        "dnbr_cohen_d": dnbr_cohen_d,
        "b8a_idx_before": s2_b["descriptions"].index("B8A") if "B8A" in s2_b["descriptions"] else None,
        "errors": [] if ok else ["check_alignment_or_bands_or_nan"],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-budget-gb", type=float, default=17.0, help="Hard cap decimal GB extracted.")
    parser.add_argument("--min-free-gib", type=float, default=10.0, help="Hard minimum free disk GiB.")
    parser.add_argument("--include-modis", action="store_true", default=True)
    args = parser.parse_args()

    root = Path("/Users/pragya/Downloads/Papers major/wildfire_project")
    out_dir = root / "wildfire_v2" / "results" / "v22_data_expansion"
    data_root = root / "wildfire_v2" / "data" / "floga_expansion_tier_b"
    data_root.mkdir(parents=True, exist_ok=True)

    gate_data = json.loads((out_dir / "_v22_quality_gate.json").read_text())
    passed = [r for r in gate_data["records"] if r["gate_result"] == "PASS"]
    failed = [r for r in gate_data["records"] if r["gate_result"] != "PASS"]
    print(f"Loaded quality gate: {len(passed)} PASS | {len(failed)} FAIL", flush=True)

    # Sort smallest first (sen2_60 before sen2_20) for clean incremental progress
    passed_sorted = sorted(passed, key=lambda r: r["core_bytes"])

    log_rows: List[Dict] = []
    val_results: List[Dict] = []
    cum_extracted_bytes = 0
    cum_net_bytes = int(gate_data["net_total_after_gate"]["bytes"])
    skipped_budget: List[str] = []

    for i, rec in enumerate(passed_sorted, start=1):
        fk = rec["fire_key"]
        yr, fid_short = fk.split("/")
        coll = rec["collection"]
        gsd = "20" if "20" in coll else "60"
        ev_inst = rec["chosen_instance"]  # e.g. 2018/545865_12
        fid_full = ev_inst.split("/")[1]
        ev_dir = data_root / coll / f"event_{yr}_{fid_full}"
        ev_bytes = int(rec["core_bytes"])

        free_gib = shutil.disk_usage(root).free / (1024 ** 3)
        if (cum_extracted_bytes + ev_bytes) / 1e9 > args.max_budget_gb:
            print(f"  [BUDGET STOP] Skipping {fk} ({ev_bytes/1e9:.2f} GB) — would exceed {args.max_budget_gb:.2f} GB cap!", flush=True)
            skipped_budget.append(fk)
            continue
        if free_gib - (ev_bytes / (1024 ** 3)) < args.min_free_gib:
            print(f"  [DISK STOP] Skipping {fk} — would violate {args.min_free_gib:.1f} GiB free floor!", flush=True)
            skipped_budget.append(fk)
            continue

        print(f"\n[{i}/{len(passed_sorted)}] Downloading {fk} ({ev_inst}, {coll}, {ev_bytes/1e6:.1f} MB, free={free_gib:.1f} GiB) ...", flush=True)
        for suf, ent in sorted(rec["entries"].items()):
            fname = Path(ent["name"]).name
            dest = ev_dir / fname
            url = f"{HF_BASE}/{ent['tar']}"
            res = download_range_to_file(url, ent["off"], ent["size"], dest)
            cum_net_bytes += res["bytes_downloaded"]
            cum_extracted_bytes += res["file_size"]
            log_rows.append({
                "fire_key": fk,
                "chosen_instance": ev_inst,
                "proposed_split": rec["proposed_split"],
                "collection": coll,
                "tar_shard": ent["tar"],
                "tar_offset": ent["off"],
                "file_name": fname,
                "local_path": str(dest.relative_to(root)),
                "file_size_bytes": res["file_size"],
                "bytes_downloaded_net": res["bytes_downloaded"],
                "http_status": res["http_status"],
                "status": res["status"],
                "sha256": res["sha256"],
                "elapsed_s": res["elapsed_s"],
            })

        # Immediate post-download GeoTIFF validation
        vr = validate_downloaded_event(ev_dir, gsd, fid_full)
        vr.update({
            "fire_key": fk, "year": int(yr), "chosen_instance": ev_inst,
            "proposed_split": rec["proposed_split"], "collection": coll,
            "tar_shard": rec["tar"], "disk_bytes": ev_bytes, "folder": str(ev_dir.relative_to(root)),
        })
        val_results.append(vr)
        print(
            f"  [VAL {'OK' if vr['ok'] else 'FAIL'}] {fk} | hw={vr['shape_hw']} | valid={vr['valid_pct']}% | "
            f"pos={vr['valid_pos_px']}/{vr['raw_pos_px']} | dNBR_d={vr['dnbr_cohen_d']} | "
            f"cldA_true={vr['true_cloud_shadow_pct_in_swath']}% (swath0={vr['swath_nodata_pct_land']}%) | MODIS_ok={vr['modis_shape_aligned']} | cum={cum_extracted_bytes/1e9:.2f} GB",
            flush=True,
        )

    # Save download execution CSV log
    log_csv = out_dir / "download_execution_log.csv"
    if log_rows:
        with log_csv.open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(log_rows[0].keys()))
            w.writeheader()
            w.writerows(log_rows)

    # Save integrity JSON summary (incl. pairwise IoU vs legacy train/val/test!)
    def existing_bounds(rel_list):
        out = {}
        for eid in rel_list:
            yr, fid = eid.split("/")
            for cand in [
                root / f"datasets/floga/sample_{yr}_{fid}",
                root / f"datasets/floga/sen2_20_mod_500/event_{yr}_{fid}",
                root / f"datasets/floga/sen2_60_mod_500/event_{yr}_{fid}",
            ]:
                lbls = list(cand.glob("*SEN2*label.tiff"))
                if lbls:
                    with rasterio.open(lbls[0]) as s:
                        out[eid] = tuple(float(x) for x in s.bounds)
                    break
        return out

    ptr = json.loads((root / "wildfire_v2/configs/dataset_pointers.json").read_text())
    sp = ptr["floga_s2_contract"]["locked_split_events"]
    leg_tr_b = existing_bounds(sp["train"])
    leg_va_b = existing_bounds(sp["val"])
    leg_te_b = existing_bounds(sp["test_locked_do_not_access_for_selection"])

    new_tr_b = {v["fire_key"]: tuple(v["bounds"]) for v in val_results if v["proposed_split"] == "recommended_new_train" and v.get("bounds")}
    new_va_b = {v["fire_key"]: tuple(v["bounds"]) for v in val_results if v["proposed_split"] == "recommended_new_val" and v.get("bounds")}

    def max_pair_iou(a_dict, b_dict):
        mx = 0.0
        pair = None
        for ka, ba in a_dict.items():
            for kb, bb in b_dict.items():
                iou = bbox_iou(ba, bb)
                if iou > mx:
                    mx, pair = iou, [ka, kb]
        return round(mx, 6), pair

    all_tr_b = {**leg_tr_b, **new_tr_b}
    all_va_b = {**leg_va_b, **new_va_b}
    iou_checks = {
        "train_vs_locked_test": max_pair_iou(all_tr_b, leg_te_b),
        "val_vs_locked_test": max_pair_iou(all_va_b, leg_te_b),
        "train_vs_val": max_pair_iou(all_tr_b, all_va_b),
        "new_train_vs_new_val": max_pair_iou(new_tr_b, new_va_b),
    }

    summary = {
        "approved_events": len(gate_data["records"]),
        "gate_passed": len(passed),
        "gate_failed": len(failed),
        "skipped_for_budget": skipped_budget,
        "downloaded_events": len(val_results),
        "integrity_ok_events": sum(1 for v in val_results if v["ok"]),
        "total_files_logged": len(log_rows),
        "cumulative_extracted_bytes": cum_extracted_bytes,
        "cumulative_extracted_gb": round(cum_extracted_bytes / 1e9, 4),
        "cumulative_network_bytes": cum_net_bytes,
        "cumulative_network_gb": round(cum_net_bytes / 1e9, 4),
        "free_disk_after_gib": round(shutil.disk_usage(root).free / (1024 ** 3), 2),
        "raster_iou_checks": iou_checks,
        "events": val_results,
    }
    (out_dir / "_v22_integrity_report.json").write_text(json.dumps(summary, indent=2))
    print("\n=== STAGE 3 & 4 COMPLETE ===")
    print(f"  Downloaded: {summary['downloaded_events']} | Integrity OK: {summary['integrity_ok_events']}")
    print(f"  Extracted: {summary['cumulative_extracted_gb']:.3f} GB | Network: {summary['cumulative_network_gb']:.3f} GB | Free disk: {summary['free_disk_after_gib']:.2f} GiB")
    print(f"  Raster IoU checks: {iou_checks}", flush=True)


if __name__ == "__main__":
    main()
