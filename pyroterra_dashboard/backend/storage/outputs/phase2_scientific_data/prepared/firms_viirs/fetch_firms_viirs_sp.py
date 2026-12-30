"""Secure NASA FIRMS Historical VIIRS 375 m Standard Processing (SP) Retrieval Script.

Retrieves BOTH `VIIRS_SNPP_SP` and `VIIRS_NOAA20_SP` over the full Similipal GEE tile bbox
for the approved 2021 and 2023 study periods using exact non-overlapping 5-day windows.

Security guarantees:
- Reads FIRMS_MAP_KEY EXCLUSIVELY from `os.environ.get("FIRMS_MAP_KEY")`.
- NEVER hardcodes, prints, logs, writes, or embeds the key in any file, URL log, or exception.
- Redacts the key if it ever appears inside an HTTP/URLError string.

Scientific caveats:
- Active-fire thermal-anomaly POINT detections ONLY — NOT 20 m burned-area masks!
- Preserves raw API response CSVs verbatim alongside merged season CSV/GeoJSON & QA metadata.

Usage (from your authenticated terminal):
    export FIRMS_MAP_KEY="<your-key>"
    python3 fetch_firms_viirs_sp.py --dry-run   # verifies windows & env presence (0 API calls)
    python3 fetch_firms_viirs_sp.py             # runs 97 approved API calls (1 avail + 96 area)
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import hashlib
import io
import json
import os
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Tuple

# Full Similipal GEE tile (4275x4500 @ 20 m, EPSG:32645 -> EPSG:4326)
FULL_BBOX = (85.93244, 21.44255, 86.76355, 22.25887)  # west, south, east, north
# Core Similipal window (1660x1667 @ 20 m, EPSG:32645 -> EPSG:4326)
CORE_BBOX = (86.19832, 21.71883, 86.52100, 22.02128)  # west, south, east, north

PRODUCTS = ["VIIRS_SNPP_SP", "VIIRS_NOAA20_SP"]
SEASONS: Dict[str, Tuple[str, str]] = {
    "similipal_2021": ("2021-01-17", "2021-05-12"),
    "similipal_2023": ("2023-01-12", "2023-05-07"),
}
MAX_DAY_RANGE = 5
BASE_URL = "https://firms.modaps.eosdis.nasa.gov/api"
OUT_DIR = Path(__file__).resolve().parent


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def redact(text: str, key: str) -> str:
    return text.replace(key, "[REDACTED]") if key else text


def build_windows(start_s: str, end_s: str, max_days: int = MAX_DAY_RANGE) -> List[Dict[str, Any]]:
    """Build exact non-overlapping forward-inclusive [start, start + day_range - 1] windows."""
    cur = dt.date.fromisoformat(start_s)
    end = dt.date.fromisoformat(end_s)
    windows: List[Dict[str, Any]] = []
    covered: List[dt.date] = []
    while cur <= end:
        rem = (end - cur).days + 1
        span = min(max_days, rem)
        w_end = cur + dt.timedelta(days=span - 1)
        windows.append({
            "start_date": cur.isoformat(),
            "end_date": w_end.isoformat(),
            "day_range": span,
        })
        for k in range(span):
            covered.append(cur + dt.timedelta(days=k))
        cur = w_end + dt.timedelta(days=1)

    expected_days = (end - dt.date.fromisoformat(start_s)).days + 1
    assert len(covered) == expected_days, f"Coverage mismatch: {len(covered)} != {expected_days}"
    assert len(set(covered)) == expected_days, "Overlapping days detected!"
    return windows


def http_get_text(url: str, key: str, timeout: int = 30) -> Tuple[int, str, str]:
    req = urllib.request.Request(url, headers={"User-Agent": "PyroTerra-Phase2-Research/1.0"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
            return int(resp.status), raw, str(resp.headers.get("Content-Type", ""))
    except urllib.error.HTTPError as e:
        body = ""
        try:
            body = e.read().decode("utf-8", errors="replace")[:300]
        except Exception:
            pass
        raise RuntimeError(redact(f"HTTP {e.code} on request: {body}", key)) from None
    except Exception as e:
        raise RuntimeError(redact(f"{type(e).__name__}: {e}", key)) from None


def in_bbox(lon: float, lat: float, bbox: Tuple[float, float, float, float]) -> bool:
    w, s, e, n = bbox
    return (w <= lon <= e) and (s <= lat <= n)


def main() -> None:
    parser = argparse.ArgumentParser(description="Retrieve NASA FIRMS historical VIIRS 375 m SP records.")
    parser.add_argument("--dry-run", action="store_true", help="Print plan & verify env presence only (0 API calls).")
    parser.add_argument("--sleep-sec", type=float, default=0.35, help="Polite delay between API requests.")
    args = parser.parse_args()

    bbox_str = ",".join(f"{v:.5f}" for v in FULL_BBOX)
    plan: Dict[str, Any] = {
        "products": PRODUCTS,
        "full_bbox_wsen": list(FULL_BBOX),
        "core_bbox_wsen": list(CORE_BBOX),
        "max_day_range": MAX_DAY_RANGE,
        "date_window_semantics": "DATE is inclusive UTC start date; DAY_RANGE (1..5) spans [DATE, DATE + DAY_RANGE - 1]",
        "seasons": {},
        "total_area_calls": 0,
        "total_calls_with_availability_check": 0,
    }
    for season, (s_dt, e_dt) in SEASONS.items():
        wins = build_windows(s_dt, e_dt, MAX_DAY_RANGE)
        plan["seasons"][season] = {"start_date": s_dt, "end_date": e_dt, "days_inclusive": (dt.date.fromisoformat(e_dt) - dt.date.fromisoformat(s_dt)).days + 1, "window_count": len(wins), "windows": wins}
        plan["total_area_calls"] += len(wins) * len(PRODUCTS)
    plan["total_calls_with_availability_check"] = plan["total_area_calls"] + 1

    plan_path = OUT_DIR / "firms_viirs_request_plan.json"
    plan_path.write_text(json.dumps(plan, indent=2))

    key = os.environ.get("FIRMS_MAP_KEY", "").strip()
    print(f"FIRMS_MAP_KEY set in environment: {bool(key)} (value NEVER printed)")
    print(f"Products: {PRODUCTS}")
    print(f"Full bbox (W,S,E,N): {bbox_str}")
    print(f"Core bbox (W,S,E,N): {CORE_BBOX}")
    for season, info in plan["seasons"].items():
        print(f"  {season}: {info['start_date']} .. {info['end_date']} ({info['days_inclusive']} days, {info['window_count']} non-overlapping windows/product)")
    print(f"Total API calls planned: {plan['total_calls_with_availability_check']} (1 availability + {plan['total_area_calls']} area)")
    print(f"Saved exact window plan: {plan_path}")

    if args.dry_run:
        print("\nDRY-RUN complete. ZERO API calls made.")
        return

    if not key:
        print("\nERROR: FIRMS_MAP_KEY environment variable is not set. Run:\n  export FIRMS_MAP_KEY=\"<your-key>\"", file=sys.stderr)
        sys.exit(2)

    raw_root = OUT_DIR / "raw_chunks"
    raw_root.mkdir(parents=True, exist_ok=True)

    # Step 1: Verify historical archive availability BEFORE area downloads
    avail_url = f"{BASE_URL}/data_availability/csv/{key}/ALL"
    st_code, avail_text, ct = http_get_text(avail_url, key)
    avail_path = OUT_DIR / "raw_data_availability.csv"
    avail_path.write_text(avail_text, encoding="utf-8")
    print(f"\nAvailability check: HTTP {st_code}, saved {avail_path.name}")

    avail_map: Dict[str, Dict[str, str]] = {}
    for row in csv.DictReader(io.StringIO(avail_text)):
        pid = str(row.get("data_id") or "").strip()
        if pid:
            avail_map[pid] = {k: str(v).strip() for k, v in row.items()}

    for pid in PRODUCTS:
        if pid not in avail_map:
            raise RuntimeError(f"Product {pid} NOT found in FIRMS data_availability response! Aborting.")
        mn = avail_map[pid].get("min_date", "")
        mx = avail_map[pid].get("max_date", "")
        print(f"  Verified {pid}: min_date={mn}, max_date={mx}")
        for season, (s_dt, e_dt) in SEASONS.items():
            if (mn and s_dt < mn) or (mx and e_dt > mx):
                raise RuntimeError(f"{pid} archive [{mn}..{mx}] does NOT fully cover {season} [{s_dt}..{e_dt}]! Aborting.")

    # Step 2: Execute exact non-overlapping chunked retrieval
    chunk_logs: List[Dict[str, Any]] = []
    merged_by_season: Dict[str, List[Dict[str, Any]]] = {s: [] for s in SEASONS}
    outside_window_warnings: List[str] = []

    for season, info in plan["seasons"].items():
        for pid in PRODUCTS:
            pdir = raw_root / pid / season
            pdir.mkdir(parents=True, exist_ok=True)
            for w_idx, w in enumerate(info["windows"], 1):
                s_dt, e_dt, dr = w["start_date"], w["end_date"], w["day_range"]
                url = f"{BASE_URL}/area/csv/{key}/{pid}/{bbox_str}/{dr}/{s_dt}"
                status, text, _ = http_get_text(url, key)
                raw_name = f"{pid}_{season}_{s_dt}_d{dr}.csv"
                raw_p = pdir / raw_name
                raw_bytes = text.encode("utf-8")
                raw_p.write_bytes(raw_bytes)

                rows = list(csv.DictReader(io.StringIO(text))) if text.strip() else []
                bad_dates = [r.get("acq_date", "") for r in rows if r.get("acq_date") and not (s_dt <= r["acq_date"] <= e_dt)]
                if bad_dates:
                    outside_window_warnings.append(f"{raw_name}: {len(bad_dates)} rows outside [{s_dt}..{e_dt}] (sample={bad_dates[:3]})")

                for r in rows:
                    lon = float(r["longitude"]) if r.get("longitude") not in (None, "") else None
                    lat = float(r["latitude"]) if r.get("latitude") not in (None, "") else None
                    r_out = dict(r)
                    r_out["source_product"] = pid
                    r_out["season"] = season
                    r_out["in_core_bbox"] = bool(lon is not None and lat is not None and in_bbox(lon, lat, CORE_BBOX))
                    r_out["scientific_role"] = "active_fire_point_ONLY_not_burned_area_mask"
                    merged_by_season[season].append(r_out)

                chunk_logs.append({
                    "product": pid,
                    "season": season,
                    "window_index": w_idx,
                    "start_date": s_dt,
                    "end_date": e_dt,
                    "day_range": dr,
                    "endpoint_redacted": f"{BASE_URL}/area/csv/[REDACTED]/{pid}/{bbox_str}/{dr}/{s_dt}",
                    "http_status": status,
                    "raw_file": str(raw_p.relative_to(OUT_DIR)),
                    "rows_returned": len(rows),
                    "outside_window_rows": len(bad_dates),
                    "sha256": sha256_bytes(raw_bytes),
                })
                print(f"  [{season} | {pid}] {w_idx:02d}/{info['window_count']} {s_dt}..{e_dt} (d={dr}) -> {len(rows)} rows")
                time.sleep(args.sleep_sec)

    # Step 3: Deduplicate exact duplicates, write merged CSV & GeoJSON, and compute QA stats
    qa_summary: Dict[str, Any] = {
        "retrieved_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "products": PRODUCTS,
        "availability": {p: avail_map[p] for p in PRODUCTS},
        "total_api_calls_executed": 1 + len(chunk_logs),
        "outside_window_warnings": outside_window_warnings,
        "seasons": {},
        "scientific_caveat": "FIRMS VIIRS 375 m detections are active-fire thermal-anomaly points ONLY — NOT 20 m burned-area masks or ground truth.",
    }

    for season, rows in merged_by_season.items():
        # Exact dedup across (source_product, acq_date, acq_time, latitude, longitude, satellite, instrument, confidence, frp)
        seen = set()
        deduped = []
        dup_cnt = 0
        for r in rows:
            sig = (
                r.get("source_product"), r.get("acq_date"), r.get("acq_time"),
                r.get("latitude"), r.get("longitude"), r.get("satellite"),
                r.get("instrument"), r.get("confidence"), r.get("frp"),
            )
            if sig in seen:
                dup_cnt += 1
            else:
                seen.add(sig)
                deduped.append(r)

        deduped.sort(key=lambda r: (r.get("acq_date", ""), r.get("acq_time", ""), r.get("source_product", "")))
        merged_csv = OUT_DIR / f"firms_viirs_sp_{season[-4:]}_merged.csv"
        fieldnames = list(deduped[0].keys()) if deduped else ["source_product", "season", "latitude", "longitude", "acq_date", "acq_time", "in_core_bbox", "scientific_role"]
        with merged_csv.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=fieldnames)
            w.writeheader()
            w.writerows(deduped)

        feats = []
        for r in deduped:
            if r.get("longitude") not in (None, "") and r.get("latitude") not in (None, ""):
                feats.append({
                    "type": "Feature",
                    "properties": {k: v for k, v in r.items() if k not in ("longitude", "latitude")},
                    "geometry": {"type": "Point", "coordinates": [float(r["longitude"]), float(r["latitude"])]},
                })
        merged_gj = OUT_DIR / f"firms_viirs_sp_{season[-4:]}_merged.geojson"
        merged_gj.write_text(json.dumps({"type": "FeatureCollection", "features": feats}), encoding="utf-8")

        by_prod: Dict[str, int] = {}
        by_conf: Dict[str, int] = {}
        by_dn: Dict[str, int] = {}
        missing_vals: Dict[str, int] = {}
        dates_seen = sorted({r.get("acq_date", "") for r in deduped if r.get("acq_date")})
        in_core_cnt = sum(1 for r in deduped if r.get("in_core_bbox"))
        for r in deduped:
            by_prod[str(r.get("source_product"))] = by_prod.get(str(r.get("source_product")), 0) + 1
            by_conf[str(r.get("confidence", ""))] = by_conf.get(str(r.get("confidence", "")), 0) + 1
            by_dn[str(r.get("daynight", ""))] = by_dn.get(str(r.get("daynight", "")), 0) + 1
            for k in ("latitude", "longitude", "acq_date", "acq_time", "confidence", "frp"):
                if r.get(k) in (None, ""):
                    missing_vals[k] = missing_vals.get(k, 0) + 1

        qa_summary["seasons"][season] = {
            "raw_rows_total": len(rows),
            "exact_duplicates_removed": dup_cnt,
            "deduped_rows_total": len(deduped),
            "in_core_bbox_rows": in_core_cnt,
            "outside_core_in_full_tile_rows": len(deduped) - in_core_cnt,
            "by_product": by_prod,
            "by_confidence": by_conf,
            "by_daynight": by_dn,
            "missing_key_fields": missing_vals,
            "unique_acq_dates": len(dates_seen),
            "first_acq_date": dates_seen[0] if dates_seen else None,
            "last_acq_date": dates_seen[-1] if dates_seen else None,
            "merged_csv": {"name": merged_csv.name, "size_bytes": merged_csv.stat().st_size, "sha256": sha256_file(merged_csv)},
            "merged_geojson": {"name": merged_gj.name, "size_bytes": merged_gj.stat().st_size, "sha256": sha256_file(merged_gj)},
        }

    (OUT_DIR / "firms_retrieval_manifest.json").write_text(json.dumps({
        "plan": plan,
        "availability_csv_sha256": sha256_file(avail_path),
        "chunks": chunk_logs,
    }, indent=2), encoding="utf-8")
    (OUT_DIR / "firms_qa_summary.json").write_text(json.dumps(qa_summary, indent=2), encoding="utf-8")

    print("\nDONE! Saved firms_retrieval_manifest.json, firms_qa_summary.json, merged CSVs & GeoJSONs.")
    for s, info in qa_summary["seasons"].items():
        print(f"  {s}: {info['deduped_rows_total']} unique hotspots ({info['in_core_bbox_rows']} in core), dups removed={info['exact_duplicates_removed']}, dates={info['first_acq_date']}..{info['last_acq_date']} ({info['unique_acq_dates']} days)")
    if outside_window_warnings:
        print("WARNINGS (check API date semantics!):", outside_window_warnings[:5])


if __name__ == "__main__":
    main()
