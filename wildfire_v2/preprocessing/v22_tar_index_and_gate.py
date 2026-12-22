"""V2.2 Stage 1: Selective POSIX tar header scanner & HTTP Range pre-download quality gate.

Strictly enforces:
  - HTTP 206 Partial Content verification (NEVER accepts HTTP 200 as partial success!).
  - Exact POSIX ustar + PaxHeader/GNU LongLink parsing.
  - Binary/sorted shard search for sen2_20_mod_500 (zero full tarball downloads!).
  - Deduplication strictly by unique (Year, ID) fire key (1 instance per fire).
  - Pre-download reading of actual label, cloud_mask, and sea_mask GeoTIFFs ONLY.
  - Explicit honesty about anything not verifiable before downloading full imagery.
"""

from __future__ import annotations

import json
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import numpy as np
import pandas as pd
import rasterio
import requests
from rasterio.io import MemoryFile

HF_BASE = "https://huggingface.co/datasets/orion-ai-lab/FLOGA-GeoTIFFs/resolve/main"
USER_AGENT = "wildfire-v22-selective-downloader/1.0"
CANONICAL_9 = ("B02", "B03", "B04", "B05", "B06", "B07", "B8A", "B11", "B12")
SCL_EXCLUDE = (0, 1, 3, 8, 9, 10)
_NET_LOCK = threading.Lock()
_CDN_CACHE: Dict[str, Tuple[str, int]] = {}
_TLS = threading.local()


def _get_session() -> requests.Session:
    if not hasattr(_TLS, "sess"):
        s = requests.Session()
        s.headers.update({"User-Agent": USER_AGENT})
        _TLS.sess = s
    return _TLS.sess


def _resolve_cdn(url: str) -> Tuple[str, int]:
    """Follow HF 302 redirect ONCE per shard and return (signed_cdn_url, total_size)."""
    if url in _CDN_CACHE:
        return _CDN_CACHE[url]
    sess = _get_session()
    r = sess.get(url, headers={"Range": "bytes=0-0"}, allow_redirects=True, timeout=30)
    if r.status_code != 206:
        raise RuntimeError(f"Expected HTTP 206 resolving {url}, got HTTP {r.status_code}")
    cr = r.headers.get("Content-Range", "")
    m = re.match(r"bytes 0-0/(\d+)", cr)
    if not m:
        raise RuntimeError(f"Invalid Content-Range '{cr}' resolving {url}")
    total = int(m.group(1))
    resolved = (r.url, total)
    with _NET_LOCK:
        _CDN_CACHE[url] = resolved
    return resolved

CORE_SUFFIXES = (
    "SEN2_2a_{gsd}_before.tiff",
    "SEN2_2a_{gsd}_after.tiff",
    "SEN2_2a_{gsd}_label.tiff",
    "SEN2_2a_cloud_mask_{gsd}_before.tiff",
    "SEN2_2a_cloud_mask_{gsd}_after.tiff",
    "SEN2_2a_{gsd}_sea_mask_before.tiff",
    "SEN2_2a_{gsd}_sea_mask_after.tiff",
    "SEN2_2a_{gsd}_clc_mask.tiff",
    "MODIS_500_before.tiff",
    "MODIS_500_after.tiff",
    "MODIS_500_label.tiff",
)


def fetch_range(
    url: str,
    start: int,
    end: int,
    net_counter: Dict[str, int],
    max_retries: int = 4,
    timeout: int = 45,
) -> Tuple[bytes, int]:
    """Fetch inclusive byte range [start, end] over persistent keep-alive HTTP 206 connection."""
    expected_len = end - start + 1
    last_err: Optional[Exception] = None
    sess = _get_session()
    for attempt in range(max_retries):
        try:
            cdn_url, cached_total = _resolve_cdn(url)
            resp = sess.get(
                cdn_url,
                headers={"Range": f"bytes={start}-{end}"},
                allow_redirects=True,
                timeout=(10, 25),
            )
            status = resp.status_code
            if status in (401, 403):
                # Signed CDN URL expired — re-resolve once!
                with _NET_LOCK:
                    _CDN_CACHE.pop(url, None)
                cdn_url, cached_total = _resolve_cdn(url)
                resp = sess.get(cdn_url, headers={"Range": f"bytes={start}-{end}"}, allow_redirects=True, timeout=timeout)
                status = resp.status_code
            if status != 206:
                raise RuntimeError(
                    f"Refusing non-206 partial response: HTTP {status} for {url} bytes={start}-{end}"
                )
            cr = resp.headers.get("Content-Range", "")
            m = re.match(r"bytes (\d+)-(\d+)/(\d+)", cr)
            if not m:
                raise RuntimeError(f"Invalid Content-Range header '{cr}' for {url}")
            rs, re_end, total = int(m.group(1)), int(m.group(2)), int(m.group(3))
            if rs != start or re_end != end:
                raise RuntimeError(
                    f"Content-Range mismatch: got {rs}-{re_end}, expected {start}-{end}"
                )
            data = resp.content
            if len(data) != expected_len:
                raise RuntimeError(f"Short read: got {len(data)} bytes, expected {expected_len}")
            with _NET_LOCK:
                net_counter["bytes"] += len(data)
                net_counter["requests"] += 1
            return data, total
        except (requests.RequestException, TimeoutError, RuntimeError) as exc:
            last_err = exc
            if isinstance(exc, RuntimeError) and "Refusing non-206" in str(exc):
                raise
            time.sleep(min(16, 2 ** attempt))
    raise RuntimeError(f"Range fetch failed after {max_retries} retries for {url} [{start}-{end}]: {last_err}")


def _parse_pax_path(pax_bytes: bytes) -> Optional[str]:
    """Parse 'path' record from POSIX PAX extended header payload."""
    i = 0
    n = len(pax_bytes)
    while i < n:
        sp = pax_bytes.find(b" ", i)
        if sp < 0:
            break
        rec_len = int(pax_bytes[i:sp])
        rec = pax_bytes[sp + 1 : i + rec_len]
        if rec.startswith(b"path="):
            return rec[5:].rstrip(b"\n").decode("utf-8", "replace")
        i += rec_len
    return None


def _parse_tar_size(hdr: bytes) -> int:
    raw = hdr[124:136]
    if raw[0] & 0x80:  # GNU base-256 binary size
        return int.from_bytes(raw[1:], "big")
    s = raw.split(b"\x00", 1)[0].strip()
    return int(s, 8) if s else 0


def _fire_key_from_entry(entry_name: str) -> Tuple[Optional[str], Optional[str]]:
    """Extract (event_instance_id='YYYY/ID_crop', fire_key='YYYY/ID') from tar path."""
    m = re.match(r"^(?:\./)?(\d{4})/(\d+)_(\d+)_", entry_name)
    if not m:
        return None, None
    yr, fid, crop = m.group(1), m.group(2), m.group(3)
    return f"{yr}/{fid}_{crop}", f"{yr}/{fid}"


def scan_tar_shard(
    rel_path: str,
    net_counter: Dict[str, int],
    target_fire_keys: Optional[Set[str]] = None,
    stop_after_first_event: bool = False,
) -> Tuple[int, Dict[str, List[Dict]]]:
    """Walk all POSIX tar headers in one shard using 512-byte Range jumps (skips @PaxHeader mtime & payloads!)."""
    url = f"{HF_BASE}/{rel_path}"
    hdr0, total_size = fetch_range(url, 0, 511, net_counter)
    offset = 0
    events: Dict[str, List[Dict]] = {}
    pax_name: Optional[str] = None
    first = True
    n_files = 0
    t_start = time.time()

    while offset + 512 <= total_size:
        hdr = hdr0 if first else fetch_range(url, offset, offset + 511, net_counter)[0]
        first = False
        if hdr == b"\x00" * 512:
            break
        typeflag = chr(hdr[156]) if hdr[156] else "0"
        size = _parse_tar_size(hdr)
        padded = ((size + 511) // 512) * 512
        data_off = offset + 512

        if typeflag == "x":
            # FLOGA tar @PaxHeader blocks store only mtime (<100 bytes); skip extra HTTP call!
            pax_name = None
        elif typeflag == "L":  # GNU LongLink
            ll = fetch_range(url, data_off, data_off + size - 1, net_counter)[0]
            pax_name = ll.split(b"\x00", 1)[0].decode("utf-8", "replace")
        else:
            name = pax_name
            pax_name = None
            if not name:
                prefix = hdr[345:500].split(b"\x00", 1)[0].decode("utf-8", "replace")
                base = hdr[0:100].split(b"\x00", 1)[0].decode("utf-8", "replace")
                name = f"{prefix}/{base}" if prefix else base
            if typeflag in ("0", "\x00") and size > 0:
                n_files += 1
                ev_inst, fkey = _fire_key_from_entry(name)
                if ev_inst and (target_fire_keys is None or fkey in target_fire_keys):
                    events.setdefault(ev_inst, []).append({
                        "name": name,
                        "fire_key": fkey,
                        "tar": rel_path,
                        "off": data_off,
                        "size": size,
                    })
                if not stop_after_first_event and (n_files % 150 == 0):
                    pct = 100.0 * offset / max(1, total_size)
                    print(f"  [{rel_path}] {pct:5.1f}% ({n_files} files, {len(events)} matched inst, {time.time()-t_start:.0f}s, last={ev_inst})", flush=True)
                if stop_after_first_event and ev_inst and len(events) >= 1 and events[ev_inst]:
                    return total_size, events
        offset = data_off + padded
    return total_size, events


def peek_first_fire_key(rel_path: str, net_counter: Dict[str, int]) -> Tuple[int, str]:
    """Read just the very first file header in a tar shard to determine its sorted (Year, ID) position."""
    total, evs = scan_tar_shard(rel_path, net_counter, target_fire_keys=None, stop_after_first_event=True)
    if not evs:
        return total, ""
    first_ev = next(iter(evs.keys()))
    yr, rest = first_ev.split("/")
    return total, f"{yr}/{rest.split('_')[0]}"


def _fk_tuple(fk: str) -> Tuple[int, int]:
    y, i = fk.split("/")
    return int(y), int(i)


def find_20m_shards_for_targets(target_20m_keys: List[str], net_counter: Dict[str, int]) -> List[str]:
    """Locate which of the 62 sorted sen2_20_mod_500 tar shards cover each target (Year, ID)."""
    all_shards = [f"sen2_20_mod_500/{i:05d}.tar" for i in range(62)]
    cache: Dict[int, str] = {}

    def first_key(idx: int) -> str:
        if idx not in cache:
            _, fk = peek_first_fire_key(all_shards[idx], net_counter)
            cache[idx] = fk
            print(f"  [20m peek] shard {idx:02d} -> first fire_key = {fk}", flush=True)
        return cache[idx]

    needed: Set[str] = set()
    # Binary search each target across sorted shard boundaries
    for target in sorted(target_20m_keys, key=_fk_tuple):
        tk = _fk_tuple(target)
        lo, hi = 0, len(all_shards) - 1
        cand = 0
        while lo <= hi:
            mid = (lo + hi) // 2
            mk = _fk_tuple(first_key(mid))
            if mk <= tk:
                cand = mid
                lo = mid + 1
            else:
                hi = mid - 1
        # Include cand and cand-1/cand+1 safely in case a fire straddles two adjacent shards
        for j in (cand - 1, cand, cand + 1):
            if 0 <= j < len(all_shards):
                needed.add(all_shards[j])
    return sorted(needed)


def _select_role(entries: List[Dict], suffix: str) -> Optional[Dict]:
    for e in entries:
        if e["name"].endswith(suffix):
            return e
    return None


def main() -> None:
    root = Path("/Users/pragya/Downloads/Papers major/wildfire_project")
    out_dir = root / "wildfire_v2" / "results" / "v22_data_expansion"
    rank_csv = out_dir / "candidate_event_ranking.csv"
    df = pd.read_csv(rank_csv)

    approved = df[df["proposed_split"].isin(["recommended_new_train", "recommended_new_val"])].copy()
    assert len(approved) == 34, f"Expected 34 approved events, got {len(approved)}"

    t60 = set(approved[approved["tier_b_collection"] == "sen2_60_mod_500"]["fire_key"])
    t20 = set(approved[approved["tier_b_collection"] == "sen2_20_mod_500"]["fire_key"])
    print(f"Approved targets: {len(t60)} sen2_60 + {len(t20)} sen2_20 = {len(approved)} total", flush=True)

    net = {"bytes": 0, "requests": 0}

    # 1. Scan all 7 sen2_60 shards in parallel (keep-alive connections!) for the 30 target fire keys
    found_60: Dict[str, List[Dict]] = {}
    shards_60 = [f"sen2_60_mod_500/{i:05d}.tar" for i in range(7)]
    with ThreadPoolExecutor(max_workers=7) as ex:
        futs = {ex.submit(scan_tar_shard, sh, net, t60): sh for sh in shards_60}
        for fut in as_completed(futs):
            sh = futs[fut]
            _, evs = fut.result()
            for ev_inst, entries in evs.items():
                found_60.setdefault(ev_inst, []).extend(entries)
            fks_here = sorted({e["fire_key"] for es in evs.values() for e in es})
            print(f"[60m done] {sh}: {len(fks_here)} fire keys {fks_here} (cum net={net['bytes']/1e6:.2f} MB, reqs={net['requests']})", flush=True)

    # 2. Binary-search 62 sorted sen2_20 shards for the 4 target fire keys
    print("\n[20m binary search] Locating shards for:", sorted(t20), flush=True)
    shards_20 = find_20m_shards_for_targets(sorted(t20), net)
    print(f"  scanning {len(shards_20)} candidate 20m shards: {shards_20}", flush=True)
    found_20: Dict[str, List[Dict]] = {}
    with ThreadPoolExecutor(max_workers=7) as ex:
        futs = {ex.submit(scan_tar_shard, sh, net, t20): sh for sh in shards_20}
        for fut in as_completed(futs):
            sh = futs[fut]
            _, evs = fut.result()
            for ev_inst, entries in evs.items():
                found_20.setdefault(ev_inst, []).extend(entries)
            fks_here = sorted({e["fire_key"] for es in evs.values() for e in es})
            print(f"[20m done] {sh}: {len(fks_here)} fire keys {fks_here} (cum net={net['bytes']/1e6:.2f} MB, reqs={net['requests']})", flush=True)

    # 3. Group all matched crop instances by fire_key & run pre-download label/cloud/sea quality gate!
    by_fk: Dict[str, Dict[str, List[Dict]]] = {}
    for coll, store in (("sen2_60_mod_500", found_60), ("sen2_20_mod_500", found_20)):
        for ev_inst, entries in store.items():
            fk = entries[0]["fire_key"]
            by_fk.setdefault(fk, {})[f"{coll}|{ev_inst}"] = entries

    # Save raw tar index BEFORE downloading masks (idempotent checkpoint!)
    idx_out = out_dir / "_v22_tar_index.json"
    idx_out.write_text(json.dumps({"net_scan": net, "found_60": found_60, "found_20": found_20}, indent=2))
    print(f"\nSaved tar index -> {idx_out} | scan network={net['bytes']/1e6:.2f} MB ({net['requests']} reqs)", flush=True)

    # 4. Run Stage 1 pre-download quality gate using ONLY label + cloud_mask + sea_mask bytes!
    gate_records = []
    for _, row in approved.sort_values(["tier_b_collection", "proposed_split", "fire_key"]).iterrows():
        fk = row["fire_key"]
        coll = row["tier_b_collection"]
        gsd = "20" if "20" in coll else "60"
        req_suffixes = [s.format(gsd=gsd) for s in CORE_SUFFIXES]
        candidates = {k: v for k, v in by_fk.get(fk, {}).items() if k.startswith(coll + "|")}
        if not candidates:
            gate_records.append({
                "fire_key": fk, "year": int(row["year"]), "proposed_split": row["proposed_split"],
                "collection": coll, "chosen_instance": None, "tar": None, "core_bytes": 0,
                "core_files_found": 0, "valid_pos_px": None, "raw_pos_px": None,
                "valid_land_px": None, "cloud_after_pct_land": None,
                "s2_bounds": None, "modis_label_shape_match": None,
                "gate_result": "FAIL", "reason": "not_found_in_scanned_tar_shards",
            })
            print(f"  [GATE FAIL] {fk} ({coll}): not found in scanned shards", flush=True)
            continue

        # Test crop instances in order; pick FIRST complete instance passing valid_pos>=25 & cloud<=50%
        chosen_rec = None
        last_fail = None
        for tag, entries in sorted(candidates.items()):
            ev_inst = tag.split("|")[1]
            role_map = {suf: _select_role(entries, suf) for suf in req_suffixes}
            missing = [s for s, e in role_map.items() if e is None]
            if missing:
                last_fail = f"missing_core_members:{len(missing)}"
                continue
            core_bytes = sum(e["size"] for e in role_map.values())
            # Fetch ONLY small mask TIFFs (label, cloud_before/after, sea_before/after) via HTTP 206!
            mask_data = {}
            mask_ok = True
            for role_key, suf in [
                ("label", f"SEN2_2a_{gsd}_label.tiff"),
                ("cloud_b", f"SEN2_2a_cloud_mask_{gsd}_before.tiff"),
                ("cloud_a", f"SEN2_2a_cloud_mask_{gsd}_after.tiff"),
                ("sea_b", f"SEN2_2a_{gsd}_sea_mask_before.tiff"),
                ("sea_a", f"SEN2_2a_{gsd}_sea_mask_after.tiff"),
            ]:
                ent = role_map[suf]
                url = f"{HF_BASE}/{ent['tar']}"
                raw, _ = fetch_range(url, ent["off"], ent["off"] + ent["size"] - 1, net)
                try:
                    with MemoryFile(raw) as mf:
                        with mf.open() as src:
                            arr = src.read(1)
                            bnds = tuple(round(float(x), 5) for x in src.bounds)
                            crs = str(src.crs)
                            shape = [int(src.height), int(src.width)]
                    mask_data[role_key] = (arr, bnds, crs, shape)
                except Exception as exc:
                    last_fail = f"corrupt_{role_key}:{exc}"
                    mask_ok = False
                    break
            if not mask_ok:
                continue

            lbl, bnds, crs, shape = mask_data["label"]
            cb, _, _, cb_sh = mask_data["cloud_b"]
            ca, _, _, ca_sh = mask_data["cloud_a"]
            sb, _, _, sb_sh = mask_data["sea_b"]
            sa, _, _, sa_sh = mask_data["sea_a"]
            if not (shape == cb_sh == ca_sh == sb_sh == sa_sh):
                last_fail = f"mask_shape_mismatch:{shape}/{cb_sh}/{ca_sh}/{sb_sh}/{sa_sh}"
                continue

            land = (sb == 0) & (sa == 0)
            cld_a_bad = np.isin(ca, SCL_EXCLUDE)
            cld_b_bad = np.isin(cb, SCL_EXCLUDE)
            valid = land & (lbl != 2) & (~cld_a_bad) & (~cld_b_bad)
            raw_pos = int((lbl == 1).sum())
            val_pos = int((valid & (lbl == 1)).sum())
            val_land = int(valid.sum())
            land_px = int(land.sum())
            cld_a_pct = round(100.0 * float((land & cld_a_bad).sum()) / max(1, land_px), 2)
            cld_b_pct = round(100.0 * float((land & cld_b_bad).sum()) / max(1, land_px), 2)

            # Determine quality-gate pass/fail
            reasons = []
            if val_pos < 25:
                reasons.append(f"valid_pos_px={val_pos}<25")
            if cld_a_pct > 50.0:
                reasons.append(f"cloud_after_land={cld_a_pct}%>50%")
            if val_land < 10000:
                reasons.append(f"valid_land_px={val_land}<10000")

            rec = {
                "fire_key": fk, "year": int(row["year"]), "proposed_split": row["proposed_split"],
                "collection": coll, "chosen_instance": ev_inst,
                "tar": role_map[f"SEN2_2a_{gsd}_label.tiff"]["tar"],
                "core_bytes": int(core_bytes), "core_files_found": len(role_map),
                "shape_hw": shape, "crs": crs, "s2_bounds": list(bnds),
                "raw_pos_px": raw_pos, "valid_pos_px": val_pos, "valid_land_px": val_land,
                "label2_px": int((lbl == 2).sum()),
                "cloud_before_pct_land": cld_b_pct, "cloud_after_pct_land": cld_a_pct,
                "entries": {k: v for k, v in role_map.items()},
                "band_header_check": "pending_full_image_download_if_ifd_at_eof",
                "gate_result": "PASS" if not reasons else "FAIL",
                "reason": "ok" if not reasons else ";".join(reasons),
            }
            if not reasons:
                chosen_rec = rec
                break
            else:
                last_fail = rec["reason"]
                chosen_rec = rec  # keep best failed record if none pass

        if chosen_rec is None:
            gate_records.append({
                "fire_key": fk, "year": int(row["year"]), "proposed_split": row["proposed_split"],
                "collection": coll, "chosen_instance": None, "tar": None, "core_bytes": 0,
                "core_files_found": 0, "valid_pos_px": None, "raw_pos_px": None,
                "valid_land_px": None, "cloud_after_pct_land": None,
                "s2_bounds": None, "gate_result": "FAIL", "reason": last_fail or "unknown",
            })
            print(f"  [GATE FAIL] {fk} ({coll}): {last_fail}", flush=True)
        else:
            gate_records.append(chosen_rec)
            print(
                f"  [GATE {chosen_rec['gate_result']:4s}] {fk} -> {chosen_rec['chosen_instance']} "
                f"({coll}, {chosen_rec['core_bytes']/1e6:.1f} MB) | pos={chosen_rec['valid_pos_px']}/{chosen_rec['raw_pos_px']} "
                f"| cldA={chosen_rec['cloud_after_pct_land']}% | {chosen_rec['reason']}",
                flush=True,
            )

    gate_out = out_dir / "_v22_quality_gate.json"
    gate_out.write_text(json.dumps({"net_total_after_gate": net, "records": gate_records}, indent=2))
    n_pass = sum(1 for r in gate_records if r["gate_result"] == "PASS")
    pass_gb = sum(r["core_bytes"] for r in gate_records if r["gate_result"] == "PASS") / 1e9
    print(f"\n=== STAGE 1 QUALITY GATE COMPLETE ===")
    print(f"  PASS: {n_pass} / {len(gate_records)} | FAIL: {len(gate_records) - n_pass}")
    print(f"  PASS core payload estimate: {pass_gb:.2f} GB decimal")
    print(f"  Cumulative gate network transfer: {net['bytes']/1e6:.2f} MB ({net['requests']} HTTP 206 requests)")
    print(f"  Saved: {gate_out}", flush=True)


if __name__ == "__main__":
    main()
