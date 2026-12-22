"""Phase 1 selective HTTP Range extractor for FLOGA-GeoTIFFs (never downloads full .tar archives).

Supports both sen2_20_mod_500 and sen2_60_mod_500 collections.
- Atomic .part download + exact tar-member byte verification.
- Logs every file to results/floga_phase1_manifest.csv and appends to results/phase1_download_manifest.csv.
- Enforces strict combined 20 GB Phase 1 budget and minimum 25 GB free disk space.
"""

from datetime import datetime, timezone
from pathlib import Path
import csv
import json
import shutil
import sys
import time
import urllib.request

PROJ = Path("/Users/pragya/Downloads/Papers major/wildfire_project")
FDIR = PROJ / "datasets" / "floga"
BASE_URL = "https://huggingface.co/datasets/orion-ai-lab/FLOGA-GeoTIFFs/resolve/main/"
GLOBAL_MANIFEST = PROJ / "results" / "phase1_download_manifest.csv"
FLOGA_MANIFEST = PROJ / "results" / "floga_phase1_manifest.csv"
MAX_BUDGET_BYTES = 20 * 1024**3  # 20 GiB hard cap across ALL Phase 1 downloads
MIN_FREE_BYTES = 25 * 1024**3


def current_phase1_bytes():
    total = 0
    if GLOBAL_MANIFEST.exists():
        with open(GLOBAL_MANIFEST, newline="") as f:
            for r in csv.DictReader(f):
                if r.get("status") == "ok":
                    try:
                        total += int(r["file_size_bytes"])
                    except Exception:
                        pass
    return total


def append_manifest(path: Path, row: dict):
    fieldnames = ["dataset", "collection", "event_id", "role", "source_url", "local_path", "file_size_bytes", "status", "error", "timestamp"]
    exists = path.exists() and path.stat().st_size > 0
    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        if not exists:
            w.writeheader()
        w.writerow(row)


def download_range(url: str, off: int, size: int, dst: Path):
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() and dst.stat().st_size == size:
        return "already_present", ""
    tmp = dst.with_suffix(dst.suffix + ".part")
    last_err = ""
    for attempt in range(1, 4):
        try:
            req = urllib.request.Request(
                url,
                headers={
                    "Range": f"bytes={off}-{off + size - 1}",
                    "User-Agent": "wildfire-research/1.0",
                },
            )
            with urllib.request.urlopen(req, timeout=300) as resp, open(tmp, "wb") as out:
                written = 0
                while True:
                    chunk = resp.read(1024 * 1024)
                    if not chunk:
                        break
                    out.write(chunk)
                    written += len(chunk)
            if written != size:
                raise IOError(f"Short read: got {written}, expected {size}")
            tmp.rename(dst)
            return "ok", ""
        except Exception as exc:
            last_err = f"attempt {attempt}: {exc!r}"
            try:
                if tmp.exists():
                    tmp.unlink()
            except Exception:
                pass
            time.sleep(2.0 * attempt)
    return "failed", last_err


def run_batch(scan_json_path: Path, collection: str, event_specs: list[tuple[str, str]], skip_qc: bool = True):
    scans = json.loads(scan_json_path.read_text())
    used = current_phase1_bytes()
    print(f"[{collection}] Current Phase 1 bytes used: {used/1e9:.3f} GB / 20.000 GB")

    for tar_rel, ev_id in event_specs:
        items = scans.get(tar_rel, {}).get(ev_id, [])
        if not items:
            print(f"SKIP missing scan entry: {tar_rel} :: {ev_id}")
            continue
        selected = [x for x in items if not (skip_qc and "MODIS_QC" in x["role"])]
        ev_bytes = sum(x["size"] for x in selected)
        free = shutil.disk_usage(PROJ).free
        if free < MIN_FREE_BYTES or (free - ev_bytes) < MIN_FREE_BYTES:
            raise RuntimeError(f"Disk guard triggered! free={free/1e9:.2f} GB, need={ev_bytes/1e9:.2f} GB")
        if used + ev_bytes > MAX_BUDGET_BYTES:
            raise RuntimeError(f"20 GB budget guard triggered! used={used/1e9:.2f} GB + ev={ev_bytes/1e9:.2f} GB > 20 GB")

        ev_dir = FDIR / collection / f"event_{ev_id.replace('/', '_')}"
        print(f"\n>>> Extracting {collection} :: {ev_id} from {tar_rel} ({len(selected)} files, {ev_bytes/1e6:.1f} MB) | free={free/1e9:.2f} GB")
        url = BASE_URL + tar_rel
        for it in selected:
            dst = ev_dir / f"{ev_id.split('/')[1]}_{it['role']}"
            status, err = download_range(url, it["off"], it["size"], dst)
            ts = datetime.now(timezone.utc).isoformat()
            row = {
                "dataset": "floga",
                "collection": collection,
                "event_id": ev_id,
                "role": it["role"],
                "source_url": f"{url}#bytes={it['off']}-{it['off']+it['size']-1}",
                "local_path": str(dst),
                "file_size_bytes": dst.stat().st_size if dst.exists() else 0,
                "status": status,
                "error": err,
                "timestamp": ts,
            }
            append_manifest(FLOGA_MANIFEST, row)
            append_manifest(GLOBAL_MANIFEST, row)
            if status == "ok":
                used += row["file_size_bytes"]
            print(f"  {status:15s} {dst.name} ({it['size']/1e6:.2f} MB){(' ERR: ' + err) if err else ''}")
        print(f"<<< Finished {ev_id} | cumulative Phase 1 used: {used/1e9:.3f} GB")


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "20m":
        run_batch(
            PROJ / "results" / "floga_tar_scan_20m.json",
            "sen2_20_mod_500",
            [
                ("sen2_20_mod_500/00020.tar", "2019/662850_102"),
                ("sen2_20_mod_500/00040.tar", "2020/794018_404"),
                ("sen2_20_mod_500/00060.tar", "2021/887929_754"),
            ],
            skip_qc=True,
        )
    elif mode == "60m":
        specs = json.loads((PROJ / "results" / "floga_selected_60m.json").read_text())
        run_batch(
            PROJ / "results" / "floga_tar_scan_60m.json",
            "sen2_60_mod_500",
            [(x["tar"], x["ev"]) for x in specs],
            skip_qc=True,
        )
    else:
        raise ValueError(f"Unknown mode: {mode}")
