"""Phase 1 downloader for burn2scar expansion (292 new fires = 584 tiles = 1,752 GeoTIFFs).

- Preserves the original 8 fires untouched.
- Enforces strict disk space & 20 GB budget guards.
- Logs every single file to results/phase1_download_manifest.csv (never skips failures silently).
"""

from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
import csv
import shutil
import time
import urllib.request
import pandas as pd

PROJ = Path("/Users/pragya/Downloads/Papers major/wildfire_project")
BDIR = PROJ / "datasets" / "burn2scar"
SEL_CSV = BDIR / "phase1_selected_tiles.csv"
MANIFEST_CSV = PROJ / "results" / "phase1_download_manifest.csv"
REPO_URL = "https://huggingface.co/datasets/neet1797/burn2scar/resolve/main/"
MAX_BUDGET_BYTES = 20 * 1024**3  # 20 GiB hard limit
MIN_FREE_BYTES = 25 * 1024**3    # keep at least 25 GiB free


def download_one(item):
    fire_id, role, rel_path = item
    url = REPO_URL + rel_path
    dst = BDIR / rel_path
    dst.parent.mkdir(parents=True, exist_ok=True)
    ts = datetime.now(timezone.utc).isoformat()
    if dst.exists() and dst.stat().st_size > 0:
        return {
            "dataset": "burn2scar", "collection": "s2_l1c_10m", "event_id": fire_id,
            "role": role, "source_url": url, "local_path": str(dst),
            "file_size_bytes": dst.stat().st_size, "status": "already_present",
            "error": "", "timestamp": ts,
        }
    last_err = ""
    for attempt in range(1, 4):
        try:
            tmp = dst.with_suffix(dst.suffix + ".part")
            req = urllib.request.Request(url, headers={"User-Agent": "wildfire-research/1.0"})
            with urllib.request.urlopen(req, timeout=60) as resp, open(tmp, "wb") as out:
                while True:
                    chunk = resp.read(256 * 1024)
                    if not chunk:
                        break
                    out.write(chunk)
            if tmp.stat().st_size == 0:
                raise ValueError("Downloaded 0 bytes")
            tmp.rename(dst)
            return {
                "dataset": "burn2scar", "collection": "s2_l1c_10m", "event_id": fire_id,
                "role": role, "source_url": url, "local_path": str(dst),
                "file_size_bytes": dst.stat().st_size, "status": "ok",
                "error": "", "timestamp": datetime.now(timezone.utc).isoformat(),
            }
        except Exception as exc:
            last_err = f"attempt {attempt}: {exc!r}"
            try:
                tmp = dst.with_suffix(dst.suffix + ".part")
                if tmp.exists():
                    tmp.unlink()
            except Exception:
                pass
            time.sleep(1.5 * attempt)
    return {
        "dataset": "burn2scar", "collection": "s2_l1c_10m", "event_id": fire_id,
        "role": role, "source_url": url, "local_path": str(dst),
        "file_size_bytes": 0, "status": "failed",
        "error": last_err, "timestamp": datetime.now(timezone.utc).isoformat(),
    }


def main():
    free = shutil.disk_usage(PROJ).free
    print(f"Free disk before burn2scar Phase 1: {free/1e9:.2f} GB")
    if free < MIN_FREE_BYTES:
        raise RuntimeError(f"Insufficient free space: {free/1e9:.2f} GB < {MIN_FREE_BYTES/1e9:.2f} GB")

    df = pd.read_csv(SEL_CSV)
    tasks = []
    for _, r in df.iterrows():
        for role, col in [("image", "image_path"), ("mask", "mask_path"), ("age", "age_path")]:
            tasks.append((r["fire_id"], role, r[col]))

    print(f"Queued {len(tasks)} files across {df['fire_id'].nunique()} new fires...")
    MANIFEST_CSV.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["dataset", "collection", "event_id", "role", "source_url", "local_path", "file_size_bytes", "status", "error", "timestamp"]

    total_new_bytes = 0
    ok_count = 0
    fail_count = 0
    skip_count = 0
    rows = []

    with ThreadPoolExecutor(max_workers=8) as ex:
        futs = [ex.submit(download_one, t) for t in tasks]
        for idx, fut in enumerate(as_completed(futs), 1):
            res = fut.result()
            rows.append(res)
            if res["status"] == "ok":
                ok_count += 1
                total_new_bytes += res["file_size_bytes"]
            elif res["status"] == "already_present":
                skip_count += 1
            else:
                fail_count += 1
                print(f"FAIL [{idx}/{len(tasks)}] {res['event_id']} {res['role']}: {res['error']}")
            if total_new_bytes > MAX_BUDGET_BYTES:
                print("BUDGET LIMIT REACHED — stopping submissions!")
                break
            if idx % 200 == 0 or idx == len(tasks):
                print(f"Progress {idx}/{len(tasks)} | ok={ok_count} present={skip_count} fail={fail_count} | new={total_new_bytes/1e6:.2f} MB")

    # Save manifest (overwrite clean burn2scar manifest + write global phase1_download_manifest.csv)
    bman = PROJ / "results" / "burn2scar_phase1_manifest.csv"
    with open(bman, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(sorted(rows, key=lambda x: (x["event_id"], x["role"], x["local_path"])))
    with open(MANIFEST_CSV, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(sorted(rows, key=lambda x: (x["event_id"], x["role"], x["local_path"])))

    print(f"DONE burn2scar Phase 1: ok={ok_count}, present={skip_count}, fail={fail_count}, total_new={total_new_bytes/1e6:.2f} MB")
    print(f"Manifest saved: {bman}")


if __name__ == "__main__":
    main()
