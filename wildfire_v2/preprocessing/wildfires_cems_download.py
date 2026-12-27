"""Resumable SHA-256-verified downloader & extractor for links-ads/wildfires-cems.

Downloads split tar.gz.part archives from Hugging Face, verifies every part's
exact byte size and LFS SHA-256 checksum, then extracts geospatial rasters and
metadata JSONs (skipping redundant PNG quicklooks to keep disk usage clean)
while preserving the exact original internal directory structure.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tarfile
import time
from pathlib import Path
from typing import Any

import requests

REPO_ID = "links-ads/wildfires-cems"
BASE_URL = f"https://huggingface.co/datasets/{REPO_ID}/resolve/main"
MIN_FREE_GIB = 20.0
CHUNK_BYTES = 8 * 1024 * 1024


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(CHUNK_BYTES), b""):
            h.update(chunk)
    return h.hexdigest()


def load_hf_manifest(cache_path: Path) -> list[dict[str, Any]]:
    data = json.loads(cache_path.read_text())
    out = []
    for sib in data.get("siblings", []):
        rf = sib["rfilename"]
        if not rf.startswith("data/") or not rf.endswith(".gz.part"):
            continue
        split = rf.split("/")[1]
        lfs = sib.get("lfs", {})
        out.append(
            {
                "split": split,
                "rfilename": rf,
                "url": f"{BASE_URL}/{rf}",
                "expected_bytes": int(lfs.get("size", sib.get("size", 0))),
                "expected_sha256": lfs.get("sha256", ""),
            }
        )
    out.sort(key=lambda r: (r["split"], r["rfilename"]))
    return out


def download_part(item: dict[str, Any], dest: Path, max_retries: int = 4) -> dict[str, Any]:
    dest.parent.mkdir(parents=True, exist_ok=True)
    expected_bytes = item["expected_bytes"]
    expected_sha = item["expected_sha256"]
    t0 = time.time()

    if dest.exists() and dest.stat().st_size == expected_bytes:
        actual_sha = sha256_file(dest)
        if not expected_sha or actual_sha == expected_sha:
            return {
                **item,
                "local_path": str(dest),
                "actual_bytes": expected_bytes,
                "actual_sha256": actual_sha,
                "sha256_ok": True,
                "status": "ALREADY_VERIFIED",
                "elapsed_sec": round(time.time() - t0, 2),
            }
        print(f"  [WARN] Checksum mismatch on {dest.name}, re-downloading...", flush=True)
        dest.unlink()

    part_path = dest.with_suffix(dest.suffix + ".downloading")
    for attempt in range(1, max_retries + 1):
        try:
            existing = part_path.stat().st_size if part_path.exists() else 0
            if existing > expected_bytes:
                part_path.unlink()
                existing = 0
            headers = {"Range": f"bytes={existing}-"} if existing > 0 else {}
            with requests.get(item["url"], headers=headers, stream=True, timeout=60, allow_redirects=True) as resp:
                if resp.status_code == 200 and existing > 0:
                    existing = 0
                    mode = "wb"
                elif resp.status_code == 206:
                    mode = "ab"
                elif resp.status_code == 200:
                    mode = "wb"
                else:
                    raise RuntimeError(f"HTTP {resp.status_code} for {item['rfilename']}")

                with part_path.open(mode) as f:
                    for chunk in resp.iter_content(chunk_size=CHUNK_BYTES):
                        if chunk:
                            f.write(chunk)

            actual_bytes = part_path.stat().st_size
            if actual_bytes != expected_bytes:
                raise RuntimeError(f"Size mismatch: {actual_bytes} != {expected_bytes}")
            part_path.replace(dest)
            actual_sha = sha256_file(dest)
            if expected_sha and actual_sha != expected_sha:
                dest.unlink()
                raise RuntimeError(f"SHA-256 mismatch: {actual_sha} != {expected_sha}")
            elapsed = round(time.time() - t0, 2)
            mb_s = (actual_bytes / (1024**2)) / max(elapsed, 0.01)
            print(f"  [OK] {item['rfilename']} ({actual_bytes / 1024**2:.1f} MiB, {elapsed:.1f}s, {mb_s:.1f} MiB/s)", flush=True)
            return {
                **item,
                "local_path": str(dest),
                "actual_bytes": actual_bytes,
                "actual_sha256": actual_sha,
                "sha256_ok": True,
                "status": "DOWNLOADED_VERIFIED",
                "elapsed_sec": elapsed,
            }
        except Exception as exc:
            print(f"  [RETRY {attempt}/{max_retries}] {item['rfilename']}: {exc}", flush=True)
            if attempt == max_retries:
                raise
            time.sleep(2 * attempt)

    raise RuntimeError(f"Unreachable retry failure for {item['rfilename']}")


def extract_split(split: str, part_paths: list[Path], out_dir: Path, keep_png: bool = False) -> dict[str, Any]:
    """Stream-concatenate split .tar.gz.part files through `tar -xzf - -i`."""
    split_out = out_dir / split
    split_out.mkdir(parents=True, exist_ok=True)
    marker = split_out / ".extract_complete.json"
    if marker.exists():
        info = json.loads(marker.read_text())
        print(f"  [SKIP] {split} already extracted ({info['files_extracted']} files)", flush=True)
        return info

    t0 = time.time()
    cmd_tar = ["tar", "-xzf", "-", "-C", str(split_out)]
    if not keep_png:
        cmd_tar.extend(["--exclude", "*.png"])

    # Use concatenated stream via Python writer to handle arbitrary part lists cleanly
    proc = subprocess.Popen(cmd_tar, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    assert proc.stdin is not None
    try:
        for p in sorted(part_paths):
            with p.open("rb") as f:
                for chunk in iter(lambda: f.read(CHUNK_BYTES), b""):
                    proc.stdin.write(chunk)
        proc.stdin.close()
    except BrokenPipeError:
        pass
    out, err = proc.communicate()
    rc = proc.returncode
    if rc != 0:
        raise RuntimeError(
            f"Extraction failed for split={split} (rc={rc}): {err.decode(errors='replace')[:1000]}"
        )

    all_files = [p for p in split_out.rglob("*") if p.is_file() and p.name != ".extract_complete.json"]
    total_bytes = sum(p.stat().st_size for p in all_files)
    ext_counts: dict[str, int] = {}
    for p in all_files:
        ext = p.suffix.lower() or "<none>"
        ext_counts[ext] = ext_counts.get(ext, 0) + 1

    info = {
        "split": split,
        "files_extracted": len(all_files),
        "extracted_bytes": total_bytes,
        "extracted_gib": round(total_bytes / (1024**3), 4),
        "extension_counts": ext_counts,
        "elapsed_sec": round(time.time() - t0, 2),
        "keep_png": keep_png,
    }
    marker.write_text(json.dumps(info, indent=2))
    print(f"  [EXTRACTED] {split}: {len(all_files)} files, {info['extracted_gib']:.3f} GiB in {info['elapsed_sec']:.1f}s ({ext_counts})", flush=True)
    return info


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--hf-manifest", type=Path, required=True)
    parser.add_argument("--raw-dir", type=Path, required=True)
    parser.add_argument("--results-dir", type=Path, required=True)
    parser.add_argument("--splits", nargs="+", default=["val", "test", "train"])
    parser.add_argument("--keep-png", action="store_true")
    parser.add_argument("--skip-extract", action="store_true")
    args = parser.parse_args()

    free_gib = shutil.disk_usage(args.raw_dir).free / (1024**3)
    print(f"Free disk space: {free_gib:.2f} GiB (min required: {MIN_FREE_GIB:.1f} GiB)", flush=True)
    if free_gib < MIN_FREE_GIB:
        raise SystemExit(f"Insufficient disk space: {free_gib:.2f} GiB < {MIN_FREE_GIB:.1f} GiB")

    items = load_hf_manifest(args.hf_manifest)
    selected = [r for r in items if r["split"] in args.splits]
    total_gb = sum(r["expected_bytes"] for r in selected) / 1e9
    total_gib = sum(r["expected_bytes"] for r in selected) / (1024**3)
    print(f"Selected splits={args.splits}: {len(selected)} parts, {total_gb:.3f} GB ({total_gib:.3f} GiB)", flush=True)

    archives_dir = args.raw_dir / "archives"
    extracted_dir = args.raw_dir / "extracted"
    args.results_dir.mkdir(parents=True, exist_ok=True)

    manifest_rows: list[dict[str, Any]] = []
    for item in selected:
        dest = archives_dir / item["rfilename"].removeprefix("data/")
        row = download_part(item, dest)
        manifest_rows.append(row)

    manifest_csv = args.results_dir / "download_manifest.csv"
    fieldnames = list(manifest_rows[0].keys())
    with manifest_csv.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(manifest_rows)
    print(f"Wrote {manifest_csv} ({len(manifest_rows)} rows)", flush=True)

    if not args.skip_extract:
        extract_summary = []
        for split in args.splits:
            parts = [Path(r["local_path"]) for r in manifest_rows if r["split"] == split]
            if parts:
                extract_summary.append(extract_split(split, parts, extracted_dir, keep_png=args.keep_png))
        (args.results_dir / "extraction_summary.json").write_text(json.dumps(extract_summary, indent=2))
        print(f"Wrote {args.results_dir / 'extraction_summary.json'}", flush=True)


if __name__ == "__main__":
    main()
