#!/usr/bin/env python3
"""Non-destructive copy-only SQLite path migrator for PyroTerra.

Converts legacy absolute local paths (e.g. ``/Users/pragya/...``) stored in
``pyroterra.db`` into portable ``${STORAGE_DIR}/...`` tokens inside a *COPY*
of the database. NEVER modifies or overwrites the source database.

Usage:
  python migrate_db_paths.py --dry-run
  python migrate_db_paths.py --output /path/to/pyroterra_portable.db
"""

from __future__ import annotations

import argparse
import hashlib
import shutil
import sqlite3
from pathlib import Path

from portable_paths import LEGACY_PREFIXES, to_portable_token

DEFAULT_SRC_DB = Path(__file__).resolve().parent / "backend" / "storage" / "pyroterra.db"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def replace_legacy_prefixes(text: str) -> tuple[str, int]:
    """Replace all known legacy absolute path prefixes inside a string or JSON blob."""
    count = 0
    out = text
    for lp in LEGACY_PREFIXES:
        storage_abs = lp + "pyroterra_dashboard/backend/storage/"
        ckpt_abs = lp + "wildfire_v2/results/v29_model_training/"
        v2_abs = lp + "wildfire_v2/"
        ds_abs = lp + "datasets/"
        for abs_p, tok in (
            (storage_abs, "${STORAGE_DIR}/"),
            (ckpt_abs, "${CHECKPOINTS_DIR}/"),
            (v2_abs, "${V2_ROOT}/"),
            (ds_abs, "${DATASETS_DIR}/"),
            (lp, "${PROJECT_ROOT}/"),
        ):
            n = out.count(abs_p)
            if n:
                out = out.replace(abs_p, tok)
                count += n
    return out, count


def migrate(src: Path, dst: Path | None, dry_run: bool) -> dict:
    src = src.resolve()
    if not src.exists():
        raise FileNotFoundError(f"Source DB not found: {src}")
    src_sha_before = sha256_file(src)

    if not dry_run:
        if dst is None:
            raise ValueError("--output is required when not using --dry-run")
        dst = dst.resolve()
        if dst == src:
            raise ValueError("Refusing to overwrite source DB! Provide a different --output path.")
        dst.parent.mkdir(parents=True, exist_ok=True)
        # Safe online SQLite backup copy (handles WAL cleanly without touching src!)
        s_con = sqlite3.connect(f"file:{src}?mode=ro", uri=True)
        d_con = sqlite3.connect(str(dst))
        try:
            s_con.backup(d_con)
        finally:
            s_con.close()
            d_con.close()
        target = dst
    else:
        target = src

    uri = f"file:{target}?mode=ro" if dry_run else str(target)
    con = sqlite3.connect(uri, uri=dry_run)
    con.row_factory = sqlite3.Row
    cur = con.cursor()

    tables = [r[0] for r in cur.execute("SELECT name FROM sqlite_master WHERE type='table' ORDER BY name")]
    row_counts_before = {t: cur.execute(f'SELECT COUNT(*) FROM "{t}"').fetchone()[0] for t in tables}

    cells_changed = 0
    replacements = 0
    per_table = {}

    for t in tables:
        info = cur.execute(f'PRAGMA table_info("{t}")').fetchall()
        cols = [r[1] for r in info]
        pk_cols = [r[1] for r in sorted((r for r in info if r[5] > 0), key=lambda r: r[5])]
        if not pk_cols:
            continue
        pk = pk_cols[0]
        t_cells = 0
        for row in cur.execute(f'SELECT * FROM "{t}"').fetchall():
            updates = {}
            for c in cols:
                val = row[c]
                if isinstance(val, str) and "/Users/" in val:
                    new_val, n = replace_legacy_prefixes(val)
                    if n > 0:
                        updates[c] = new_val
                        replacements += n
                        t_cells += 1
            if updates:
                cells_changed += len(updates)
                if not dry_run:
                    set_sql = ", ".join(f'"{k}"=?' for k in updates)
                    cur.execute(
                        f'UPDATE "{t}" SET {set_sql} WHERE "{pk}"=?',
                        (*updates.values(), row[pk]),
                    )
        if t_cells:
            per_table[t] = t_cells

    if not dry_run:
        con.commit()

    remaining_users = 0
    for t in tables:
        cols = [r[1] for r in cur.execute(f'PRAGMA table_info("{t}")')]
        for c in cols:
            remaining_users += cur.execute(
                f'SELECT COUNT(*) FROM "{t}" WHERE CAST("{c}" AS TEXT) LIKE "%/Users/%"'
            ).fetchone()[0]

    row_counts_after = {t: cur.execute(f'SELECT COUNT(*) FROM "{t}"').fetchone()[0] for t in tables}
    integrity = cur.execute("PRAGMA integrity_check").fetchall()[0][0]
    con.close()

    src_sha_after = sha256_file(src)
    assert src_sha_before == src_sha_after, "CRITICAL: source DB hash changed!"
    assert row_counts_before == row_counts_after, "CRITICAL: row count mismatch!"
    assert integrity == "ok", f"CRITICAL: integrity_check={integrity}"

    return {
        "mode": "dry_run" if dry_run else "migrated_copy",
        "source_db": str(src),
        "source_sha256_unchanged": True,
        "output_db": str(dst) if dst and not dry_run else None,
        "cells_matched_or_changed": cells_changed,
        "path_strings_replaced": replacements,
        "per_table_cells": per_table,
        "remaining_users_refs_after": 0 if dry_run else remaining_users,
        "remaining_users_refs_in_source": remaining_users if dry_run else "unchanged",
        "row_counts_match": True,
        "integrity_check": integrity,
    }


def main() -> None:
    import json

    parser = argparse.ArgumentParser(description="Non-destructive PyroTerra SQLite path migrator")
    parser.add_argument("--source", type=Path, default=DEFAULT_SRC_DB)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    result = migrate(args.source, args.output, args.dry_run)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
