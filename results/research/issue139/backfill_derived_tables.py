"""Issue #469: append only derivable columns to existing decode-trace tables.

No npz, predictions or test_final.json is modified.  Competition fields
(gap/sib) are not reconstructed; only target codes and beam slots, which already
exist in the npz, are added.
"""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[3]
BASE_COLUMNS = (
    "global_row", "hit", "item_rank", "L1_rank", "L2_rank", "L3_rank",
    "L1_survived", "L2_survived", "L3_survived", "sid_in_final", "sid_final_rank",
)
APPEND_COLUMNS = (
    "target_L1_code", "target_L2_code", "target_L3_code",
    "L1_beam", "L2_beam", "L3_beam",
)


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def codes(target_item: int, item_sids: dict) -> tuple[int, int, int]:
    row = item_sids.get(str(int(target_item)))
    if row is None or len(row) < 3:
        return (-1, -1, -1)
    return (int(row[0]), int(row[1]), int(row[2]))


def backfill(table: Path) -> None:
    npz_path = table.with_name("decode_trace.npz")
    final_path = table.with_name("test_final.json")
    if not npz_path.is_file() or not final_path.is_file():
        raise SystemExit(f"missing npz/test_final next to {table}")
    final = json.loads(final_path.read_text())
    item_sids = json.loads(Path(final["sid_path"]).read_text())
    with np.load(npz_path, allow_pickle=False) as data:
        arrays = {key: data[key] for key in data.files}
    with table.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        header = list(reader.fieldnames or [])
        rows = list(reader)
    if header[:len(BASE_COLUMNS)] != list(BASE_COLUMNS):
        raise SystemExit(f"unexpected legacy header: {header}")
    already = all(column in header for column in APPEND_COLUMNS)
    if len(rows) != len(arrays["global_row"]):
        raise SystemExit(f"row count disagrees with npz: {table}")
    if not np.array_equal(np.asarray([int(r["global_row"]) for r in rows], dtype=np.int64),
                          np.asarray(arrays["global_row"], dtype=np.int64)):
        raise SystemExit(f"global_row order disagrees with npz: {table}")
    out_header = header if already else header + list(APPEND_COLUMNS)
    if not already:
        with table.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(out_header)
            for index, row in enumerate(rows):
                t1, t2, t3 = codes(int(arrays["target_item"][index]), item_sids)
                writer.writerow([row[column] for column in header] + [
                    t1, t2, t3,
                    int(arrays["L1_beam"][index]), int(arrays["L2_beam"][index]),
                    int(arrays["L3_beam"][index]),
                ])
    checkpoint = Path(final.get("best_checkpoint", ""))
    meta = {
        "schema": "genrec.decode_trace_table/1",
        "columns": out_header,
        "rows": len(rows),
        "npz_sha256": sha(npz_path),
        "checkpoint_sha256": sha(checkpoint) if checkpoint.is_file() else "",
        "sid_sha256": final.get("sid_sha256", ""),
        "score_scale": 1000,
        "score_convention": None,
        "has_competition_fields": False,
        "backfilled_columns": list(APPEND_COLUMNS),
        "source_npz": str(npz_path),
    }
    table.with_name("decode_trace_table.meta.json").write_text(
        json.dumps(meta, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(f"OK {table} rows={len(rows)} cols={len(out_header)}")


def main() -> None:
    tables = sorted(REPO.glob("results/stage3_T5Train/*/logs/*/*/decode_trace_table.csv"))
    for table in tables:
        backfill(table)


if __name__ == "__main__":
    main()
