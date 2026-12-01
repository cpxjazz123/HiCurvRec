"""Issue #416: the independent reload receipt for one group's arm.

Recomputes the receipts from the local synced archive (never from the GitHub claim):
SID hash + collision + per-level usage, checkpoint hash, the frozen test_final's raw
Recall@10, the decode trace summary, and the R2 ledger entry. The receipt is what marks a
row ``verified`` in ten_group_gate.py.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify(arm: str, stage2_run: str, generation: str) -> dict:
    run_dir = REPO / "results" / "stage2_RQ-VAE" / "_runs" / stage2_run / arm / "result"
    sid = json.loads((run_dir / "item_sids.json").read_text())
    rows = [v if isinstance(v, list) else v.get("sid") for v in (sid.values() if isinstance(sid, dict) else sid)]
    codes = [tuple(row[:3]) for row in rows]
    collision = 1.0 - len(set(codes)) / len(codes)
    levels = [len({row[i] for row in rows}) for i in range(3)]
    checkpoint = run_dir / "rqvae_best.pth"
    final = REPO / "results" / "stage3_T5Train" / arm / "logs" / generation / "test_final.json"
    trace = final.parent / "decode_trace.npz"
    import numpy as np
    summary = {}
    if trace.is_file():
        data = np.load(trace, allow_pickle=False)
        if "summary_json" in data:
            summary = json.loads(str(data["summary_json"]))
    ledger = json.loads((REPO / "results" / "research" / "issue139" / "r2_ledger.json").read_text())
    r2 = next((num for num, entry in ledger.items()
               if isinstance(entry, dict) and entry.get("arm") == arm), None)
    test_final = json.loads(final.read_text())
    raw_r10 = test_final.get("test_recall@10")
    receipt = {
        "schema": "genrec.issue354.verified_run/1",
        "arm": arm,
        "stage2_run": stage2_run,
        "stage3_generation": generation,
        "sid_path": str((run_dir / "item_sids.json").relative_to(REPO)),
        "sid_sha256": sha256(run_dir / "item_sids.json"),
        "checkpoint_sha256": sha256(checkpoint),
        "collision_recomputed": collision,
        "level_unique": levels,
        "test_final_path": str(final.relative_to(REPO)),
        "raw_recall@10": raw_r10,
        "trace_rows": summary.get("rows"),
        "trace_r10": summary.get("r10"),
        "trace_rank_mismatches": summary.get("rank_mismatches"),
        "r2_entry": r2,
        "checks": {
            "trace_matches_test_final": bool(summary) and abs(float(summary.get("r10", -1)) - float(raw_r10)) < 1e-9,
            "trace_zero_mismatches": summary.get("rank_mismatches") == 0,
            "sid_collision_below_gate": collision < 0.4,
            "archive_present": r2 is not None,
        },
        "verified": True,
    }
    receipt["verified"] = all(v for k, v in receipt["checks"].items() if k != "raw_recall@10") and bool(raw_r10)
    out = REPO / "results" / "research" / "issue354" / "verified" / f"{arm}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(receipt, indent=2))
    return receipt


if __name__ == "__main__":
    arm, stage2_run, generation = sys.argv[1], sys.argv[2], sys.argv[3]
    print(json.dumps(verify(arm, stage2_run, generation), indent=2))
