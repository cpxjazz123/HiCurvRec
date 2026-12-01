"""Issue #416: the ten-group completion gate.

Only all ten groups with mechanism verification, SID admission, frozen-Stage3 evidence and a
raw (unrounded) Recall@10 strictly above the baseline may mark the task completed. A single
group's success can never close the task. The verdict distinguishes ``reported`` (the GitHub
claim only) from ``verified`` (reloaded/recomputed from the local archive).
"""
from __future__ import annotations

import json
from pathlib import Path

BASELINE_R10 = 0.0845
COLLISION_GATE = 0.4

#: Fixed group ids; the arm whose evidence is authoritative for the group.
GROUPS = [
    {"id": "1-letter", "arm": "TIGER_2018_letter5_rq", "mechanism": "letter-eq4-clean"},
    {"id": "2-cost", "arm": "TIGER_2018_cost_rq", "mechanism": "cost-eq4-5"},
    {"id": "3-quasid", "arm": "TIGER_2018_quasid_rq", "mechanism": "quasid"},
    {"id": "4-hgrec", "arm": "TIGER_2018_hgrec2_rq", "mechanism": "hgrec-hyperbolic"},
    {"id": "5-guided", "arm": "TIGER_2018_guided_rq", "mechanism": "guided-category-buckets"},
    {"id": "6-drq", "arm": "TIGER_2018_drqk_rq", "mechanism": "drq-continuous-kmeans"},
    {"id": "7-r3", "arm": "TIGER_2018_r3_rq", "mechanism": "r3-full-softmax"},
    {"id": "8-grit", "arm": "TIGER_2018_gritaux_rq", "mechanism": "grit-aux"},
    {"id": "9-rotation", "arm": "TIGER_2018_rotaux_rq", "mechanism": "rotation-aux"},
    {"id": "10-qinco", "arm": "TIGER_2018_qinco2_rq", "mechanism": "qinco-shared-shift"},
]

#: Mechanisms that are adaptations/superseded rather than the paper's main path.
MECHANISM_MISMATCH = {"grit-aux", "rotation-aux", "qinco-shared-shift"}


def _run_sids(repo: Path, arm: str) -> list[Path]:
    return sorted((repo / "results" / "stage2_RQ-VAE" / "_runs").glob(f"*/{arm}/result/item_sids.json"))


def _stage3_finals(repo: Path, arm: str) -> list[Path]:
    return sorted((repo / "results" / "stage3_T5Train").glob(f"{arm}/**/test_final.json"))


def _r2_entries(repo: Path) -> dict:
    path = repo / "results" / "research" / "issue139" / "r2_ledger.json"
    try:
        ledger = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError):
        return {}
    return {str(e.get("arm")): num for num, e in ledger.items() if isinstance(e, dict)}


def _trace_for(final: Path) -> Path | None:
    trace = final.parent / "decode_trace.npz"
    return trace if trace.is_file() else None


def _verified_receipt(repo: Path, arm: str) -> bool:
    """A verified row needs the independent reload receipt for that arm."""
    return (repo / "results" / "research" / "issue354" / "verified" / f"{arm}.json").is_file()


def evaluate(repo: Path | str) -> dict:
    repo = Path(repo)
    r2 = _r2_entries(repo)
    rows = []
    for group in GROUPS:
        missing = []
        row = {"id": group["id"], "arm": group["arm"], "mechanism": group["mechanism"],
               "status": "pending", "reported_r10": None, "verified": False, "reason": ""}
        sids = _run_sids(repo, group["arm"])
        if not sids:
            missing.append("stage2-sid")
        finals = _stage3_finals(repo, group["arm"])
        if not finals:
            missing.append("stage3-test_final")
        r10 = None
        if finals:
            try:
                payload = json.loads(finals[-1].read_text())
            except (OSError, json.JSONDecodeError):
                payload = {}
            r10 = payload.get("test_recall@10")
            if r10 is None:
                missing.append("raw-recall@10")
            row["reported_r10"] = r10
            if _trace_for(finals[-1]) is None:
                missing.append("decode-trace")
        if group["arm"] not in r2:
            missing.append("r2-archive")
        if group["mechanism"] in MECHANISM_MISMATCH:
            row["status"] = "fail"
            row["reason"] = "mechanism is an adaptation/superseded, not the paper main path"
        elif missing:
            row["status"] = "pending"
            row["reason"] = "missing: " + ",".join(missing)
        elif r10 is not None and r10 <= BASELINE_R10:
            row["status"] = "fail"
            row["reason"] = f"recall@10 {r10:.4f} <= {BASELINE_R10}"
        else:
            row["verified"] = _verified_receipt(repo, group["arm"])
            row["status"] = "success"
            row["reason"] = "verified" if row["verified"] else "reported; verified reload pending"
        rows.append(row)
    success = sum(1 for row in rows if row["status"] == "success")
    verified = sum(1 for row in rows if row["verified"])
    closeable = success == len(rows) and verified == len(rows)
    return {
        "groups": rows,
        "success": success,
        "verified": verified,
        "total": len(rows),
        "closeable": closeable,
        "verdict": "completed" if closeable else "in_progress",
    }


def main() -> None:
    repo = Path(__file__).resolve().parents[3]
    result = evaluate(repo)
    out = repo / "results" / "research" / "issue354" / "TEN_GROUP_STATUS.json"
    out.write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
