"""Issue #1145: compute the zero-training ceiling from a candidate dump.

No Stage3 training and no SID change.  By default this script only validates the
contract and reports AWAITING_AUTHORIZATION.  It computes a ceiling only when
both an explicit GRANTED authorization file and a frozen candidate dump exist.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

ROOT = next(p for p in Path(__file__).resolve().parents if (p / "stage2_RQ-VAE").is_dir() and (p / "results").is_dir())
OUT = Path(__file__).resolve().parent


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    h.update(Path(path).read_bytes())
    return h.hexdigest()


def compute_ceiling(rows, *, n_eval: int | None = None, k10: int = 10, k20: int = 20) -> dict:
    hits10 = hits20 = headroom = 0
    n = 0
    for row in rows:
        target = int(row["target_item"])
        top = [int(x["item"]) for x in row["topk"]]
        if len(top) < k20:
            raise ValueError(f"query {row.get('global_row', n)} has fewer than {k20} candidates")
        n += 1
        in10 = target in top[:k10]
        in20 = target in top[:k20]
        hits10 += int(in10)
        hits20 += int(in20)
        headroom += int(in20 and not in10)
    if n_eval is not None and n != n_eval:
        raise ValueError(f"query count {n} != expected {n_eval}")
    if hits20 != hits10 + headroom:
        raise ValueError("hits@20 != hits@10 + headroom")
    return {
        "n_eval": n, "hits@10": hits10, "hits@20": hits20,
        "recall@10": hits10 / n if n else None,
        "recall@20": hits20 / n if n else None,
        "headroom": headroom,
        "headroom_fraction_of_phase1": headroom / 2136 if 2136 else None,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--candidate-dump", type=Path)
    parser.add_argument("--authorization", type=Path, default=OUT / "AUTHORIZATION.json")
    parser.add_argument("--validate-only", action="store_true")
    args = parser.parse_args()
    contract = json.loads((OUT / "CONTRACT.json").read_text())
    if contract.get("status") != "AWAITING_AUTHORIZATION":
        raise SystemExit("contract status changed; review before execution")
    if args.validate_only or args.candidate_dump is None:
        print(json.dumps({"status": "AWAITING_AUTHORIZATION",
                          "contract": contract["schema"],
                          "candidate_dump": contract["ceiling_precheck"]["candidate_dump_status"],
                          "note": "no inference, no candidate export, no training"}, indent=2))
        return 0
    auth = json.loads(args.authorization.read_text())
    if auth.get("status") != "GRANTED":
        print(json.dumps({"status": "AWAITING_AUTHORIZATION",
                          "authorization": auth.get("status", "MISSING"),
                          "note": "no inference executed"}, indent=2))
        return 2
    rows = [json.loads(line) for line in args.candidate_dump.read_text().splitlines() if line.strip()]
    ceiling = compute_ceiling(rows, n_eval=contract["ceiling_precheck"]["query_count"])
    ceiling["candidate_dump_sha256"] = sha256(args.candidate_dump)
    ceiling["sid_sha256"] = contract["frozen"]["phase1_sid"]["sha256"]
    ceiling["stage3_checkpoint_sha256"] = contract["frozen"]["phase1_stage3"]["checkpoint_sha256"]
    ceiling["gate"] = {
        "headroom_ge_300": ceiling["headroom"] >= 300,
        "hits20_gt_2136": ceiling["hits@20"] > 2136,
    }
    ceiling["authorized_for_rerank"] = all(ceiling["gate"].values())
    ceiling["conclusion"] = "CEILING_PASS" if ceiling["authorized_for_rerank"] else "CEILING_FAILED_CLOSE_CURVATURE"
    (OUT / "CEILING.json").write_text(json.dumps(ceiling, indent=2) + "\n")
    print(json.dumps(ceiling, indent=2))
    return 0 if ceiling["authorized_for_rerank"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
