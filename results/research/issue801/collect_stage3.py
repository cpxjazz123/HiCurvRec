"""Issue #793: record the frozen Stage3 metrics for one generation."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
ARM = "TIGER_2018_mmesid_rq"


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--generation", default="")
    parser.add_argument("--arm", default=ARM)
    args = parser.parse_args()
    logs = REPO / "results" / "stage3_T5Train" / args.arm / "logs" / "Amazon_2018_Instruments"
    generation = args.generation
    if generation:
        path = logs / generation
    else:
        candidates = sorted(p for p in logs.glob("*/test_final.json"))
        if not candidates:
            raise SystemExit("no test_final.json")
        path = candidates[-1].parent
    final = path / "test_final.json"
    metrics = path / "training_metrics.jsonl"
    data = json.loads(final.read_text())
    rows = [json.loads(line) for line in metrics.read_text().splitlines() if line]
    terminal = rows[-1] if rows else {}
    checkpoint = Path(data.get("best_checkpoint", ""))
    report = {
        "arm": args.arm,
        "generation": path.name,
        "test_final": str(final),
        "test_final_sha256": sha(final),
        "training_metrics": str(metrics),
        "training_metrics_sha256": sha(metrics),
        "rows": data.get("n_eval"),
        "test_recall_at_5": data.get("test_recall@5"),
        "test_recall_at_10": data.get("test_recall@10"),
        "test_ndcg_at_5": data.get("test_ndcg@5"),
        "test_ndcg_at_10": data.get("test_ndcg@10"),
        "sid_path": data.get("sid_path"),
        "sid_sha256": data.get("sid_sha256"),
        "stage2_checkpoint": data.get("stage2_checkpoint"),
        "stage2_checkpoint_sha256": data.get("stage2_checkpoint_sha256"),
        "best_checkpoint": str(checkpoint),
        "best_checkpoint_sha256": sha(checkpoint) if checkpoint.is_file() else None,
        "stage3_checkpoint_sha256": data.get("stage3_checkpoint_sha256"),
        "terminal_event": terminal.get("event"),
        "terminal_record": terminal,
    }
    out = Path(__file__).resolve().parent / "STAGE3.json"
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
