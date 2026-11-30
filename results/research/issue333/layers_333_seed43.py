"""Issue #330: per-level beam survival per arm (from the stage3 prediction beams)."""
from __future__ import annotations

import json
from pathlib import Path

REPO = Path(".").resolve()
OUT = Path(__file__).resolve().parent


def analyse(run_dir: Path) -> dict:
    stats = {"rows": 0, "l1_in_beam": 0, "l2_given_l1": 0, "l3_given_l2": 0,
             "full_sid_in_beam": 0, "item_top10": 0, "l1_rank_sum": 0,
             "first_drop_l1": 0, "first_drop_l2": 0, "first_drop_l3": 0}
    l1_rank_hist = {}
    with (run_dir / "predictions" / "rank0.jsonl").open() as handle:
        for line in handle:
            record = json.loads(line)
            stats["rows"] += 1
            target = [int(code) for code in record["target_sid"]]
            candidates = record["topk"]
            l1_hit_rank = None
            l2_hit = False
            l3_hit = False
            full_hit = False
            for rank, entry in enumerate(candidates):
                sid = [int(code) for code in entry["sid_canonical"]]
                if sid[0] == target[0]:
                    if l1_hit_rank is None:
                        l1_hit_rank = rank
                    if sid[1] == target[1]:
                        l2_hit = True
                        if sid[2] == target[2]:
                            l3_hit = True
                            if sid[:3] == target[:3]:
                                full_hit = True
            if l1_hit_rank is not None:
                stats["l1_in_beam"] += 1
                stats["l1_rank_sum"] += l1_hit_rank
                l1_rank_hist[l1_hit_rank] = l1_rank_hist.get(l1_hit_rank, 0) + 1
                if l2_hit:
                    stats["l2_given_l1"] += 1
                else:
                    stats["first_drop_l2"] += 1
            else:
                stats["first_drop_l1"] += 1
            if l3_hit:
                stats["l3_given_l2"] += 1
            if full_hit:
                stats["full_sid_in_beam"] += 1
            if int(record["target_item"]) in [int(e["item"]) for e in candidates[:10]]:
                stats["item_top10"] += 1
    rows = stats["rows"]
    return {"rows": rows,
            "l1_in_beam": stats["l1_in_beam"] / rows,
            "l2_given_l1": stats["l2_given_l1"] / max(1, stats["l1_in_beam"]),
            "l3_given_l2": stats["l3_given_l2"] / max(1, stats["l2_given_l1"]),
            "full_sid_in_beam": stats["full_sid_in_beam"] / rows,
            "item_top10": stats["item_top10"] / rows,
            "first_drop_l1": stats["first_drop_l1"] / rows,
            "first_drop_l2": stats["first_drop_l2"] / max(1, stats["l1_in_beam"]),
            "mean_l1_rank": stats["l1_rank_sum"] / max(1, stats["l1_in_beam"]),
            "l1_rank_hist": dict(sorted(l1_rank_hist.items()))}


def main(runs: dict[str, str]) -> int:
    report = {"schema": "genrec.issue333.layers/1"}
    for name, run_dir in runs.items():
        report[name] = analyse(REPO / run_dir)
    (OUT / "LAYERS_333_SEED43.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))
    return 0


if __name__ == "__main__":
    runs = json.load(open(OUT / "RUNS_333_SEED43.json"))
    raise SystemExit(main(runs))
