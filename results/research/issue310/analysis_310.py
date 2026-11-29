"""Issue #310: stage decomposition of the recall gap from the replayed traces."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

sys.path.insert(0, ".")
from tools.issue252.final_evaluation import load_sid

REPO = Path(".").resolve()
OUT = Path(__file__).resolve().parent
TEST = REPO / "results/stage0_build_parquet_2018/test.parquet"
BOOTSTRAP = 2000
SEED = 42

MODELS = {
    "behdcb": ("TIGER_2018_beh_rq", "stage2_dcb688995daf439fa1d4dbf6e7784253",
               "TIGER_2018_beh_rq/logs/Amazon_2018_Instruments/Nov-29-2026_19-23-18"),
    "brLH": ("TIGER_2018_brLH_rq", "stage2_64407d56c4ee4e8c9c79146e3bc62115",
             "TIGER_2018_brLH_rq/logs/Amazon_2018_Instruments/Nov-30-2026_01-38-13"),
}
STEPS = ("step1", "step2", "step3", "final20")


def drop_stage(trace: dict) -> np.ndarray:
    """Earliest stage where the true prefix leaves the beam (0..3 by STEPS; -1 = survived)."""
    n = len(trace["L1_survived"])
    stage = np.full(n, -1, dtype=np.int64)
    alive = np.ones(n, dtype=bool)
    for index in range(1, 4):
        lost = alive & ~trace[f"L{index}_survived"].astype(bool)
        stage[lost] = index - 1
        alive &= ~lost
    lost_final = alive & ~trace["sid_in_final"].astype(bool)
    stage[lost_final] = 3
    return stage


def main() -> int:
    table = pq.read_table(TEST, columns=["user", "history", "seen_history", "target"]).to_pylist()
    users = np.array([row["user"] for row in table])
    report = {"schema": "genrec.issue310.analysis/1", "models": {}}
    sids = {}
    for name, (arm, run_id, generation) in MODELS.items():
        sid_path = REPO / "results/stage2_RQ-VAE/_runs" / run_id / arm / "result/item_sids.json"
        sids[name] = load_sid(sid_path, 9922, (256, 256, 256))
        trace = dict(np.load(OUT / f"TRACE_{name}.npz"))
        archived = [json.loads(line) for line in
                    (REPO / "results/stage3_T5Train" / generation / "predictions/rank0.jsonl").open()
                    if line.strip()]
        direct_hit = np.zeros(len(trace["hit"]), dtype=bool)
        for index, row in enumerate(archived):
            if row["target_rank"] is not None:
                slot = row["topk"][row["target_rank"]]
                direct_hit[index] = slot["sid_generated"] is not None
        stage = drop_stage(trace)
        entry = {
            "rows": int(len(trace["hit"])),
            "r10": float(trace["hit"].mean()),
            "sid_in_final_rate": float(trace["sid_in_final"].mean()),
            "forced_first_hit_rate": float(trace["forced_hit"].mean()),
            "stage_counts": {STEPS[index]: int((stage == index).sum()) for index in range(4)},
            "stage_share": {STEPS[index]: float((stage == index).mean()) for index in range(4)},
            "survived_all": float((stage == -1).mean()),
            "L1_rank_quantiles": {
                "p10": float(np.quantile(trace["L1_rank"], 0.10)),
                "p25": float(np.quantile(trace["L1_rank"], 0.25)),
                "p50": float(np.quantile(trace["L1_rank"], 0.50)),
                "p75": float(np.quantile(trace["L1_rank"], 0.75)),
                "p90": float(np.quantile(trace["L1_rank"], 0.90)),
            },
            "hits_direct": int((trace["hit"].astype(bool) & direct_hit).sum()),
            "hits_fallback": int((trace["hit"].astype(bool) & ~direct_hit).sum()),
            "hit_when_sid_in_final": float(trace["hit"][trace["sid_in_final"].astype(bool)].mean())
            if trace["sid_in_final"].any() else None,
            "hit_when_sid_absent": float(trace["hit"][~trace["sid_in_final"].astype(bool)].mean()),
        }
        report["models"][name] = entry
        trace = None

    # four-class L1 stratification of the two SIDs (#309 classes)
    shared = {}
    for name in MODELS:
        sid = sids[name]
        s = np.zeros(len(table), dtype=bool)
        for index, example in enumerate(table):
            history = list(example["history"])
            if not history:
                continue
            anchor, target = int(history[-1]), int(example["target"])
            s[index] = tuple(sid[anchor][:1]) == tuple(sid[target][:1])
        shared[name] = s
    masks = {"both": shared["behdcb"] & shared["brLH"],
             "high_only": shared["behdcb"] & ~shared["brLH"],
             "low_only": ~shared["behdcb"] & shared["brLH"],
             "neither": ~shared["behdcb"] & ~shared["brLH"]}
    traces = {name: dict(np.load(OUT / f"TRACE_{name}.npz")) for name in MODELS}
    stages = {name: drop_stage(traces[name]) for name in MODELS}
    per_class = {}
    for label, mask in masks.items():
        per_class[label] = {
            "n": int(mask.sum()),
            "H_hit": float(traces["behdcb"]["hit"][mask].mean()),
            "L_hit": float(traces["brLH"]["hit"][mask].mean()),
            "H_stage_share": {STEPS[index]: float((stages["behdcb"][mask] == index).mean())
                              for index in range(4)},
            "L_stage_share": {STEPS[index]: float((stages["brLH"][mask] == index).mean())
                              for index in range(4)},
            "H_sid_in_final": float(traces["behdcb"]["sid_in_final"][mask].mean()),
            "L_sid_in_final": float(traces["brLH"]["sid_in_final"][mask].mean()),
        }
    report["classes"] = per_class

    # per-user paired bootstrap of the R@10 gap
    rng = np.random.default_rng(SEED)
    unique_users = np.unique(users)
    user_index = {user: np.where(users == user)[0] for user in unique_users}
    boot = []
    for _ in range(BOOTSTRAP):
        drawn = rng.choice(unique_users, len(unique_users), replace=True)
        rows = np.concatenate([user_index[user] for user in drawn])
        boot.append(float(traces["behdcb"]["hit"][rows].mean()
                          - traces["brLH"]["hit"][rows].mean()))
    report["gap_bootstrap"] = {"draws": BOOTSTRAP,
                               "delta": float(traces["behdcb"]["hit"].mean()
                                              - traces["brLH"]["hit"].mean()),
                               "ci95": [float(np.quantile(boot, 0.025)),
                                        float(np.quantile(boot, 0.975))]}
    report["forced_gap"] = float(report["models"]["behdcb"]["forced_first_hit_rate"]
                                 - report["models"]["brLH"]["forced_first_hit_rate"])
    for name, (arm, run_id, generation) in MODELS.items():
        sid = sids[name]
        codes = {}
        for item, code in enumerate(sid):
            codes.setdefault(tuple(code[:3]), []).append(item)
        duplicates = sum(1 for members in codes.values() if len(members) > 1)
        report["models"][name]["duplicate_codes"] = int(duplicates)
        report["models"][name]["duplicate_items"] = int(sum(len(members) - 1 for members in
                                                           codes.values() if len(members) > 1))
    (OUT / "ANALYSIS_310.json").write_text(json.dumps(report, indent=1, default=str))
    print(json.dumps(report, indent=1, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
