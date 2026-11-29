"""Issue #311: beam failure stages across the seven archived 2018 Stage3 models."""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from scipy import stats

sys.path.insert(0, ".")
from tools.issue252.final_evaluation import load_sid

REPO = Path(".").resolve()
OUT = Path(__file__).resolve().parent
TEST = REPO / "results/stage0_build_parquet_2018/test.parquet"
TABLE308 = REPO / "results/research/issue308/TABLE_308.json"
BOOTSTRAP = 2000
SEED = 42
STEPS = ("step1", "step2", "step3", "final20")

MODELS = {
    "base": ("TIGER_2018_base_rq", "stage2_d53fd9d9f0424bf7aa96268ca69b4f39",
             "TIGER_2018_base_rq/logs/Amazon_2018_Instruments/Nov-29-2026_17-30-44"),
    "rq": ("TIGER_2018_rq", "stage2_efc25b9de1ce4b22aa1479fd507ae298",
           "TIGER_2018_rq/logs/Amazon_2018_Instruments/Nov-29-2026_16-13-18"),
    "beh2ad": ("TIGER_2018_beh_rq", "stage2_2ad97bf6f33e4fdc855d67efa98de7b5",
               "TIGER_2018_beh_rq/logs/Amazon_2018_Instruments/Nov-29-2026_18-06-33"),
    "behdcb": ("TIGER_2018_beh_rq", "stage2_dcb688995daf439fa1d4dbf6e7784253",
               "TIGER_2018_beh_rq/logs/Amazon_2018_Instruments/Nov-29-2026_19-23-18"),
    "rgeo": ("TIGER_2018_rgeo_rq", "stage2_c50035b661664f96aac6c2edfb6e0978",
             "TIGER_2018_rgeo_rq/logs/Amazon_2018_Instruments/Nov-29-2026_21-00-13"),
    "brM2": ("TIGER_2018_brM2_rq", "stage2_c9e24823fa7e492d9cfe6d2e12600734",
             "TIGER_2018_brM2_rq/logs/Amazon_2018_Instruments/Nov-30-2026_00-36-35"),
    "brLH": ("TIGER_2018_brLH_rq", "stage2_64407d56c4ee4e8c9c79146e3bc62115",
             "TIGER_2018_brLH_rq/logs/Amazon_2018_Instruments/Nov-30-2026_01-38-13"),
}
TOP = "behdcb"


def sha(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def stage_from(trace: dict) -> np.ndarray:
    n = len(trace["hit"])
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
    rows = json.loads(TABLE308.read_text())
    stage2 = {row["sid_sha256"]: row for row in rows}
    table = pq.read_table(TEST, columns=["user", "history", "seen_history", "target"]).to_pylist()
    users = np.array([row["user"] for row in table])
    report = {"schema": "genrec.issue311.analysis/1", "models": {}, "rows": len(table)}
    traces, stages, sids = {}, {}, {}
    for name, (arm, run_id, generation) in MODELS.items():
        gen = REPO / "results/stage3_T5Train" / generation
        final = json.loads((gen / "test_final.json").read_text())
        trace = dict(np.load(gen / "decode_trace.npz"))
        identity = json.loads(str(trace["identity_json"]))
        assert identity["sid_sha256"] == final["sid_sha256"]
        assert abs(identity["r10"] - float(final["test_recall@10"])) < 1e-12
        assert int(identity["rank_mismatches"]) == 0
        sid_path = REPO / "results/stage2_RQ-VAE/_runs" / run_id / arm / "result/item_sids.json"
        sids[name] = load_sid(sid_path, 9922, (256, 256, 256))
        stage = stage_from(trace)
        traces[name], stages[name] = trace, stage
        survived_l1 = float(np.mean(trace["L1_survived"]))
        s1 = float(np.mean(stage == 0))
        s2 = float(np.mean(stage == 1))
        s3 = float(np.mean(stage == 2))
        s4 = float(np.mean(stage == 3))
        conditional_l2 = (1.0 - s2 / survived_l1) if survived_l1 else None
        survived_l2 = survived_l1 * (conditional_l2 or 0.0)
        conditional_l3 = (1.0 - s3 / survived_l2) if survived_l2 else None
        entry = {
            "arm": arm, "run_id": run_id, "sid_sha256": final["sid_sha256"],
            "r10": float(trace["hit"].mean()),
            "l1_rank_median": float(np.median(trace["L1_rank"])),
            "l1_rank_p25": float(np.quantile(trace["L1_rank"], 0.25)),
            "l1_rank_p75": float(np.quantile(trace["L1_rank"], 0.75)),
            "l1_in_beam": survived_l1,
            "stage_share": {"step1": s1, "step2": s2, "step3": s3, "final20": s4,
                            "survived": float(np.mean(stage == -1))},
            "conditional_l2_retention": conditional_l2,
            "conditional_l3_retention": conditional_l3,
            "sid_in_final": float(trace["sid_in_final"].mean()),
            "hit_given_sid_in_final": float(trace["hit"][trace["sid_in_final"] == 1].mean())
            if trace["sid_in_final"].any() else None,
            "forced_first_hit": float(trace["forced_hit"].mean()),
            "stage2": {key: float(stage2[final["sid_sha256"]][key])
                       for key in ("P", "N", "C", "l2_pos", "l3_pos", "hard_er")},
        }
        report["models"][name] = entry

    # #309 four-class masks (same definitions)
    shared = {}
    for name in ("behdcb", "brLH"):
        sid = sids[name]
        s = np.zeros(len(table), dtype=bool)
        for index, example in enumerate(table):
            history = list(example["history"])
            if not history:
                continue
            anchor, target = int(history[-1]), int(example["target"])
            s[index] = tuple(sid[anchor][:1]) == tuple(sid[target][:1])
        shared[name] = s
    neither = ~shared["behdcb"] & ~shared["brLH"]
    report["neither_shared"] = {}
    for name in MODELS:
        trace = traces[name]
        stage = stages[name]
        mask = neither
        report["neither_shared"][name] = {
            "n": int(mask.sum()),
            "r10": float(trace["hit"][mask].mean()),
            "l1_in_beam": float(trace["L1_survived"][mask].mean()),
            "step1_share": float((stage[mask] == 0).mean()),
            "forced_first_hit": float(trace["forced_hit"][mask].mean()),
        }

    # paired vs the top model, user-level bootstrap
    rng = np.random.default_rng(SEED)
    unique_users = np.unique(users)
    user_index = {user: np.where(users == user)[0] for user in unique_users}
    paired = {}
    for name in MODELS:
        if name == TOP:
            continue
        deltas = {"r10": [], "step1_share": [], "forced_first_hit": []}
        for _ in range(BOOTSTRAP):
            drawn = rng.choice(unique_users, len(unique_users), replace=True)
            idx = np.concatenate([user_index[user] for user in drawn])
            deltas["r10"].append(float(traces[TOP]["hit"][idx].mean()
                                       - traces[name]["hit"][idx].mean()))
            deltas["step1_share"].append(
                float((stages[TOP][idx] == 0).mean() - (stages[name][idx] == 0).mean()))
            deltas["forced_first_hit"].append(
                float(traces[TOP]["forced_hit"][idx].mean()
                      - traces[name]["forced_hit"][idx].mean()))
        paired[name] = {
            "dR10": float(traces[TOP]["hit"].mean() - traces[name]["hit"].mean()),
            "dR10_ci95": [float(np.quantile(deltas["r10"], 0.025)),
                          float(np.quantile(deltas["r10"], 0.975))],
            "dStep1": float(np.mean(stages[TOP] == 0) - np.mean(stages[name] == 0)),
            "dStep1_ci95": [float(np.quantile(deltas["step1_share"], 0.025)),
                            float(np.quantile(deltas["step1_share"], 0.975))],
            "dForced": float(traces[TOP]["forced_hit"].mean()
                             - traces[name]["forced_hit"].mean()),
            "dForced_ci95": [float(np.quantile(deltas["forced_first_hit"], 0.025)),
                             float(np.quantile(deltas["forced_first_hit"], 0.975))],
        }
    report["paired_vs_" + TOP] = paired

    # direction after removing the top model: Spearman of SID metrics vs R@10
    keys = ("P", "l2_pos", "step1_share", "l1_rank_median", "forced_first_hit")
    def spearman_set(names):
        out = {}
        x_y = {"r10": np.array([report["models"][n]["r10"] for n in names], dtype=float)}
        for key in keys:
            if key in ("P", "l2_pos"):
                values = np.array([report["models"][n]["stage2"][key] for n in names], dtype=float)
            elif key == "step1_share":
                values = np.array([report["models"][n]["stage_share"]["step1"] for n in names],
                                  dtype=float)
            else:
                values = np.array([report["models"][n][key] for n in names], dtype=float)
            rho, p = stats.spearmanr(values, x_y["r10"])
            out[key] = {"spearman": float(rho), "p": float(p)}
        return out
    all_names = list(MODELS)
    without_top = [name for name in all_names if name != TOP]
    report["spearman_all7"] = spearman_set(all_names)
    report["spearman_without_top6"] = spearman_set(without_top)
    (OUT / "ANALYSIS_311.json").write_text(json.dumps(report, indent=1, default=str))
    print(json.dumps(report, indent=1, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
