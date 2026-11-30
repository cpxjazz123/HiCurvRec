"""Issue #344 C4/C6: candidate vs the frozen beh_rq baseline (the paired user bootstrap + the L2 common sample)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

REPO = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent
SEED = 42
CAND = REPO / "results/stage3_T5Train/TIGER_2018_tedsoft_rq"
BASE = REPO / "results/stage3_T5Train/TIGER_2018_beh_rq"


def newest_generation(root: Path) -> Path:
    found = sorted(root.glob("logs/Amazon_2018_Instruments/*/test_final.json"))
    if not found:
        raise SystemExit("no test_final under %s" % root)
    return found[-1].parent


def load_ranks(gen: Path) -> dict[int, int]:
    rows: dict[int, int] = {}
    for path in sorted((gen / "predictions").glob("rank*.jsonl")):
        for line in path.open():
            if not line.strip():
                continue
            r = json.loads(line)
            rows[int(r["global_row"])] = r["target_rank"]
    return rows


def hits(gen: Path, n: int) -> np.ndarray:
    pred = load_ranks(gen)
    out = np.full(n, -1, dtype=np.int64)
    for k, v in pred.items():
        out[k] = -1 if v is None else int(v)
    return out


def user_boot(diff: np.ndarray, users: np.ndarray, draws: int = 2000) -> list[float]:
    uniq, inv = np.unique(users, return_inverse=True)
    sums = np.bincount(inv, weights=diff, minlength=len(uniq))
    counts = np.bincount(inv, minlength=len(uniq))
    rng = np.random.default_rng(SEED + 1)
    means = np.empty(draws)
    for d in range(draws):
        pick = rng.integers(0, len(uniq), len(uniq))
        means[d] = sums[pick].sum() / max(1, counts[pick].sum())
    return [float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))]


def protocol(gen: Path) -> dict:
    final = json.loads((gen / "test_final.json").read_text())
    cfg = final.get("stage3_input_config", {})
    return {"generation": str(gen.relative_to(REPO)),
            "num_epochs": cfg.get("num_epochs"), "beam_size": cfg.get("beam_size"),
            "seed": cfg.get("seed"),
            "sid_sha256": final.get("sid_sha256"),
            "stage2_checkpoint_sha256": final.get("stage2_checkpoint_sha256"),
            "stage2_run_id": final.get("stage2_run_id"),
            "test_recall@10": final.get("test_recall@10")}


def main() -> int:
    test = pq.read_table(REPO / "results/stage0_build_parquet_2018/test.parquet",
                         columns=["user", "seen_history", "target"]).to_pylist()
    users = np.array([str(r["user"]) for r in test])
    n = len(test)
    cand_gen = newest_generation(CAND)
    base_gen = newest_generation(BASE)
    cand_final = json.loads((cand_gen / "test_final.json").read_text())
    base_final = json.loads((base_gen / "test_final.json").read_text())
    # the formal DDP protocol generations: the candidate's first (non test-only) generation and the
    # frozen beh_rq/dcb baseline identified by its SID sha256 a4aae887... (the last generation)
    cand_ddp = sorted((CAND / "logs/Amazon_2018_Instruments").glob("*/test_final.json"))[0].parent
    BASELINE_SID = "a4aae887378631bfa8e94dddfff954233464a249606b364715c7e8784074bc82"
    base_ddp = None
    for gen in sorted((BASE / "logs/Amazon_2018_Instruments").glob("*/test_final.json")):
        if json.loads(gen.read_text()).get("sid_sha256") == BASELINE_SID:
            base_ddp = gen.parent
    if base_ddp is None:
        raise SystemExit("frozen baseline generation (SID a4aae887) not found")
    rk_c = hits(cand_ddp, n); rk_b = hits(base_ddp, n)
    hc = rk_c >= 0; hb = rk_b >= 0
    diff = hc.astype(np.int64) - hb.astype(np.int64)
    report = {"schema": "genrec.issue344.analysis/1", "rows": n,
              "protocol_check": {"candidate": protocol(cand_ddp), "baseline": protocol(base_ddp),
                                 "candidate_test_only": protocol(cand_gen)},
              "primary_ddp": {"r10_candidate": float(hc.mean()), "r10_baseline": float(hb.mean()),
                              "delta": float(diff.mean()), "net_hits": int(diff.sum()),
                              "cand_only": int((diff > 0).sum()), "base_only": int((diff < 0).sum()),
                              "ci95_user_bootstrap": user_boot(diff, users),
                              "rule": "95% CI lower bound > 0",
                              "passes": bool(user_boot(diff, users)[0] > 0)},
              "test_only_reproduction": {"candidate": str(cand_gen.relative_to(REPO)),
                                          "r10": float((hits(cand_gen, n) >= 0).mean())}}
    # the stepwise on the reproducible generations (the traces)
    step = {}
    for name, gen in (("candidate", cand_gen), ("baseline", base_gen)):
        tp = gen / "decode_trace.npz"
        if not tp.is_file():
            step[name] = {"decode_trace": "missing"}
            continue
        tr = np.load(tp, allow_pickle=False)
        order = np.argsort(tr["global_row"])
        entry = {"decode_trace": str(tp.relative_to(REPO)),
                 "rank_mismatches": int(json.loads(str(tr["identity_json"]))["rank_mismatches"]),
                 "l1_in_beam": float(tr["L1_survived"][order].mean()),
                 "l2_in_beam": float(tr["L2_survived"][order].mean()),
                 "l3_in_beam": float(tr["L3_survived"][order].mean()),
                 "sid_in_final": float(tr["sid_in_final"][order].mean())}
        h = hits(gen, n) >= 0
        entry["item_top10"] = float(h.mean())
        stage = np.full(n, -1, dtype=np.int64)
        alive = np.ones(n, dtype=bool)
        for i, key in enumerate(("L1_survived", "L2_survived", "L3_survived"), start=1):
            lost = alive & ~tr[key][order].astype(bool)
            stage[lost] = i - 1
            alive &= ~lost
        stage[alive & ~tr["sid_in_final"][order].astype(bool)] = 3
        entry["first_drop"] = {"step1": int((stage == 0).sum()), "step2": int((stage == 1).sum()),
                               "step3": int((stage == 2).sum()), "final20": int((stage == 3).sum()),
                               "survived": int((stage == -1).sum())}
        entry["_surv"] = {k: tr[k][order].astype(bool) for k in ("L1_survived", "L2_survived", "L3_survived")}
        step[name] = entry
    if "candidate" in step and "baseline" in step and "_surv" in step["candidate"]:
        both_l1 = step["candidate"]["_surv"]["L1_survived"] & step["baseline"]["_surv"]["L1_survived"]
        report["l2_common_sample"] = {
            "rows": int(both_l1.sum()),
            "candidate_l2": float(step["candidate"]["_surv"]["L2_survived"][both_l1].mean()),
            "baseline_l2": float(step["baseline"]["_surv"]["L2_survived"][both_l1].mean())}
        for name in ("candidate", "baseline"):
            step[name].pop("_surv", None)
    report["stepwise"] = step
    (OUT / "ANALYSIS_344.json").write_text(json.dumps(report, indent=1, default=str))
    print(json.dumps(report, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
