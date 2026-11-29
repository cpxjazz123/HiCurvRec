"""Issue #308: n=8 correlation with bootstrap CIs and permutation p-values."""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy import stats

sys.path.insert(0, ".")
from tools.issue252 import layer_metrics as lm
from tools.issue252.final_evaluation import load_sid

REPO = Path(".").resolve()
OUT = Path(__file__).resolve().parent
VALID = REPO / "results/stage0_build_parquet_2018/valid.parquet"
N_ITEMS = 9922
STAGE3 = REPO / "results/stage3_T5Train"
RUNS = REPO / "results/stage2_RQ-VAE/_runs"
BOOTSTRAP = 5000
PERMUTATION = 10000
SEED = 42

MODELS = [
    ("TIGER_2018_base_rq", "stage2_d53fd9d9f0424bf7aa96268ca69b4f39", "TIGER_2018_base_rq/logs/Amazon_2018_Instruments/Nov-29-2026_17-30-44/test_final.json"),
    ("TIGER_2018_rq", "stage2_efc25b9de1ce4b22aa1479fd507ae298", "TIGER_2018_rq/logs/Amazon_2018_Instruments/Nov-29-2026_16-13-18/test_final.json"),
    ("TIGER_2018_beh_rq", "stage2_2ad97bf6f33e4fdc855d67efa98de7b5", "TIGER_2018_beh_rq/logs/Amazon_2018_Instruments/Nov-29-2026_18-06-33/test_final.json"),
    ("TIGER_2018_beh_rq", "stage2_3448045669494b38a2b30055960649ee", "TIGER_2018_beh_rq/logs/Amazon_2018_Instruments/Nov-29-2026_19-15-54/test_final.json"),
    ("TIGER_2018_beh_rq", "stage2_dcb688995daf439fa1d4dbf6e7784253", "TIGER_2018_beh_rq/logs/Amazon_2018_Instruments/Nov-29-2026_19-23-18/test_final.json"),
    ("TIGER_2018_rgeo_rq", "stage2_c50035b661664f96aac6c2edfb6e0978", "TIGER_2018_rgeo_rq/logs/Amazon_2018_Instruments/Nov-29-2026_21-00-13/test_final.json"),
    ("TIGER_2018_brM2_rq", "stage2_c9e24823fa7e492d9cfe6d2e12600734", "TIGER_2018_brM2_rq/logs/Amazon_2018_Instruments/Nov-30-2026_00-36-35/test_final.json"),
    ("TIGER_2018_brLH_rq", "stage2_64407d56c4ee4e8c9c79146e3bc62115", "TIGER_2018_brLH_rq/logs/Amazon_2018_Instruments/Nov-30-2026_01-38-13/test_final.json"),
]
METRICS = ["P", "N", "C", "hard_er", "l2_pos", "l3_pos", "l2_neg", "l3_neg",
           "enrich_bits", "distinct_l2", "distinct_l3", "recall5", "ndcg10"]
LABELS = {"P": "L1 positive hit rate", "N": "L1 negative probability", "C": "L3 collision",
          "hard_er": "L1 Hard ER", "l2_pos": "L2 positive retention",
          "l3_pos": "L3 positive retention", "l2_neg": "L2 negative retention",
          "l3_neg": "L3 negative retention", "enrich_bits": "conditional enrichment bits",
          "distinct_l2": "distinct L2 prefixes", "distinct_l3": "distinct L3 triples",
          "recall5": "Stage3 R@5 (control)", "ndcg10": "Stage3 NDCG@10 (control)"}


def sha(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main() -> int:
    examples = pq.read_table(VALID, columns=["history", "seen_history", "target"]).to_pylist()
    rows = []
    for arm, run_id, generation in MODELS:
        result = RUNS / run_id / arm / "result"
        sid = result / "item_sids.json"
        block = json.loads((STAGE3 / generation).read_text())
        assert sha(sid) == block["sid_sha256"], arm + " SID mismatch"
        sids = load_sid(sid, N_ITEMS, (256, 256, 256))
        canonical = lm.validation_metrics(sids, examples)
        cat = lm.catalogue_metrics(sids)
        latency = canonical["conditional_log_enrichment_bits"]
        rows.append({
            "arm": arm, "run_id": run_id, "protocol_comparable": bool(block["stage3_input_config"]["num_epochs"] == 150),
            "P": canonical["l1_positive_hit_rate"],
            "N": canonical["l1_negative_hit_probability"],
            "C": cat["l3_collision"],
            "hard_er": canonical["l1_hard_er"],
            "l2_pos": canonical["positive_hit_rates_by_level"][1],
            "l3_pos": canonical["positive_hit_rates_by_level"][2],
            "l2_neg": canonical["negative_hit_probabilities_by_level"][1],
            "l3_neg": canonical["negative_hit_probabilities_by_level"][2],
            "enrich_bits": float(latency) if isinstance(latency, float) else None,
            "distinct_l2": int(cat["distinct_l2_prefixes"]),
            "distinct_l3": int(cat["distinct_l3_triples"]),
            "recall10": float(block["test_recall@10"]),
            "recall5": float(block["test_recall@5"]),
            "ndcg10": float(block["test_ndcg@10"]),
        })
    df = pd.DataFrame(rows)
    rng = np.random.default_rng(SEED)
    y = df["recall10"].to_numpy(dtype=float)
    result = {"schema": "genrec.issue308.corr/1", "n": len(df),
              "bootstrap": BOOTSTRAP, "permutation": PERMUTATION, "seed": SEED,
              "table": rows, "correlations": {}}
    for metric in METRICS:
        x = df[metric].to_numpy(dtype=float)
        if np.isnan(x).any():
            result["correlations"][metric] = {"status": "NA"}
            continue
        rho, p_asym = stats.spearmanr(x, y)
        r, _ = stats.pearsonr(x, y)
        count = 0
        for _ in range(PERMUTATION):
            permuted = rng.permutation(x)
            rho_perm, _ = stats.spearmanr(permuted, y)
            count += abs(rho_perm) >= abs(rho)
        p_perm = (count + 1) / (PERMUTATION + 1)
        boots = []
        n = len(x)
        for _ in range(BOOTSTRAP):
            index = rng.integers(0, n, n)
            rho_boot, _ = stats.spearmanr(x[index], y[index])
            if not np.isnan(rho_boot):
                boots.append(rho_boot)
        ci = [float(np.quantile(boots, 0.025)), float(np.quantile(boots, 0.975))]
        loo = []
        for index in range(n):
            keep = np.arange(n) != index
            rho_l, _ = stats.spearmanr(x[keep], y[keep])
            loo.append(float(rho_l))
        result["correlations"][metric] = {
            "spearman": float(rho), "spearman_p_asymptotic": float(p_asym),
            "spearman_p_permutation": float(p_perm), "spearman_ci95_bootstrap": ci,
            "pearson": float(r), "loo_spearman": loo,
            "loo_sign_stable": bool(all(v >= 0 for v in loo) or all(v <= 0 for v in loo)),
            "significant_permutation": bool(p_perm < 0.05)}
    (OUT / "CORR_N8.json").write_text(json.dumps(result, indent=1, default=str))
    print(f"n={len(df)}; permutation {PERMUTATION}, bootstrap {BOOTSTRAP}")
    print(f"{'metric':12s} {'rho':>7s} {'p_perm':>8s} {'CI95':>20s} {'pearson':>8s} {'LOO':>18s} stable")
    for metric in METRICS:
        record = result["correlations"][metric]
        if record.get("status") == "NA":
            print(f"{metric:12s} NA")
            continue
        lo = record["spearman_ci95_bootstrap"]
        loo = record["loo_spearman"]
        print(f"{metric:12s} {record['spearman']:+.3f} {record['spearman_p_permutation']:8.4f} "
              f"[{lo[0]:+.2f}, {lo[1]:+.2f}]".ljust(47)
              + f" {record['pearson']:+.3f} [{min(loo):+.2f}, {max(loo):+.2f}] "
              + ("yes" if record["loo_sign_stable"] else "no"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
