"""Issue #304: the two-arm evaluation with the difficulty-strata diagnostics."""
from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
import pandas as pd

sys.path.insert(0, ".")
from tools.issue252 import layer_metrics as lm
from tools.issue252.final_evaluation import load_sid

REPO = Path(".").resolve()
OUT = Path(__file__).resolve().parent
VALID = REPO / "results/stage0_build_parquet_2018/valid.parquet"
TREE = REPO / "stage2_RQ-VAE" / "baseline" / "TIGER_2018_beh_rq"
RUN = REPO / "results/stage2_RQ-VAE/_runs/stage2_dcb688995daf439fa1d4dbf6e7784253/TIGER_2018_beh_rq/result"
B_SID = REPO / "results/stage2_RQ-VAE/_runs/stage2_f426afd915a4471f806cdadb04cf52d9/TIGER_2018_brco_rq/result/item_sids.json"
N_ITEMS = 9922
BOOTSTRAP = 2000
SEED = 42


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def per_row(rows, examples):
    size = len(rows)
    prefixes = [[tuple(row[:level]) for row in rows] for level in (1, 2, 3)]
    counts = [Counter(values) for values in prefixes]
    positive, negative = [], []
    for example in examples:
        history, seen = list(example["history"]), list(example.get("seen_history", []))
        target = int(example["target"])
        if not history:
            continue
        anchor = int(history[-1])
        excluded = set(map(int, history)) | set(map(int, seen)) | {anchor, target}
        population = size - len(excluded)
        if population <= 0:
            continue
        positive.append(1.0 if prefixes[0][anchor] == prefixes[0][target] else 0.0)
        prefix = prefixes[0][anchor]
        remaining = counts[0][prefix] - sum(prefixes[0][item] == prefix for item in excluded)
        negative.append(remaining / population)
    return np.asarray(positive), np.asarray(negative)


def soft_assignments():
    sys.path.insert(0, str(TREE))
    spec = importlib.util.spec_from_file_location("r304_eval_train", TREE / "train_rqvae.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules["r304_eval_train"] = module
    spec.loader.exec_module(module)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    embeddings = module.maybe_apply_pca(module.load_embeddings(module.EMBEDDING_FILE), module.PCA_DIM, module.SEED)
    model = module.RQVAE(module._tokenizer_config(), in_dim=embeddings.shape[1]).to(device)
    state = torch.load(RUN / "rqvae_best.pth", map_location=device)
    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]
    model.load_state_dict(state)
    model.eval()
    with torch.no_grad():
        encoded = model.encoder(torch.from_numpy(embeddings).to(device))
        codebook = model.rq.vq_layers[0].get_code_embs()
        d2 = (encoded.pow(2).sum(1, keepdim=True) - 2 * encoded @ codebook.t()
              + codebook.pow(2).sum(1, keepdim=True).t())
        temperature = float(d2.min(dim=1).values.median())
        soft = torch.softmax(-d2 / temperature, dim=1).cpu().numpy()
    return soft


def main() -> int:
    runs = {
        "S1_cooc": REPO / "results/stage2_RQ-VAE/_runs/stage2_9288b97098fb41d1a70e239584705328/TIGER_2018_brS1_rq/result/item_sids.json",
        "S2_curv": REPO / "results/stage2_RQ-VAE/_runs/stage2_b8371e52b5074ee5805f559a563f2060/TIGER_2018_brS2_rq/result/item_sids.json",
        "H_hybrid": REPO / "results/stage2_RQ-VAE/_runs/stage2_50928a5028674541a4f42dca8c507c55/TIGER_2018_brH_rq/result/item_sids.json",
        "LM_lowmid": REPO / "results/stage2_RQ-VAE/_runs/stage2_f0539c1e65df4c46bab960e20e763d8b/TIGER_2018_brLM_rq/result/item_sids.json",
        "LH_lowhigh": REPO / "results/stage2_RQ-VAE/_runs/stage2_64407d56c4ee4e8c9c79146e3bc62115/TIGER_2018_brLH_rq/result/item_sids.json",
    }
    examples = pq.read_table(VALID, columns=["history", "seen_history", "target"]).to_pylist()
    rows = {name: load_sid(path, N_ITEMS, (256, 256, 256)) for name, path in runs.items()}
    b_sid = json.loads(B_SID.read_text())
    b_l1 = np.array([b_sid[str(i)][0] for i in range(N_ITEMS)], dtype=np.int64)
    per = {name: per_row(value, examples) for name, value in rows.items()}
    stats = {}
    for name in runs:
        canonical = lm.validation_metrics(rows[name], examples)
        cat = lm.catalogue_metrics(rows[name])
        stats[name] = {"P": float(canonical["l1_positive_hit_rate"]),
                       "N": float(canonical["l1_negative_hit_probability"]),
                       "C": float(cat["l3_collision"]),
                       "sid_sha256": sha(runs[name])}
    soft = soft_assignments()
    validation_edges = [(int(e["history"][-1]), int(e["target"])) for e in examples if e["history"]]
    missed = [(a, t) for a, t in validation_edges if int(b_l1[a]) != int(b_l1[t])]
    shared = [(a, t) for a, t in validation_edges if int(b_l1[a]) == int(b_l1[t])]
    difficulty_values = np.array([1.0 - float(np.minimum(soft[a], soft[t]).sum()) for a, t in missed])
    cut_low, cut_high = np.quantile(difficulty_values, [1 / 3, 2 / 3])
    diagnostics = {}
    for name in runs:
        repaired = np.array([int(rows[name][a][0]) == int(rows[name][t][0]) for a, t in missed])
        strata = {}
        for bucket, mask in (("low", difficulty_values <= cut_low),
                             ("mid", (difficulty_values > cut_low) & (difficulty_values <= cut_high)),
                             ("high", difficulty_values > cut_high)):
            members = repaired[mask]
            strata[bucket] = {"edges": int(mask.sum()),
                              "repair_rate": float(members.mean()) if len(members) else None}
        broken = int(sum(1 for a, t in shared if int(rows[name][a][0]) != int(rows[name][t][0])))
        diagnostics[name] = {"overall_repair": float(repaired.mean()) if len(repaired) else None,
                             "missed_edges": int(len(missed)),
                             "strata": strata,
                             "broken_shared": broken,
                             "shared_edges": int(len(shared)),
                             "broken_share": broken / len(shared) if shared else None}
    rng = np.random.default_rng(SEED)
    n = len(per["S1_cooc"][0])
    draws = rng.integers(0, n, size=(BOOTSTRAP, n))
    comparisons = {}
    for left, right in (("LM_lowmid", "S1_cooc"), ("LH_lowhigh", "S1_cooc"),
                        ("LM_lowmid", "H_hybrid"), ("LH_lowhigh", "H_hybrid"),
                        ("LM_lowmid", "S2_curv"), ("LH_lowhigh", "S2_curv")):
        dP = per[left][0][draws].mean(axis=1) - per[right][0][draws].mean(axis=1)
        dN = per[left][1][draws].mean(axis=1) - per[right][1][draws].mean(axis=1)
        comparisons[f"{left}_vs_{right}"] = {
            "dP": float(stats[left]["P"] - stats[right]["P"]),
            "dP_ci95": [float(np.quantile(dP, 0.025)), float(np.quantile(dP, 0.975))],
            "dN": float(stats[left]["N"] - stats[right]["N"]),
            "dN_ci95": [float(np.quantile(dN, 0.025)), float(np.quantile(dN, 0.975))],
            "dC": float(stats[left]["C"] - stats[right]["C"]),
        }
    comparison = comparisons["LM_lowmid_vs_S1_cooc"]
    def holm(pvalues, alpha=0.05):
        order = sorted(pvalues.items(), key=lambda kv: kv[1])
        m = len(order)
        out = {}
        rejected_so_far = True
        for index, (name, p) in enumerate(order):
            threshold = alpha / (m - index)
            rejected = rejected_so_far and p <= threshold
            out[name] = {"p": p, "threshold": threshold, "rejected": bool(rejected)}
            rejected_so_far = rejected
        return out
    pvalues = {}
    for arm in ("LM_lowmid", "LH_lowhigh"):
        diff = per[arm][0] - per["S1_cooc"][0]
        boot = diff[draws].mean(axis=1)
        pvalues[f"{arm}_vs_S1_P_up"] = float((boot <= 0).mean())
    verdict = {"holm_vs_S1": holm(pvalues),
               "LM_vs_S1": comparisons["LM_lowmid_vs_S1_cooc"],
               "LH_vs_S1": comparisons["LH_lowhigh_vs_S1_cooc"],
               "LM_vs_H": comparisons["LM_lowmid_vs_H_hybrid"],
               "LH_vs_H": comparisons["LH_lowhigh_vs_H_hybrid"],
               "LM_vs_S2": comparisons["LM_lowmid_vs_S2_curv"],
               "LH_vs_S2": comparisons["LH_lowhigh_vs_S2_curv"]}
    out = {"schema": "genrec.issue306.eval/1", "valid_sha256": sha(VALID),
           "evaluator": {"path": str(Path(lm.__file__)), "sha256": sha(Path(lm.__file__))},
           "stats": stats, "diagnostics": diagnostics, "comparison": comparison,
           "verdict": verdict, "bootstrap": BOOTSTRAP, "seed": SEED,
           "strata_cuts": [float(cut_low), float(cut_high)]}
    (OUT / "EVAL_306.json").write_text(json.dumps(out, indent=1, sort_keys=True) + "\n")
    print(json.dumps({"stats": {k: {kk: v[kk] for kk in ("P", "N", "C")} for k, v in stats.items()},
                      "comparisons": comparisons, "holm": verdict["holm_vs_S1"]}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
