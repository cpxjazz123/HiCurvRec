"""Issue #316: the prior-residual arm — real vs permuted vs the pure prior."""
from __future__ import annotations

import importlib.util
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch

REPO = Path(".").resolve()
OUT = Path(__file__).resolve().parent
TREE = REPO / "stage2_RQ-VAE" / "TIGER_2018_auxC2_rq"
RUN = "stage2_55578f886eb54033b98b557439043080"
ARM = "TIGER_2018_auxC2_rq"
REFERENCE_SID = REPO / "results/stage2_RQ-VAE/_runs/stage2_dcb688995daf439fa1d4dbf6e7784253/TIGER_2018_beh_rq/result/item_sids.json"
N_ITEMS = 9922
SEED = 42
BOOTSTRAP = 2000


def load_module():
    if str(TREE) not in sys.path:
        sys.path.insert(0, str(TREE))
    spec = importlib.util.spec_from_file_location("r317_eval", TREE / "train_rqvae.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules["r317_eval"] = module
    spec.loader.exec_module(module)
    return module


def load_pairs(path: Path):
    frame = pq.read_table(path, columns=["user", "seen_history", "target"]).to_pylist()
    users, anchors, targets, lengths = [], [], [], []
    for row in frame:
        history = row["seen_history"]
        if history is None or len(history) == 0 or row["target"] is None:
            continue
        users.append(int(row["user"])); anchors.append(int(history[-1]))
        targets.append(int(row["target"])); lengths.append(int(len(history)))
    return (np.array(users), np.array(anchors), np.array(targets, dtype=np.int64),
            np.array(lengths))


def metrics(rank: np.ndarray) -> dict:
    return {"top1": float((rank < 1).mean()), "top3": float((rank < 3).mean()),
            "top5": float((rank < 5).mean()), "top10": float((rank < 10).mean()),
            "mrr": float((1.0 / (rank + 1.0)).mean()), "mean_rank": float(rank.mean())}


def ranks_from(logits: np.ndarray, legal: np.ndarray, labels: np.ndarray) -> np.ndarray:
    logits = np.where(legal, logits, -1e9)
    return np.array([int((row > row[labels[i]]).sum()) for i, row in enumerate(logits)])


def main() -> int:
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    module = load_module()
    embeddings = module.maybe_apply_pca(module.load_embeddings(module.EMBEDDING_FILE),
                                        module.PCA_DIM, module.SEED)
    all_emb = torch.from_numpy(embeddings)
    users, anchors, targets, lengths = load_pairs(
        REPO / "results/stage0_build_parquet_2018/valid.parquet")
    raw = json.loads(REFERENCE_SID.read_text())
    ref_l1 = np.array([raw[str(i)][0] for i in range(N_ITEMS)], dtype=np.int64)
    ref_l2 = np.array([raw[str(i)][1] for i in range(N_ITEMS)], dtype=np.int64)
    legal = np.zeros((256, 256), dtype=bool)
    for item in range(N_ITEMS):
        legal[ref_l1[item], ref_l2[item]] = True
    report = {"schema": "genrec.issue317.eval/1", "run_id": RUN, "seed": SEED}
    label_l1 = ref_l1[targets]
    label_l2 = ref_l2[targets]
    prior_logits = module._AUX["log_prior"].numpy()[label_l1]
    prior_rank = ranks_from(prior_logits, legal[label_l1], label_l2)
    report["prior"] = metrics(prior_rank)
    result = REPO / "results/stage2_RQ-VAE/_runs" / RUN / ARM / "result"
    report["sid"] = {"path": str(result / "item_sids.json"),
                     "sha256": __import__("hashlib").sha256((result / "item_sids.json").read_bytes()).hexdigest()}
    model = module.RQVAE(module._tokenizer_config(), in_dim=embeddings.shape[1]).to(device)
    state = torch.load(result / "rqvae_best.pth", map_location=device, weights_only=False)
    model.load_state_dict(state.get("state_dict", state))
    model.eval()
    head = module._AuxHead(in_dim=module.CODEBOOK_DIM).to(device)
    head.load_state_dict(torch.load(result / "aux_head.pth", map_location=device))
    head.eval()
    rng = np.random.default_rng(SEED)
    strata = defaultdict(list)
    for index in range(len(targets)):
        strata[(int(label_l1[index]), int(lengths[index]))].append(index)
    donor = np.arange(len(targets))
    for key, members in strata.items():
        members = np.array(members)
        if len(members) < 2:
            continue
        donor[members] = members[rng.permutation(len(members))]
    with torch.no_grad():
        h_real = model.encoder(all_emb[torch.from_numpy(anchors)].to(device))
        h_perm = model.encoder(all_emb[torch.from_numpy(anchors[donor])].to(device))
        def head_logits(h):
            with torch.no_grad():
                return (head(h, torch.from_numpy(label_l1).to(device))
                        + module._AUX["log_prior"][torch.from_numpy(label_l1)].to(device)
                        ).detach().float().cpu().numpy()
    real_rank = ranks_from(head_logits(h_real), legal[label_l1], label_l2)
    perm_rank = ranks_from(head_logits(h_perm), legal[label_l1], label_l2)
    report["real"] = metrics(real_rank)
    report["permuted"] = metrics(perm_rank)
    entry = report["real"]
    # paired differences: real vs permuted (rank and MRR), real vs prior (MRR)
    user_index = {user: np.where(users == user)[0] for user in np.unique(users)}
    real_mrr = 1.0 / (real_rank + 1.0)
    perm_mrr = 1.0 / (perm_rank + 1.0)
    prior_mrr = 1.0 / (prior_rank + 1.0)
    def boot(diff):
        draws = []
        r = np.random.default_rng(SEED)
        for _ in range(BOOTSTRAP):
            drawn = r.choice(list(user_index), len(user_index), replace=True)
            idx = np.concatenate([user_index[u] for u in drawn])
            draws.append(float(diff[idx].mean()))
        return [float(np.quantile(draws, 0.025)), float(np.quantile(draws, 0.975))]
    mrr_gain_perm = real_mrr - perm_mrr
    mrr_gain_prior = real_mrr - prior_mrr
    report["mrr_gain_real_minus_perm"] = {"value": float(mrr_gain_perm.mean()),
                                          "ci95": boot(mrr_gain_perm)}
    report["mrr_gain_real_minus_prior"] = {"value": float(mrr_gain_prior.mean()),
                                           "ci95": boot(mrr_gain_prior)}
    report["top1_prediction_changed"] = float((real_rank != perm_rank).mean())
    # SID metrics (the #277 evaluator) + occupancy
    sys.path.insert(0, str(REPO))
    from tools.issue252 import layer_metrics as lm
    from tools.issue252.final_evaluation import load_sid
    sid = json.loads((result / "item_sids.json").read_text())
    tokens = np.array([sid[str(i)][:3] for i in range(N_ITEMS)], dtype=np.int64)
    occupancy = {}
    for level in range(3):
        counts = Counter(tokens[:, level].tolist())
        values = np.array(sorted(counts.values(), reverse=True))
        occupancy[level] = {"distinct": len(counts), "max_share": float(values.max() / len(tokens))}
    examples = pq.read_table(REPO / "results/stage0_build_parquet_2018/valid.parquet",
                             columns=["history", "seen_history", "target"]).to_pylist()
    canonical = lm.validation_metrics(load_sid(result / "item_sids.json", N_ITEMS, (256, 256, 256)), examples)
    catalogue = lm.catalogue_metrics(load_sid(result / "item_sids.json", N_ITEMS, (256, 256, 256)))
    report["sid_metrics"] = {"P": float(canonical["l1_positive_hit_rate"]),
                             "N": float(canonical["l1_negative_hit_probability"]),
                             "C": float(catalogue["l3_collision"]),
                             "l2_pos": float(canonical["positive_hit_rates_by_level"][1])}
    report["occupancy"] = occupancy
    (OUT / "EVAL_317.json").write_text(json.dumps(report, indent=1, default=str))
    print(json.dumps(report, indent=1, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
