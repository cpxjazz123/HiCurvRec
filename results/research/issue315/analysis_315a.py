"""Issue #315 part A: aux head vs the L1 prior and the permuted history representation."""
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
TREE = REPO / "stage2_RQ-VAE" / "TIGER_2018_auxS_rq"
ARMS = {"auxS": "stage2_9d8d038e731f4bca974c4c5092b2324d",
        "auxC": "stage2_35729a2592e74e58ab8b99f5e062b06a"}
REFERENCE_SID = REPO / "results/stage2_RQ-VAE/_runs/stage2_dcb688995daf439fa1d4dbf6e7784253/TIGER_2018_beh_rq/result/item_sids.json"
N_ITEMS = 9922
SEED = 42
BOOTSTRAP = 2000


def load_module():
    if str(TREE) not in sys.path:
        sys.path.insert(0, str(TREE))
    spec = importlib.util.spec_from_file_location("r315a", TREE / "train_rqvae.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules["r315a"] = module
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


def labels():
    raw = json.loads(REFERENCE_SID.read_text())
    l1 = np.array([raw[str(i)][0] for i in range(N_ITEMS)], dtype=np.int64)
    l2 = np.array([raw[str(i)][1] for i in range(N_ITEMS)], dtype=np.int64)
    legal = np.zeros((256, 256), dtype=bool)
    for item in range(N_ITEMS):
        legal[l1[item], l2[item]] = True
    return l1, l2, legal


def topk(rank: np.ndarray) -> dict:
    return {"top1": float((rank < 1).mean()), "top3": float((rank < 3).mean()),
            "top5": float((rank < 5).mean()), "top10": float((rank < 10).mean()),
            "mean_rank": float(rank.mean())}


def main() -> int:
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    module = load_module()
    embeddings = module.maybe_apply_pca(module.load_embeddings(module.EMBEDDING_FILE),
                                        module.PCA_DIM, module.SEED)
    all_emb = torch.from_numpy(embeddings)
    users, anchors, targets, lengths = load_pairs(
        REPO / "results/stage0_build_parquet_2018/valid.parquet")
    t_users, t_anchors, t_targets, t_lengths = load_pairs(
        REPO / "results/stage0_build_parquet_2018/train.parquet")
    ref_l1, ref_l2, legal = labels()
    report = {"schema": "genrec.issue315.a/1", "rows": int(len(targets)),
              "reference_sid_sha256": __import__("hashlib").sha256(REFERENCE_SID.read_bytes()).hexdigest(),
              "seed": SEED, "arms": {}}
    # frequency baseline from the training targets' (L1, L2) counts
    counts = Counter()
    for target in t_targets:
        counts[(int(ref_l1[target]), int(ref_l2[target]))] += 1
    per_l1 = defaultdict(list)
    for (l1, l2), count in counts.items():
        per_l1[l1].append((count, l2))
    majority = {}
    frequency_rank = {}
    for l1, values in per_l1.items():
        order = [l2 for _, l2 in sorted(values, reverse=True)]
        rank_map = {l2: position for position, l2 in enumerate(order)}
        frequency_rank[l1] = rank_map
        majority[l1] = order[0]
    freq_hits = np.array([int(ref_l2[t]) == majority[int(ref_l1[t])] for t in targets])
    freq_rank = np.array([frequency_rank[int(ref_l1[t])].get(int(ref_l2[t]), 255) for t in targets])
    report["frequency_baseline"] = topk(freq_rank)
    report["frequency_top1_matches_head"] = None
    # donor permutation within (target L1, history length) strata
    rng = np.random.default_rng(SEED)
    strata = defaultdict(list)
    for index in range(len(targets)):
        strata[(int(ref_l1[targets[index]]), int(lengths[index]))].append(index)
    donor = np.arange(len(targets))
    for key, members in strata.items():
        members = np.array(members)
        if len(members) < 2:
            continue
        donor[members] = members[rng.permutation(len(members))]
    report["permutation"] = {"strata": len(strata),
                             "changed_rows": int((donor != np.arange(len(targets))).sum())}
    user_index = {user: np.where(users == user)[0] for user in np.unique(users)}
    for name, run_id in ARMS.items():
        result = REPO / "results/stage2_RQ-VAE/_runs" / run_id / ("TIGER_2018_auxS_rq" if name == "auxS" else "TIGER_2018_auxC_rq") / "result"
        model = module.RQVAE(module._tokenizer_config(), in_dim=embeddings.shape[1]).to(device)
        state = torch.load(result / "rqvae_best.pth", map_location=device, weights_only=False)
        model.load_state_dict(state.get("state_dict", state))
        model.eval()
        head = module._AuxHead(in_dim=module.CODEBOOK_DIM).to(device)
        head.load_state_dict(torch.load(result / "aux_head.pth", map_location=device))
        head.eval()
        with torch.no_grad():
            h_real = model.encoder(all_emb[torch.from_numpy(anchors)].to(device))
            h_perm = model.encoder(all_emb[torch.from_numpy(anchors[donor])].to(device))
        def ranks(h):
            with torch.no_grad():
                logits = head(h, torch.from_numpy(ref_l1[targets]).to(device)).float().cpu().numpy()
            logits = np.where(legal[ref_l1[targets]], logits, -1e9)
            return np.array([int((row > row[ref_l2[targets[i]]]).sum())
                             for i, row in enumerate(logits)])
        real_rank = ranks(h_real)
        perm_rank = ranks(h_perm)
        entry = {"real": topk(real_rank), "permuted": topk(perm_rank),
                 "sid_sha256": __import__("hashlib").sha256((result / "item_sids.json").read_bytes()).hexdigest()}
        # per-sample prediction change and user-paired bootstrap of the Top-1 difference
        real_hits = (real_rank < 1).astype(float)
        perm_hits = (perm_rank < 1).astype(float)
        entry["top1_prediction_changed"] = float((real_rank != perm_rank).mean())
        rng2 = np.random.default_rng(SEED)
        diffs = []
        for _ in range(BOOTSTRAP):
            drawn = rng2.choice(list(user_index), len(user_index), replace=True)
            idx = np.concatenate([user_index[u] for u in drawn])
            diffs.append(float(real_hits[idx].mean() - perm_hits[idx].mean()))
        entry["top1_diff_real_minus_perm"] = float(real_hits.mean() - perm_hits.mean())
        entry["top1_diff_ci95"] = [float(np.quantile(diffs, 0.025)),
                                   float(np.quantile(diffs, 0.975))]
        entry["frequency_top1"] = float(freq_hits.mean())
        entry["real_minus_frequency_top1"] = float(real_hits.mean() - freq_hits.mean())
        report["arms"][name] = entry
        del model, head
        torch.cuda.empty_cache()
    report["frequency_top1_matches_head"] = report["arms"]["auxS"]["real"]["top1"] == report["arms"]["auxS"]["frequency_baseline"] if False else None
    (OUT / "ANALYSIS_315A.json").write_text(json.dumps(report, indent=1, default=str))
    print(json.dumps(report, indent=1, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
