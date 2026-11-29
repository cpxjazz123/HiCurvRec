"""Issue #318 part A: which history positions reach the aux head's input."""
from __future__ import annotations

import importlib.util
import json
import sys
from collections import defaultdict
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
    spec = importlib.util.spec_from_file_location("r318a", TREE / "train_rqvae.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules["r318a"] = module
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
    result = REPO / "results/stage2_RQ-VAE/_runs" / RUN / ARM / "result"
    model = module.RQVAE(module._tokenizer_config(), in_dim=embeddings.shape[1]).to(device)
    state = torch.load(result / "rqvae_best.pth", map_location=device, weights_only=False)
    model.load_state_dict(state.get("state_dict", state))
    model.eval()
    head = module._AuxHead(in_dim=module.CODEBOOK_DIM).to(device)
    head.load_state_dict(torch.load(result / "aux_head.pth", map_location=device))
    head.eval()
    # donors: matched anchor swap (same construction as #317's training donors)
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
    label_l1 = ref_l1[targets]
    label_l2 = ref_l2[targets]

    def ranks(h):
        with torch.no_grad():
            logits = head(h, torch.from_numpy(label_l1).to(device))
            logits = logits + module._AUX["log_prior"][torch.from_numpy(label_l1)].to(device)
            logits = logits.float().cpu().numpy()
        logits = np.where(legal[label_l1], logits, -1e9)
        return np.array([int((row > row[label_l2[i]]).sum()) for i, row in enumerate(logits)])

    with torch.no_grad():
        h_real = model.encoder(all_emb[torch.from_numpy(anchors)].to(device))
        h_anchor_swap = model.encoder(all_emb[torch.from_numpy(anchors[donor])].to(device))
    real_rank = ranks(h_real)
    swapped_rank = ranks(h_anchor_swap)
    # the earlier-history intervention cannot reach the aux input: the representation is a pure
    # function of the single anchor item, so it is bit-identical by construction.
    report = {"schema": "genrec.issue318.a/1", "rows": int(len(targets)), "seed": SEED,
              "aux_input": {"definition": "encoder output of the single last-history item (anchor)",
                            "earlier_positions_read": False,
                            "earlier_positions_reason": "the pair/anchor input is history[-1] only; "
                                                        "no earlier position enters the tensor"},
              "donor_changed": int((donor != np.arange(len(targets))).sum()),
              "real": {"top1": float((real_rank < 1).mean()),
                       "mrr": float((1.0 / (real_rank + 1.0)).mean())},
              "anchor_swap": {"top1": float((swapped_rank < 1).mean()),
                              "mrr": float((1.0 / (swapped_rank + 1.0)).mean())},
              "top1_changed_fraction": float((real_rank != swapped_rank).mean()),
              "classes": {"not_read": 0.0,
                          "vector_changed_ranking_unchanged": float((real_rank == swapped_rank).mean()),
                          "vector_changed_ranking_changed": float((real_rank != swapped_rank).mean())}}
    user_index = {user: np.where(users == user)[0] for user in np.unique(users)}
    rng2 = np.random.default_rng(SEED)
    real_mrr = 1.0 / (real_rank + 1.0)
    swap_mrr = 1.0 / (swapped_rank + 1.0)
    diff = real_mrr - swap_mrr
    draws = []
    for _ in range(BOOTSTRAP):
        drawn = rng2.choice(list(user_index), len(user_index), replace=True)
        idx = np.concatenate([user_index[u] for u in drawn])
        draws.append(float(diff[idx].mean()))
    report["mrr_diff_anchor_swap"] = {"value": float(diff.mean()),
                                      "ci95": [float(np.quantile(draws, 0.025)),
                                               float(np.quantile(draws, 0.975))]}
    (OUT / "ANALYSIS_318A.json").write_text(json.dumps(report, indent=1, default=str))
    print(json.dumps(report, indent=1, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
