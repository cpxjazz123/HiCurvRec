"""Issue #332: the budget-matched random-replacement table (starting from the #304 unweighted table)."""
from __future__ import annotations

import importlib.util
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch

REPO = Path(".").resolve()
OUT = Path(__file__).resolve().parent
TREE = REPO / "stage2_RQ-VAE" / "baseline" / "TIGER_2018_beh_rq"
RUN = REPO / "results/stage2_RQ-VAE/_runs/stage2_dcb688995daf439fa1d4dbf6e7784253/TIGER_2018_beh_rq/result"
B_SID = REPO / "results/stage2_RQ-VAE/_runs/stage2_f426afd915a4471f806cdadb04cf52d9/TIGER_2018_brco_rq/result/item_sids.json"
WEIGHTS = REPO / "results/research/issue330/weights_2018_w.npz"
RANDOM_SEED = 20261130
UNWEIGHTED_TABLE = REPO / "results/research/issue304/branch_table304.npz"
N_ITEMS = 9922
K_POS = 4
K_NEG = 4


def main() -> int:
    frame = pd.read_parquet(REPO / "results/stage0_build_parquet_2018/train.parquet",
                            columns=["seen_history", "target"])
    pairs = []
    for history, target in zip(frame["seen_history"].to_numpy(), frame["target"].to_numpy()):
        if history is None or len(history) == 0 or target is None:
            continue
        pairs.append((int(history[-1]), int(target)))
    pairs = np.asarray(pairs, dtype=np.int64)
    multiplicity = Counter(map(tuple, pairs.tolist()))
    observed: dict[int, set] = {}
    for a, t in pairs:
        observed.setdefault(int(a), set()).add(int(t))
    b_sid = json.loads(B_SID.read_text())
    b_l1 = np.array([b_sid[str(i)][0] for i in range(N_ITEMS)], dtype=np.int64)

    # the B checkpoint's L1 distances and soft assignments
    sys.path.insert(0, str(TREE))
    spec = importlib.util.spec_from_file_location("r304_train", TREE / "train_rqvae.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules["r304_train"] = module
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
        nearest = d2.min(dim=1).values
        temperature = float(nearest.median())
        soft = torch.softmax(-d2 / temperature, dim=1).cpu().numpy()
    soft_pair_floor = (soft[:, None, :] * 0).sum(0)  # placeholder to keep the shapes visible
    print("temperature", temperature, flush=True)

    forward = sp.csr_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(N_ITEMS, N_ITEMS))
    forward.data[:] = 1.0
    und = (forward + forward.T)
    und.data[:] = 1.0
    und = und.tocsr()
    degree = np.asarray(und.sum(axis=1)).ravel()
    neigh = [set(und.indices[und.indptr[i]:und.indptr[i + 1]].tolist()) for i in range(N_ITEMS)]
    quantiles = np.quantile(degree[degree > 0], [0.25, 0.5, 0.75])
    deg_bucket = np.digitize(degree, quantiles)

    table = np.load(WEIGHTS)
    order = np.argsort(table["key"], kind="stable")
    keys = table["key"][order]
    percentile = 2.0 * (table["weight"][order] - 0.75)

    def pair_percentile(i: int, j: int) -> float:
        lo, hi = (i, j) if i < j else (j, i)
        key = lo * N_ITEMS + hi
        position = int(np.searchsorted(keys, key))
        if position < len(keys) and keys[position] == key:
            value = float(percentile[position])
            if np.isfinite(value):
                return value
        return float("nan")

    def difficulty(i: int, j: int) -> float:
        overlap = float(np.minimum(soft[i], soft[j]).sum())
        return 1.0 - overlap

    anchors = sorted(observed)
    unweighted = np.load(UNWEIGHTED_TABLE)
    unweighted_anchors = unweighted["anchors"].tolist()
    unweighted_pos = np.full((len(anchors), K_POS), -1, dtype=np.int64)
    for row, anchor in enumerate(anchors):
        position = None
        try:
            position = unweighted_anchors.index(int(anchor))
        except ValueError:
            position = None
        if position is not None:
            unweighted_pos[row] = unweighted["pos_curv"][position]
    rand_fallbacks = [0, 0]
    pos_cooc = np.full((len(anchors), K_POS), -1, dtype=np.int64)
    pos_curv = np.full((len(anchors), K_POS), -1, dtype=np.int64)
    pos_rand = np.full((len(anchors), K_POS), -1, dtype=np.int64)
    negatives = np.full((len(anchors), K_NEG), -1, dtype=np.int64)
    difficulty_rows = []
    covered = 0
    for row, anchor in enumerate(anchors):
        missed = [t for t in observed[anchor] if int(b_l1[anchor]) != int(b_l1[t])]
        if not missed:
            continue
        pool = [j for j in neigh[anchor] if j not in observed[anchor]]
        if len(pool) < K_NEG:
            continue
        features = []
        for item in missed:
            count = multiplicity.get((anchor, item), 0) + multiplicity.get((item, anchor), 0)
            cn = len(neigh[anchor] & neigh[item])
            degree_gap = abs(int(deg_bucket[anchor]) - int(deg_bucket[item]))
            features.append((count, degree_gap, -min(cn, 3), difficulty(anchor, item), item))
        values = [f[3] for f in features]
        low, high = np.quantile(values, [1 / 3, 2 / 3])
        strata = {0: [], 1: [], 2: []}
        for f in features:
            bucket = 0 if f[3] <= low else (1 if f[3] <= high else 2)
            strata[bucket].append(f)
        # round-robin across the strata; inside a stratum the signal decides
        cooc_choice, curv_choice = [], []
        cursors = {0: 0, 1: 0, 2: 0}
        orders = {}
        for bucket in (0, 1, 2):
            cooc_orders = sorted(strata[bucket], key=lambda f: (-f[0], f[1], f[2], f[4]))
            curv_orders = sorted(strata[bucket], key=lambda f: (-f[0], -(pair_percentile(anchor, f[4])
                                                                       if np.isfinite(pair_percentile(anchor, f[4])) else -1.0),
                                                             f[1], f[2], f[4]))
            orders[bucket] = (cooc_orders, curv_orders)
        slot_buckets = []
        for _ in range(K_POS):
            for bucket in (0, 1, 2):
                if len(cooc_choice) >= K_POS:
                    break
                cooc_orders, curv_orders = orders[bucket]
                if cursors[bucket] < len(cooc_orders):
                    cooc_choice.append(cooc_orders[cursors[bucket]][4])
                    curv_choice.append(curv_orders[cursors[bucket]][4])
                    slot_buckets.append(bucket)
                cursors[bucket] += 1
        while len(cooc_choice) < K_POS:
            cooc_choice.append(cooc_choice[-1])
            curv_choice.append(curv_choice[-1])
            slot_buckets.append(slot_buckets[-1])
        # issue #332: the budget-matched random control.  Starting from the #304 unweighted table,
        # at each slot where the weighted table changed, draw a random in-stratum candidate (a fixed
        # seed, no curvature ordering).  Exhausted strata fall back to the weighted choice (logged).
        rand_choice = [int(x) for x in curv_choice]
        rng = np.random.default_rng(RANDOM_SEED + row)
        for slot, bucket in enumerate(slot_buckets[:K_POS]):
            base = int(unweighted_pos[row][slot]) if unweighted_pos[row][slot] >= 0 else -1
            if base == int(curv_choice[slot]):
                continue
            rand_pool = [f[4] for f in orders[bucket][0]
                        if f[4] not in rand_choice and f[4] != base]
            if not rand_pool:
                rand_pool = [f[4] for f in orders[bucket][0]]
                rand_fallbacks[0] += 1
            if rand_pool:
                rand_choice[slot] = int(rand_pool[int(rng.integers(0, len(rand_pool)))])
            else:
                rand_fallbacks[1] += 1
        neg_features = []
        for item in pool:
            count = multiplicity.get((anchor, item), 0) + multiplicity.get((item, anchor), 0)
            cn = len(neigh[anchor] & neigh[item])
            degree_gap = abs(int(deg_bucket[anchor]) - int(deg_bucket[item]))
            neg_features.append((count, degree_gap, -min(cn, 3), item))
        neg_order = sorted(neg_features, key=lambda f: (-f[0], f[1], f[2], f[3]))
        pos_cooc[row] = cooc_choice
        pos_curv[row] = curv_choice
        pos_rand[row] = rand_choice
        negatives[row] = [f[3] for f in neg_order[-K_NEG:]]
        difficulty_rows.append({"anchor": int(anchor), "candidates": len(features),
                                "difficulty_p33": float(low), "difficulty_p67": float(high),
                                "same_cooc": int(sum(1 for a, b in zip(cooc_choice, curv_choice) if a == b))})
        covered += 1
    anchor_arr = np.array(anchors, dtype=np.int64)
    np.savez_compressed(OUT / "branch_table332.npz", anchors=anchor_arr,
                        pos_cooc=pos_cooc, pos_curv=pos_rand, negatives=negatives,
                        pos_weighted=pos_curv)
    changed = int((pos_rand != pos_curv).sum())
    differ_from304 = int((pos_rand != unweighted_pos).sum())
    same = sum(r["same_cooc"] for r in difficulty_rows)
    stats = {"schema": "genrec.issue332.tables/1", "anchors": int(len(anchor_arr)),
             "covered": covered, "temperature": temperature,
             "changed_by_signal": same, "total_slots": covered * K_POS,
             "rand_changed_vs_weighted": changed,
             "rand_changed_vs_304": differ_from304,
             "rand_fallbacks_exhausted": rand_fallbacks[0],
             "rand_fallbacks_empty": rand_fallbacks[1],
             "table_sha256": __import__("hashlib").sha256((OUT / "branch_table332.npz").read_bytes()).hexdigest()}
    (OUT / "TABLES_332.json").write_text(json.dumps(stats, indent=1, sort_keys=True) + "\n")
    print(json.dumps(stats, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
