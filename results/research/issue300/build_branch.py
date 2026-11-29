"""Issue #300: the branch selection tables + the coefficient calibration (training graph only).

For every training anchor: K=4 extra positives selected by the co-occurrence order and K=4 by the
triangle-first order inside the same matched co-occurrence stratum (the #299 rules), plus 4 shared
extra negatives (the lowest-co-occurrence legal candidates outside both selections). The branch
coefficient is calibrated on one real pair batch: the branch's encoder gradient = 2 % of the
(reconstruction + native behaviour) encoder gradient.
Writes branch_table.npz and CALIBRATION_300.json.
"""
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

REPO = Path("/fs04/ar57/wenyu/GeneRec")
OUT = Path(__file__).resolve().parent
TREE = REPO / "stage2_RQ-VAE" / "baseline" / "TIGER_2018_beh_rq"
RUN = REPO / "results/stage2_RQ-VAE/_runs/stage2_dcb688995daf439fa1d4dbf6e7784253/TIGER_2018_beh_rq/result"
N_ITEMS = 9922
K_POS = 4
K_NEG = 4
SEED = 42
GAP = 0.02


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
    forward = sp.csr_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(N_ITEMS, N_ITEMS))
    forward.data[:] = 1.0
    und = (forward + forward.T)
    und.data[:] = 1.0
    und = und.tocsr()
    degree = np.asarray(und.sum(axis=1)).ravel()
    neigh = [set(und.indices[und.indptr[i]:und.indptr[i + 1]].tolist()) for i in range(N_ITEMS)]
    quantiles = np.quantile(degree[degree > 0], [0.25, 0.5, 0.75])
    deg_bucket = np.digitize(degree, quantiles)

    anchors = sorted(observed)
    index = {anchor: row for row, anchor in enumerate(anchors)}
    pos_cooc = np.full((len(anchors), K_POS), -1, dtype=np.int64)
    pos_topo = np.full((len(anchors), K_POS), -1, dtype=np.int64)
    negatives = np.full((len(anchors), K_NEG), -1, dtype=np.int64)
    covered = 0
    for anchor in anchors:
        row = index[anchor]
        pool = [j for j in neigh[anchor] if j not in observed[anchor]]
        if not pool:
            continue
        features = []
        for item in pool:
            count = multiplicity.get((anchor, item), 0) + multiplicity.get((item, anchor), 0)
            cn = len(neigh[anchor] & neigh[item])
            triangle = 1 if cn > 0 else 0
            degree_gap = abs(int(deg_bucket[anchor]) - int(deg_bucket[item]))
            features.append((count, triangle, degree_gap, -min(cn, 3), item))
        cooc_order = sorted(features, key=lambda f: (-f[0], f[2], f[3], f[4]))
        topo_order = sorted(features, key=lambda f: (-f[0], -f[1], f[2], f[3], f[4]))
        picked_cooc = [f[4] for f in cooc_order[:K_POS]]
        picked_topo = [f[4] for f in topo_order[:K_POS]]
        chosen = set(picked_cooc) | set(picked_topo)
        neg_pool = [f for f in cooc_order if f[4] not in chosen]
        picked_neg = [f[4] for f in neg_pool[-K_NEG:]] if len(neg_pool) >= K_NEG else []
        if len(picked_cooc) < K_POS or len(picked_topo) < K_POS or len(picked_neg) < K_NEG:
            continue
        pos_cooc[row] = picked_cooc
        pos_topo[row] = picked_topo
        negatives[row] = picked_neg
        covered += 1
    anchor_arr = np.array(anchors, dtype=np.int64)
    np.savez_compressed(OUT / "branch_table.npz", anchors=anchor_arr,
                        pos_cooc=pos_cooc, pos_topo=pos_topo, negatives=negatives)
    print("covered anchors", covered, "/", len(anchors), flush=True)

    # the calibration: the branch's encoder gradient = 2 % of main
    sys.path.insert(0, str(TREE))
    spec = importlib.util.spec_from_file_location("r300_train", TREE / "train_rqvae.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules["r300_train"] = module
    spec.loader.exec_module(module)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    embeddings = module.maybe_apply_pca(module.load_embeddings(module.EMBEDDING_FILE), module.PCA_DIM, module.SEED)
    all_emb = torch.from_numpy(embeddings)
    model = module.RQVAE(module._tokenizer_config(), in_dim=embeddings.shape[1]).to(device)
    state = torch.load(RUN / "rqvae_best.pth", map_location=device)
    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]
    model.load_state_dict(state)
    raw = model
    rng = np.random.default_rng(SEED)
    valid_anchors = anchor_arr[pos_cooc[:, 0] >= 0]
    pick = rng.choice(len(valid_anchors), size=2048, replace=False)
    source_ids = torch.from_numpy(valid_anchors[pick])
    target_ids = torch.from_numpy(pairs[rng.integers(0, len(pairs), size=2048), 1])
    rows = np.array([index[int(a)] for a in valid_anchors[pick]])
    pos = torch.from_numpy(pos_topo[rows])
    neg = torch.from_numpy(negatives[rows])
    pair_batch = all_emb[torch.cat((source_ids, target_ids))].to(device)
    residuals = module._residuals_with_trace(raw, pair_batch)
    anchor_latent = residuals[0][:2048]
    candidate_ids = torch.cat((pos, neg), dim=1).reshape(-1)
    cand = raw.encoder(all_emb[candidate_ids].to(device)).reshape(2048, 2 * K_POS, -1)
    temperature = module.BEHAVIOR_TEMPERATURE
    logits = -torch.cdist(anchor_latent, cand) / temperature
    pos_logits = logits[:, :K_POS]
    branch_loss = -(torch.logsumexp(pos_logits, dim=1) - torch.logsumexp(logits, dim=1)).mean()
    reconstruction, quant_loss, _, _ = model(pair_batch)
    main_loss, _ = raw.compute_loss(pair_batch, reconstruction, quant_loss)
    behavior = module.behavior_contrastive_loss(residuals, source_ids.to(device), target_ids.to(device))
    main_loss = main_loss + 0.2 * behavior

    def enc_grad(loss):
        raw.zero_grad(set_to_none=True)
        loss.backward(retain_graph=True)
        return torch.cat([p.grad.detach().reshape(-1) for p in raw.encoder.parameters() if p.grad is not None])

    g_main = torch.linalg.vector_norm(enc_grad(main_loss))
    g_branch = torch.linalg.vector_norm(enc_grad(branch_loss))
    lam = float(GAP * g_main / g_branch) if float(g_branch) > 0 else 0.0
    stats = {
        "schema": "genrec.issue300.branch/1",
        "anchors_total": int(len(anchor_arr)), "covered": int(covered),
        "k_pos": K_POS, "k_neg": K_NEG, "seed": SEED,
        "lambda": lam, "gradient_budget": GAP,
        "encoder_grad_main": float(g_main), "encoder_grad_branch": float(g_branch),
        "table_sha256": __import__("hashlib").sha256((OUT / "branch_table.npz").read_bytes()).hexdigest(),
    }
    (OUT / "CALIBRATION_300.json").write_text(json.dumps(stats, indent=1, sort_keys=True) + "\n")
    print(json.dumps(stats, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
