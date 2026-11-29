"""Issue #292: near-tie L1 code resolution by the conditional BFS curvature percentile.

Re-exports the frozen `TIGER_2018_beh_rq` checkpoint's SID (K1 identity), then for items whose
nearest two L1 codes differ by <= tau (frozen from the training gap distribution) chooses between
those two codes by a curvature-affinity score:

  score(i, c) = mean over the undirected training neighbours j of i with native L1 code c
                of the pair (i, j) conditional percentile p (weights_2018.npz, w = 0.75 + 0.5 p)

direction HIGHER (#291 BFS study AUC 0.6962). Both candidate codes need at least one defined
neighbour score; missing or tied scores keep the native code. L2/L3 are recomputed from the final
L1 residual with the frozen argmin rule. No gradients, no training.

Controls written by the same rule: the conditional co-occurrence count score, and the within-cell
shuffled curvature percentiles (seed 42).

Writes `sid_native.json` (the re-export), `sid_candidate.json`, `sid_cooc.json`, `sid_shuffled.json`
and `EXPORT_292.json`.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

REPO = Path("/fs04/ar57/wenyu/GeneRec")
OUT = Path(__file__).resolve().parent
TREE = REPO / "stage2_RQ-VAE" / "baseline" / "TIGER_2018_beh_rq"
RUN = REPO / "results/stage2_RQ-VAE/_runs/stage2_dcb688995daf439fa1d4dbf6e7784253/TIGER_2018_beh_rq/result"
N_ITEMS = 9922
SEED = 42
TAU_QUANTILE = 0.20          # pre-registered: tau = the 20th percentile of the training gap distribution
WEIGHTS = REPO / "results/research/issue291/weights_2018.npz"


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_model():
    sys.path.insert(0, str(TREE))
    spec = importlib.util.spec_from_file_location("r292_train", TREE / "train_rqvae.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules["r292_train"] = module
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
    return module, model, encoded, device


def chain(encoded, codebooks):
    """The frozen argmin residual chain; returns the per-level indices [N, 3]."""
    indices = []
    residual = encoded
    for level in range(3):
        cost = (residual.pow(2).sum(1, keepdim=True)
                - 2 * residual @ codebooks[level].t()
                + codebooks[level].pow(2).sum(1, keepdim=True).t())
        index = torch.argmin(cost, dim=-1)
        indices.append(index)
        residual = residual - codebooks[level][index]
    return torch.stack(indices, dim=1)


def write_sid(triples: np.ndarray, path: Path) -> str:
    """The frozen writer's layout: item -> [l1, l2, l3, 768 + duplicate index]."""
    groups: dict[tuple, list[int]] = {}
    for item in range(N_ITEMS):
        groups.setdefault(tuple(int(v) for v in triples[item]), []).append(item)
    payload = {}
    for triple, members in groups.items():
        for offset, item in enumerate(sorted(members)):
            payload[str(item)] = [triple[0], triple[1], triple[2], 768 + offset]
    payload = dict(sorted(payload.items(), key=lambda kv: int(kv[0])))
    path.write_text(json.dumps(payload) + "\n")
    return sha(path)


def main() -> int:
    module, model, encoded, device = load_model()
    codebooks = [layer.get_code_embs().detach() for layer in model.rq.vq_layers]

    native = json.loads((RUN / "item_sids.json").read_text())
    native_triples = np.array([native[str(i)][:3] for i in range(N_ITEMS)], dtype=np.int64)

    reexport = chain(encoded, codebooks).cpu().numpy()
    identity = bool(np.array_equal(reexport, native_triples))
    print("K1 identity:", identity, flush=True)

    # the L1 gap distribution over the training catalogue
    residual1 = encoded
    cost1 = (residual1.pow(2).sum(1, keepdim=True)
             - 2 * residual1 @ codebooks[0].t()
             + codebooks[0].pow(2).sum(1, keepdim=True).t())
    top2 = torch.topk(cost1, k=2, dim=1, largest=False).values.cpu().numpy()
    gap = top2[:, 1] - top2[:, 0]
    tau = float(np.quantile(gap, TAU_QUANTILE))
    eligible = gap <= tau
    print("tau", tau, "eligible", int(eligible.sum()), flush=True)

    # the training graph and the native L1 snapshot
    frame = pd.read_parquet(REPO / "results/stage0_build_parquet_2018/train.parquet",
                            columns=["seen_history", "target"])
    rows = []
    for history, target in zip(frame["seen_history"].to_numpy(), frame["target"].to_numpy()):
        if history is None or len(history) == 0 or target is None:
            continue
        rows.append((int(history[-1]), int(target)))
    pairs = np.asarray(rows, dtype=np.int64)
    undirected = {}
    for a, b in pairs:
        undirected.setdefault(int(a), set()).add(int(b))
        undirected.setdefault(int(b), set()).add(int(a))
    native_l1 = {int(item): int(triple[0]) for item, triple in enumerate(native_triples)}

    table = np.load(WEIGHTS)
    order = np.argsort(table["key"], kind="stable")
    keys = table["key"][order]
    weights = table["weight"][order]
    percentile = 2.0 * (weights - 0.75)          # w = 0.75 + 0.5 p  =>  p = 2 (w - 0.75)

    def pair_percentile(i: int, j: int) -> float:
        lo, hi = (i, j) if i < j else (j, i)
        key = lo * N_ITEMS + hi
        position = int(np.searchsorted(keys, key))
        if position < len(keys) and keys[position] == key:
            value = float(percentile[position])
            if np.isfinite(value):
                return value
        return float("nan")

    def scores_for(item: int, codes: list[int], mode: str) -> list[float]:
        neighbours = undirected.get(item, set())
        values = []
        for code in codes:
            members = [j for j in neighbours if native_l1.get(j) == code]
            if mode == "curvature":
                collected = [pair_percentile(item, j) for j in members]
                collected = [v for v in collected if np.isfinite(v)]
            elif mode == "cooc":
                collected = [1.0 for _ in members]        # the conditional co-occurrence count
            else:
                raise ValueError(mode)
            values.append(float(np.mean(collected)) if collected else float("nan"))
        return values

    candidates = {}
    for item in range(N_ITEMS):
        if not eligible[item]:
            candidates[item] = int(native_triples[item, 0])
            continue
        row = cost1[item]
        top = torch.topk(row, k=2, largest=False).indices.cpu().tolist()
        scores = scores_for(item, top, "curvature")
        if not all(np.isfinite(scores)) or scores[0] == scores[1]:
            candidates[item] = int(native_triples[item, 0])
        else:
            candidates[item] = int(top[0] if scores[0] > scores[1] else top[1])

    # the controls
    def control_channels(mode: str):
        chosen = {}
        for item in range(N_ITEMS):
            if not eligible[item]:
                chosen[item] = int(native_triples[item, 0])
                continue
            top = torch.topk(cost1[item], k=2, largest=False).indices.cpu().tolist()
            scores = scores_for(item, top, mode)
            if not all(np.isfinite(scores)) or scores[0] == scores[1]:
                chosen[item] = int(native_triples[item, 0])
            else:
                chosen[item] = int(top[0] if scores[0] > scores[1] else top[1])
        return chosen

    cooc = control_channels("cooc")

    # the within-cell shuffled curvature: permute p within each cell of the weights table
    rng = np.random.default_rng(SEED)
    shuffled_percentile = percentile.copy()
    cell = table["cell"][order]
    for cell_id in np.unique(cell, axis=0):
        members = np.flatnonzero(np.all(cell == cell_id, axis=1))
        if len(members) > 1:
            shuffled_percentile[members] = percentile[members][rng.permutation(len(members))]

    def pair_percentile_shuffled(i: int, j: int) -> float:
        lo, hi = (i, j) if i < j else (j, i)
        key = lo * N_ITEMS + hi
        position = int(np.searchsorted(keys, key))
        if position < len(keys) and keys[position] == key:
            value = float(shuffled_percentile[position])
            if np.isfinite(value):
                return value
        return float("nan")

    def shuffled_scores(item: int, codes: list[int]) -> list[float]:
        values = []
        for code in codes:
            members = [j for j in undirected.get(item, set()) if native_l1.get(j) == code]
            collected = [pair_percentile_shuffled(item, j) for j in members]
            collected = [v for v in collected if np.isfinite(v)]
            values.append(float(np.mean(collected)) if collected else float("nan"))
        return values

    shuffled = {}
    for item in range(N_ITEMS):
        if not eligible[item]:
            shuffled[item] = int(native_triples[item, 0])
            continue
        top = torch.topk(cost1[item], k=2, largest=False).indices.cpu().tolist()
        scores = shuffled_scores(item, top)
        if not all(np.isfinite(scores)) or scores[0] == scores[1]:
            shuffled[item] = int(native_triples[item, 0])
        else:
            shuffled[item] = int(top[0] if scores[0] > scores[1] else top[1])

    def rebuild(chosen_l1: dict[int, int]) -> np.ndarray:
        triples = native_triples.copy()
        for item in range(N_ITEMS):
            triples[item, 0] = chosen_l1[item]
        # the residual chain from the final L1 choice
        index1 = torch.from_numpy(triples[:, 0]).to(device)
        residual = encoded - codebooks[0][index1]
        index2 = torch.argmin((residual.pow(2).sum(1, keepdim=True)
                               - 2 * residual @ codebooks[1].t()
                               + codebooks[1].pow(2).sum(1, keepdim=True).t()), dim=-1)
        residual = residual - codebooks[1][index2]
        index3 = torch.argmin((residual.pow(2).sum(1, keepdim=True)
                               - 2 * residual @ codebooks[2].t()
                               + codebooks[2].pow(2).sum(1, keepdim=True).t()), dim=-1)
        triples[:, 1] = index2.cpu().numpy()
        triples[:, 2] = index3.cpu().numpy()
        return triples

    native_native = rebuild({i: int(native_triples[i, 0]) for i in range(N_ITEMS)})
    identity_chain = bool(np.array_equal(native_native, native_triples))

    shas = {}
    for name, chosen, triples in (("native", {i: int(native_triples[i, 0]) for i in range(N_ITEMS)}, native_native),
                                  ("candidate", candidates, None),
                                  ("cooc", cooc, None),
                                  ("shuffled", shuffled, None)):
        if triples is None:
            triples = rebuild(chosen)
        shas[name] = write_sid(triples, OUT / f"sid_{name}.json")

    changed = {name: int(sum(1 for i in range(N_ITEMS) if chosen[i] != int(native_triples[i, 0])))
               for name, chosen in (("candidate", candidates), ("cooc", cooc), ("shuffled", shuffled))}
    stats = {
        "schema": "genrec.issue292.export/1",
        "checkpoint": str(RUN / "rqvae_best.pth"), "checkpoint_sha256": sha(RUN / "rqvae_best.pth"),
        "native_sid": str(RUN / "item_sids.json"), "native_sid_sha256": sha(RUN / "item_sids.json"),
        "tau_quantile": TAU_QUANTILE, "tau": tau,
        "eligible": int(eligible.sum()),
        "changed": changed,
        "identity_code_level": identity, "identity_chain": identity_chain,
        "gap_quantiles": {str(q): float(np.quantile(gap, q)) for q in (0.0, 0.1, 0.2, 0.5, 0.9, 1.0)},
        "sid_sha256": shas,
    }
    (OUT / "EXPORT_292.json").write_text(json.dumps(stats, indent=1, sort_keys=True) + "\n")
    print(json.dumps({k: stats[k] for k in ("identity_code_level", "identity_chain", "tau", "eligible",
                                            "changed", "sid_sha256")}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
