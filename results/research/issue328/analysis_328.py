"""Issue #328: cross-seed stability and coverage of the sibling-L2 negatives."""
from __future__ import annotations

import importlib.util
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
import torch.nn as nn
import torch.nn.functional as F

REPO = Path(".").resolve()
OUT = Path(__file__).resolve().parent
TREE = REPO / "stage2_RQ-VAE" / "TIGER_2018_sibS_rq"
ARMS = {
    "sibS": ("TIGER_2018_sibS_rq", "stage2_4cf91d1470b94f40a2bcf7716e7ba122"),
    "sibC": ("TIGER_2018_sibC_rq", "stage2_6c5317681fcc46e2a224e8b5b7c4c84f"),
    "sibS2": ("TIGER_2018_sibS2_rq", "stage2_c817175944104875981d2cefd5548d10"),
    "sibC2": ("TIGER_2018_sibC2_rq", "stage2_6d4ea579d4184d54868e024f33423ff7"),
}
N_ITEMS = 9922
SEED = 42
PROBE_EPOCHS = 10
PROBE_BATCH = 4096
PROBE_LR = 1e-3
BOOTSTRAP = 2000


class Probe(nn.Module):
    def __init__(self, in_dim: int):
        super().__init__()
        self.emb = nn.Embedding(256, 32)
        self.net = nn.Sequential(nn.Linear(in_dim + 32, 128), nn.ReLU(), nn.Linear(128, 256))

    def forward(self, h, l1):
        return self.net(torch.cat([h, self.emb(l1)], dim=-1))


def load_module():
    if str(TREE) not in sys.path:
        sys.path.insert(0, str(TREE))
    spec = importlib.util.spec_from_file_location("r328_eval", TREE / "train_rqvae.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules["r328_eval"] = module
    spec.loader.exec_module(module)
    return module


def load_pairs(path: Path):
    frame = pq.read_table(path, columns=["user", "seen_history", "target"]).to_pylist()
    users, anchors, targets = [], [], []
    for row in frame:
        history = row["seen_history"]
        if history is None or len(history) == 0 or row["target"] is None:
            continue
        users.append(int(row["user"])); anchors.append(int(history[-1]))
        targets.append(int(row["target"]))
    return np.array(users), np.array(anchors), np.array(targets, dtype=np.int64)


def labels(sid_path: Path):
    raw = json.loads(sid_path.read_text())
    l1 = np.array([raw[str(i)][0] for i in range(N_ITEMS)], dtype=np.int64)
    l2 = np.array([raw[str(i)][1] for i in range(N_ITEMS)], dtype=np.int64)
    legal = np.zeros((256, 256), dtype=bool)
    for item in range(N_ITEMS):
        legal[l1[item], l2[item]] = True
    return l1, l2, legal


def main() -> int:
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    module = load_module()
    embeddings = module.maybe_apply_pca(module.load_embeddings(module.EMBEDDING_FILE),
                                        module.PCA_DIM, module.SEED)
    all_emb = torch.from_numpy(embeddings)
    users, anchors, targets = load_pairs(REPO / "results/stage0_build_parquet_2018/valid.parquet")
    t_users, t_anchors, t_targets = load_pairs(
        REPO / "results/stage0_build_parquet_2018/train.parquet")
    ref_path = REPO / "results/stage2_RQ-VAE/_runs/stage2_dcb688995daf439fa1d4dbf6e7784253/TIGER_2018_beh_rq/result/item_sids.json"
    ref_l1, ref_l2, ref_legal = labels(ref_path)
    report = {"schema": "genrec.issue328.analysis/1", "rows": len(users), "arms": {}}
    ranks = {}
    for name, (arm, run_id) in ARMS.items():
        result = REPO / "results/stage2_RQ-VAE/_runs" / run_id / arm / "result"
        sid_path = result / "item_sids.json"
        new_l1, new_l2, new_legal = labels(sid_path)
        model = module.RQVAE(module._tokenizer_config(), in_dim=embeddings.shape[1]).to(device)
        state = torch.load(result / "rqvae_best.pth", map_location=device, weights_only=False)
        model.load_state_dict(state.get("state_dict", state))
        model.eval()
        torch.manual_seed(SEED)
        probe = Probe(in_dim=module.CODEBOOK_DIM).to(device)
        optimizer = torch.optim.AdamW(probe.parameters(), lr=PROBE_LR, weight_decay=0.0)
        with torch.no_grad():
            h_train = model.encoder(all_emb[torch.from_numpy(t_anchors)].to(device))
        l1_train = torch.from_numpy(new_l1[t_targets]).to(device)
        l2_train = torch.from_numpy(new_l2[t_targets]).to(device)
        legal_train = torch.from_numpy(new_legal[new_l1[t_targets]]).to(device)
        n = len(t_anchors)
        generator = torch.Generator().manual_seed(SEED)
        for epoch in range(PROBE_EPOCHS):
            order = torch.randperm(n, generator=generator)
            for start in range(0, n, PROBE_BATCH):
                rows = order[start:start + PROBE_BATCH]
                logits = probe(h_train[rows], l1_train[rows]).masked_fill(~legal_train[rows], -1e9)
                loss = F.cross_entropy(logits, l2_train[rows])
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
        probe.eval()
        with torch.no_grad():
            h = model.encoder(all_emb[torch.from_numpy(anchors)].to(device))
            logits = probe(h, torch.from_numpy(new_l1[targets]).to(device)).float().cpu().numpy()
        logits = np.where(new_legal[new_l1[targets]], logits, -1e9)
        rank = np.array([int((row > row[new_l2[targets[i]]]).sum()) for i, row in enumerate(logits)])
        ranks[name] = rank
        report["arms"][name] = {"mrr": float((1.0 / (rank + 1.0)).mean()),
                                "sid_sha256": __import__("hashlib").sha256(
                                    sid_path.read_bytes()).hexdigest(),
                                "l1_distinct": int(len(set(new_l1.tolist()))),
                                "l3_collision": float(1.0 - len({tuple(row[:3]) for row in
                                                                 [json.loads(sid_path.read_text())[str(i)][:3]
                                                                  for i in range(N_ITEMS)]}) / N_ITEMS)}
        del model, probe
        torch.cuda.empty_cache()
    # strata from the frozen reference + training info
    legal_count = ref_legal.sum(axis=1)
    target_l1 = ref_l1[targets]
    l2_buckets = np.digitize(legal_count[target_l1], np.quantile(legal_count[legal_count > 0], [0.33, 0.66]))
    # sibling pool size per anchor from the #324 table
    table = np.load(REPO / "results/research/issue324/branch_table324.npz")
    sibling_pool_ok = np.zeros(len(users), dtype=bool)
    anchor_set = set(np.unique(table["anchors"]).tolist())
    for index, anchor in enumerate(anchors):
        sibling_pool_ok[index] = int(anchor) in anchor_set
    strata = {"pool_covered": sibling_pool_ok,
              "low_legal_l2": l2_buckets == 0,
              "mid_legal_l2": l2_buckets == 1,
              "high_legal_l2": l2_buckets == 2}
    user_index = {user: np.where(users == user)[0] for user in np.unique(users)}
    rng = np.random.default_rng(SEED)

    def paired(a: str, b: str, mask: np.ndarray):
        diff = (1.0 / (ranks[a] + 1.0)) - (1.0 / (ranks[b] + 1.0))
        values = diff[mask]
        if len(values) == 0:
            return None
        draws = []
        for _ in range(BOOTSTRAP):
            drawn = rng.choice(list(user_index), len(user_index), replace=True)
            idx = np.concatenate([user_index[u] for u in drawn])
            keep = idx[mask[idx]]
            draws.append(float(diff[keep].mean()) if len(keep) else 0.0)
        return {"n": int(mask.sum()), "mean": float(values.mean()),
                "ci95": [float(np.quantile(draws, 0.025)), float(np.quantile(draws, 0.975))],
                "top1_a": float((ranks[a][mask] < 1).mean()),
                "top1_b": float((ranks[b][mask] < 1).mean())}

    report["strata"] = {}
    for label, mask in strata.items():
        report["strata"][label] = {
            "rows": int(mask.sum()),
            "seed42": paired("sibS", "sibC", mask),
            "seed43": paired("sibS2", "sibC2", mask)}
    report["overall"] = {"seed42": paired("sibS", "sibC", np.ones(len(users), dtype=bool)),
                         "seed43": paired("sibS2", "sibC2", np.ones(len(users), dtype=bool))}
    # gained/lost users per seed (top-1)
    for seed, a, b in (("seed42", "sibS", "sibC"), ("seed43", "sibS2", "sibC2")):
        win_a = (ranks[a] < 1) & ~(ranks[b] < 1)
        win_b = (ranks[b] < 1) & ~(ranks[a] < 1)
        report[f"{seed}_top1_gained_lost"] = {"gained": int(win_a.sum()), "lost": int(win_b.sum())}
    (OUT / "ANALYSIS_328.json").write_text(json.dumps(report, indent=1, default=str))
    print(json.dumps(report, indent=1, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
