"""Issue #324: the fixed-protocol probe on the sibling vs control SIDs."""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
import torch.nn as nn
import torch.nn.functional as F

REPO = Path(".").resolve()
OUT = Path(__file__).resolve().parent
TREE = REPO / "stage2_RQ-VAE" / "TIGER_2018_sibS2_rq"
ARMS = {"sibS2": ("TIGER_2018_sibS2_rq", "stage2_c817175944104875981d2cefd5548d10"),
        "sibC2": ("TIGER_2018_sibC2_rq", "stage2_6d4ea579d4184d54868e024f33423ff7")}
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
    spec = importlib.util.spec_from_file_location("r327_eval", TREE / "train_rqvae.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules["r327_eval"] = module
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


def metrics(rank: np.ndarray) -> dict:
    return {"top1": float((rank < 1).mean()), "top3": float((rank < 3).mean()),
            "top5": float((rank < 5).mean()), "top10": float((rank < 10).mean()),
            "mrr": float((1.0 / (rank + 1.0)).mean()), "mean_rank": float(rank.mean())}


def main() -> int:
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    module = load_module()
    embeddings = module.maybe_apply_pca(module.load_embeddings(module.EMBEDDING_FILE),
                                        module.PCA_DIM, module.SEED)
    all_emb = torch.from_numpy(embeddings)
    users, anchors, targets = load_pairs(REPO / "results/stage0_build_parquet_2018/valid.parquet")
    t_users, t_anchors, t_targets = load_pairs(
        REPO / "results/stage0_build_parquet_2018/train.parquet")
    report = {"schema": "genrec.issue327.eval/1", "arms": {}}
    probe_ranks = {}
    for name, (arm, run_id) in ARMS.items():
        result = REPO / "results/stage2_RQ-VAE/_runs" / run_id / arm / "result"
        sid_path = result / "item_sids.json"
        if not sid_path.is_file():
            report["arms"][name] = {"status": "MISSING"}
            continue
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
                logits = probe(h_train[rows], l1_train[rows])
                logits = logits.masked_fill(~legal_train[rows], -1e9)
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
        probe_ranks[name] = rank
        report["arms"][name] = {"probe": metrics(rank),
                                "sid_sha256": __import__("hashlib").sha256(
                                    sid_path.read_bytes()).hexdigest(),
                                "ckpt_sha256": __import__("hashlib").sha256(
                                    (result / "rqvae_best.pth").read_bytes()).hexdigest()}
        del model, probe
        torch.cuda.empty_cache()
    # paired sibS vs sibC on the same held-out rows
    if len(probe_ranks) == 2 and all(len(v) for v in probe_ranks.values()):
        a = 1.0 / (probe_ranks["sibS2"] + 1.0)
        b = 1.0 / (probe_ranks["sibC2"] + 1.0)
        diff = a - b
        user_index = {user: np.where(users == user)[0] for user in np.unique(users)}
        rng = np.random.default_rng(SEED)
        draws = []
        for _ in range(BOOTSTRAP):
            drawn = rng.choice(list(user_index), len(user_index), replace=True)
            idx = np.concatenate([user_index[u] for u in drawn])
            draws.append(float(diff[idx].mean()))
        report["paired_mrr_sibS2_minus_sibC2"] = {"value": float(diff.mean()),
                                                "ci95": [float(np.quantile(draws, 0.025)),
                                                         float(np.quantile(draws, 0.975))]}
    # P/N/C + occupancy for both SIDs (the #277 evaluator)
    sys.path.insert(0, str(REPO))
    from tools.issue252 import layer_metrics as lm
    from tools.issue252.final_evaluation import load_sid
    examples = pq.read_table(REPO / "results/stage0_build_parquet_2018/valid.parquet",
                             columns=["history", "seen_history", "target"]).to_pylist()
    for name, (arm, run_id) in ARMS.items():
        result = REPO / "results/stage2_RQ-VAE/_runs" / run_id / arm / "result"
        sid_path = result / "item_sids.json"
        if not sid_path.is_file():
            continue
        sids = load_sid(sid_path, N_ITEMS, (256, 256, 256))
        canonical = lm.validation_metrics(sids, examples)
        cat = lm.catalogue_metrics(sids)
        raw = json.loads(sid_path.read_text())
        tokens = np.array([raw[str(i)][:3] for i in range(N_ITEMS)], dtype=np.int64)
        occ = {level: len(set(tokens[:, level].tolist())) for level in range(3)}
        report["arms"][name]["sid_metrics"] = {
            "P": float(canonical["l1_positive_hit_rate"]),
            "N": float(canonical["l1_negative_hit_probability"]),
            "C": float(cat["l3_collision"]),
            "l2_pos": float(canonical["positive_hit_rates_by_level"][1]),
            "occupancy": occ}
    (OUT / "EVAL_327.json").write_text(json.dumps(report, indent=1, default=str))
    print(json.dumps(report, indent=1, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
