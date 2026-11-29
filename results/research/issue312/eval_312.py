"""Issue #312: held-out aux L2 metrics, the SID-predictability probe, and P/N/C."""
from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

REPO = Path(".").resolve()
OUT = Path(__file__).resolve().parent
sys.path.insert(0, ".")
sys.path.insert(0, str(REPO / "stage2_RQ-VAE" / "TIGER_2018_auxC_rq"))
from tools.issue252 import layer_metrics as lm
from tools.issue252.final_evaluation import load_sid

N_ITEMS = 9922
BOOTSTRAP = 2000
SEED = 42
PROBE_EPOCHS = 10
PROBE_BATCH = 4096
PROBE_LR = 1e-3

ARMS = {
    "auxC": ("TIGER_2018_auxC_rq", "stage2_35729a2592e74e58ab8b99f5e062b06a"),
    "auxM": ("TIGER_2018_auxM_rq", "stage2_4ccc54b6eb854e81b18fdd1cfff1f8e0"),
}
REFERENCE_SID = REPO / "results/stage2_RQ-VAE/_runs/stage2_dcb688995daf439fa1d4dbf6e7784253/TIGER_2018_beh_rq/result/item_sids.json"


def sha(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_tree():
    tree = REPO / "stage2_RQ-VAE" / "TIGER_2018_auxC_rq"
    spec = importlib.util.spec_from_file_location("r312_eval", tree / "train_rqvae.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules["r312_eval"] = module
    spec.loader.exec_module(module)
    return module


def load_pairs(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    frame = pd.read_parquet(path, columns=["user", "seen_history", "target"])
    users, anchors, targets = [], [], []
    for user, history, target in zip(frame["user"].to_numpy(), frame["seen_history"].to_numpy(),
                                     frame["target"].to_numpy()):
        if history is None or len(history) == 0 or target is None:
            continue
        users.append(int(user)); anchors.append(int(history[-1])); targets.append(int(target))
    return np.array(users), np.array(anchors), np.array(targets)


def labels_from_sid(sid_path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    raw = json.loads(sid_path.read_text())
    l1 = np.array([raw[str(i)][0] for i in range(N_ITEMS)], dtype=np.int64)
    l2 = np.array([raw[str(i)][1] for i in range(N_ITEMS)], dtype=np.int64)
    legal = np.zeros((256, 256), dtype=bool)
    for item in range(N_ITEMS):
        legal[l1[item], l2[item]] = True
    return l1, l2, legal


def topk_rank(logits: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """0-based rank of the label among the legal logits (higher = better)."""
    ranks = np.empty(len(labels), dtype=np.int64)
    for index in range(len(labels)):
        better = int((logits[index] > logits[index, labels[index]]).sum())
        ranks[index] = better
    return ranks


def metrics(ranks: np.ndarray) -> dict:
    return {"rows": int(len(ranks)), "top1": float((ranks < 1).mean()),
            "top3": float((ranks < 3).mean()), "top5": float((ranks < 5).mean()),
            "top10": float((ranks < 10).mean()),
            "mean_rank": float(ranks.mean())}


def head_logits(module, model, head, anchors: np.ndarray, l1: np.ndarray, device) -> np.ndarray:
    with torch.no_grad():
        all_emb = torch.from_numpy(module.maybe_apply_pca(
            module.load_embeddings(module.EMBEDDING_FILE), module.PCA_DIM, module.SEED))
        h = model.encoder(all_emb[torch.from_numpy(anchors)].to(device))
        logits = head(h, torch.from_numpy(l1).to(device))
    return logits.float().cpu().numpy()


def main() -> int:
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    module = load_tree()
    embeddings = module.maybe_apply_pca(module.load_embeddings(module.EMBEDDING_FILE),
                                        module.PCA_DIM, module.SEED)
    all_emb = torch.from_numpy(embeddings)
    users, anchors, targets = load_pairs(REPO / "results/stage0_build_parquet_2018/valid.parquet")
    train_users, train_anchors, train_targets = load_pairs(
        REPO / "results/stage0_build_parquet_2018/train.parquet")
    ref_l1, ref_l2, ref_legal = labels_from_sid(REFERENCE_SID)
    report = {"schema": "genrec.issue312.eval/1",
              "valid_sha256": sha(REPO / "results/stage0_build_parquet_2018/valid.parquet"),
              "reference_sid_sha256": sha(REFERENCE_SID), "arms": {}}
    aux_ranks = {}
    probe_ranks = {}
    sid_records = {}
    for name, (arm, run_id) in ARMS.items():
        result = REPO / "results/stage2_RQ-VAE/_runs" / run_id / arm / "result"
        ckpt = result / "rqvae_best.pth"
        if not ckpt.is_file():
            report["arms"][name] = {"status": "MISSING", "ckpt": str(ckpt)}
            continue
        sid_path = result / "item_sids.json"
        sid_records[name] = {"sid_path": str(sid_path), "sid_sha256": sha(sid_path),
                             "ckpt_sha256": sha(ckpt)}
        model = module.RQVAE(module._tokenizer_config(), in_dim=embeddings.shape[1]).to(device)
        state = torch.load(ckpt, map_location=device)
        model.load_state_dict(state.get("state_dict", state) if isinstance(state, dict) else state)
        model.eval()
        # (a) held-out aux-head metrics (given the reference's true L1)
        head = module._AuxHead(in_dim=module.CODEBOOK_DIM).to(device)
        head.load_state_dict(torch.load(result / "aux_head.pth", map_location=device))
        head.eval()
        logits = head_logits(module, model, head, anchors, ref_l1[targets], device)
        legal = ref_legal[ref_l1[targets]]
        logits = np.where(legal, logits, -1e9)
        ranks = topk_rank(logits, ref_l2[targets])
        aux_ranks[name] = ranks
        report["arms"][name] = {"status": "OK", "aux_head": metrics(ranks)}
        # (b) the SID-predictability probe on the new SID (uniform weights, fixed protocol)
        new_l1, new_l2, new_legal = labels_from_sid(sid_path)
        torch.manual_seed(SEED)
        probe = module._AuxHead(in_dim=module.CODEBOOK_DIM).to(device)
        optimizer = torch.optim.AdamW(probe.parameters(), lr=PROBE_LR, weight_decay=0.0)
        with torch.no_grad():
            h_train = model.encoder(all_emb[torch.from_numpy(train_anchors)].to(device))
        l1_train = torch.from_numpy(new_l1[train_targets]).to(device)
        l2_train = torch.from_numpy(new_l2[train_targets]).to(device)
        legal_train = torch.from_numpy(new_legal[new_l1[train_targets]]).to(device)
        n = len(train_anchors)
        generator = torch.Generator().manual_seed(SEED)
        for epoch in range(PROBE_EPOCHS):
            order = torch.randperm(n, generator=generator)
            for start in range(0, n, PROBE_BATCH):
                rows = order[start:start + PROBE_BATCH]
                logits_b = probe(h_train[rows], l1_train[rows])
                logits_b = logits_b.masked_fill(~legal_train[rows], -1e9)
                loss = torch.nn.functional.cross_entropy(logits_b, l2_train[rows])
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
        probe.eval()
        logits = head_logits(module, model, probe, anchors, new_l1[targets], device)
        legal = new_legal[new_l1[targets]]
        logits = np.where(legal, logits, -1e9)
        ranks = topk_rank(logits, new_l2[targets])
        probe_ranks[name] = ranks
        report["arms"][name]["probe_new_sid"] = metrics(ranks)
        # (c) P/N/C on the exported SID (the #277 evaluator)
        sids = load_sid(sid_path, N_ITEMS, (256, 256, 256))
        import pyarrow.parquet as _pq
        examples = _pq.read_table(REPO / "results/stage0_build_parquet_2018/valid.parquet",
                                  columns=["history", "seen_history", "target"]).to_pylist()
        canonical = lm.validation_metrics(sids, examples)
        cat = lm.catalogue_metrics(sids)
        report["arms"][name]["sid_metrics"] = {
            "P": float(canonical["l1_positive_hit_rate"]),
            "N": float(canonical["l1_negative_hit_probability"]),
            "C": float(cat["l3_collision"]),
            "l1_hard_er": float(canonical["l1_hard_er"]),
            "l2_pos": float(canonical["positive_hit_rates_by_level"][1]),
            "l3_pos": float(canonical["positive_hit_rates_by_level"][2]),
        }
        del model, head, probe
        torch.cuda.empty_cache()
    # paired differences (user-level bootstrap)
    if len(aux_ranks) == 2 and len(probe_ranks) == 2:
        rng = np.random.default_rng(SEED)
        unique_users = np.unique(users)
        user_index = {user: np.where(users == user)[0] for user in unique_users}
        for label, table in (("aux_head_top1", {n: (r < 1).astype(float) for n, r in aux_ranks.items()}),
                             ("probe_top1", {n: (r < 1).astype(float) for n, r in probe_ranks.items()})):
            values = {}
            for name, hits in table.items():
                boots = []
                for _ in range(BOOTSTRAP):
                    drawn = rng.choice(unique_users, len(unique_users), replace=True)
                    idx = np.concatenate([user_index[u] for u in drawn])
                    boots.append(float(hits[idx].mean()))
                values[name] = {"mean": float(hits.mean()),
                                "ci95": [float(np.quantile(boots, 0.025)),
                                         float(np.quantile(boots, 0.975))]}
            report[label] = values
            report[label + "_diff"] = {
                "auxC_minus_auxM": float(table["auxC"].mean() - table["auxM"].mean())}
    (OUT / "EVAL_312.json").write_text(json.dumps(report, indent=1, default=str))
    print(json.dumps(report, indent=1, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
