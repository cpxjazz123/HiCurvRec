"""Issue #314: stop-gradient arm — SID metrics, checkpoints, held-out aux L2."""
from __future__ import annotations

import importlib.util
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch

REPO = Path(".").resolve()
OUT = Path(__file__).resolve().parent
TREE = REPO / "stage2_RQ-VAE" / "TIGER_2018_auxS_rq"
RUN = "stage2_9d8d038e731f4bca974c4c5092b2324d"
AUXC_RUN = "stage2_35729a2592e74e58ab8b99f5e062b06a"
REFERENCE_SID = REPO / "results/stage2_RQ-VAE/_runs/stage2_dcb688995daf439fa1d4dbf6e7784253/TIGER_2018_beh_rq/result/item_sids.json"
N_ITEMS = 9922
BOOTSTRAP = 2000
SEED = 42


def load_module():
    if str(TREE) not in sys.path:
        sys.path.insert(0, str(TREE))
    spec = importlib.util.spec_from_file_location("r314_eval", TREE / "train_rqvae.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules["r314_eval"] = module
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
    return np.array(users), np.array(anchors), np.array(targets)


def labels(sid_path: Path):
    raw = json.loads(sid_path.read_text())
    l1 = np.array([raw[str(i)][0] for i in range(N_ITEMS)], dtype=np.int64)
    l2 = np.array([raw[str(i)][1] for i in range(N_ITEMS)], dtype=np.int64)
    legal = np.zeros((256, 256), dtype=bool)
    for item in range(N_ITEMS):
        legal[l1[item], l2[item]] = True
    return l1, l2, legal


def occupancy(tokens: np.ndarray) -> dict:
    out = {}
    for level in range(3):
        counts = Counter(tokens[:, level].tolist())
        values = np.array(sorted(counts.values(), reverse=True))
        out[level] = {"distinct": len(counts),
                      "max_share": float(values.max() / len(tokens)),
                      "top3_share": float(values[:3].sum() / len(tokens))}
    return out


def main() -> int:
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    module = load_module()
    embeddings = module.maybe_apply_pca(module.load_embeddings(module.EMBEDDING_FILE),
                                        module.PCA_DIM, module.SEED)
    all_emb = torch.from_numpy(embeddings)
    users, anchors, targets = load_pairs(REPO / "results/stage0_build_parquet_2018/valid.parquet")
    ref_l1, ref_l2, ref_legal = labels(REFERENCE_SID)
    result = REPO / "results/stage2_RQ-VAE/_runs" / RUN / "TIGER_2018_auxS_rq" / "result"
    report = {"schema": "genrec.issue314.eval/1", "run_id": RUN}
    report["sid"] = {"path": str(result / "item_sids.json"),
                     "sha256": __import__("hashlib").sha256((result / "item_sids.json").read_bytes()).hexdigest()}
    sid = json.loads((result / "item_sids.json").read_text())
    tokens = np.array([sid[str(i)][:3] for i in range(N_ITEMS)], dtype=np.int64)
    report["occupancy_export"] = occupancy(tokens)
    model = module.RQVAE(module._tokenizer_config(), in_dim=embeddings.shape[1]).to(device)
    state = torch.load(result / "rqvae_best.pth", map_location=device, weights_only=False)
    model.load_state_dict(state.get("state_dict", state))
    model.eval()
    head = module._AuxHead(in_dim=module.CODEBOOK_DIM).to(device)
    head.load_state_dict(torch.load(result / "aux_head.pth", map_location=device))
    head.eval()
    with torch.no_grad():
        h = model.encoder(all_emb.to(device))
        logits = head(h[torch.from_numpy(anchors).to(device)], torch.from_numpy(ref_l1[targets]).to(device))
    logits = logits.float().cpu().numpy()
    logits = np.where(ref_legal[ref_l1[targets]], logits, -1e9)
    rank = np.array([int((row > row[ref_l2[targets[i]]]).sum()) for i, row in enumerate(logits)])
    report["aux_head_heldout"] = {"rows": int(len(rank)), "top1": float((rank < 1).mean()),
                                  "top3": float((rank < 3).mean()), "top5": float((rank < 5).mean()),
                                  "top10": float((rank < 10).mean()),
                                  "mean_rank": float(rank.mean())}
    # paired vs the #312 curvature gradient arm
    auxc_result = REPO / "results/stage2_RQ-VAE/_runs" / AUXC_RUN / "TIGER_2018_auxC_rq" / "result"
    if (auxc_result / "aux_head.pth").is_file():
        auxc_model = module.RQVAE(module._tokenizer_config(), in_dim=embeddings.shape[1]).to(device)
        cstate = torch.load(auxc_result / "rqvae_best.pth", map_location=device, weights_only=False)
        auxc_model.load_state_dict(cstate.get("state_dict", cstate))
        auxc_model.eval()
        auxc_head = module._AuxHead(in_dim=module.CODEBOOK_DIM).to(device)
        auxc_head.load_state_dict(torch.load(auxc_result / "aux_head.pth", map_location=device))
        auxc_head.eval()
        with torch.no_grad():
            hc = auxc_model.encoder(all_emb.to(device))
            clogits = auxc_head(hc[torch.from_numpy(anchors).to(device)],
                                torch.from_numpy(ref_l1[targets]).to(device))
        clogits = clogits.float().cpu().numpy()
        clogits = np.where(ref_legal[ref_l1[targets]], clogits, -1e9)
        crank = np.array([int((row > row[ref_l2[targets[i]]]).sum()) for i, row in enumerate(clogits)])
        hits_stop = (rank < 1).astype(float)
        hits_grad = (crank < 1).astype(float)
        rng = np.random.default_rng(SEED)
        unique_users = np.unique(users)
        user_index = {user: np.where(users == user)[0] for user in unique_users}
        diffs = []
        for _ in range(BOOTSTRAP):
            drawn = rng.choice(unique_users, len(unique_users), replace=True)
            idx = np.concatenate([user_index[u] for u in drawn])
            diffs.append(float(hits_stop[idx].mean() - hits_grad[idx].mean()))
        report["paired_aux_top1"] = {
            "stop": float(hits_stop.mean()), "gradient": float(hits_grad.mean()),
            "diff": float(hits_stop.mean() - hits_grad.mean()),
            "diff_ci95": [float(np.quantile(diffs, 0.025)), float(np.quantile(diffs, 0.975))],
        }
        del auxc_model, auxc_head
    # intermediate checkpoints: same-format collision + L1 occupancy from each state
    intermediates = {}
    for epoch in (400, 500, 520, 550):
        path = result / ("rqvae_epoch%d.pth" % epoch)
        if not path.is_file():
            intermediates[epoch] = {"status": "MISSING"}
            continue
        snap = torch.load(path, map_location=device, weights_only=False)
        snap_model = module.RQVAE(module._tokenizer_config(), in_dim=embeddings.shape[1]).to(device)
        snap_model.load_state_dict(snap.get("state_dict", snap))
        snap_model.eval()
        with torch.no_grad():
            snap_tokens = snap_model.get_indices(all_emb.to(device), infer_use_sk=False).cpu().numpy()
        triples = len({tuple(row[:3]) for row in snap_tokens})
        l1_counts = Counter(snap_tokens[:, 0].tolist())
        intermediates[epoch] = {
            "collision": float(1.0 - triples / len(snap_tokens)),
            "l1_distinct": len(l1_counts),
            "l1_max_share": float(max(l1_counts.values()) / len(snap_tokens)),
        }
        del snap_model
        torch.cuda.empty_cache()
    report["intermediate_checkpoints"] = intermediates
    # the exported SID P/N/C via the #277 evaluator
    sys.path.insert(0, str(REPO))
    from tools.issue252 import layer_metrics as lm
    from tools.issue252.final_evaluation import load_sid
    sids = load_sid(result / "item_sids.json", N_ITEMS, (256, 256, 256))
    examples = pq.read_table(REPO / "results/stage0_build_parquet_2018/valid.parquet",
                             columns=["history", "seen_history", "target"]).to_pylist()
    canonical = lm.validation_metrics(sids, examples)
    cat = lm.catalogue_metrics(sids)
    report["sid_metrics"] = {"P": float(canonical["l1_positive_hit_rate"]),
                             "N": float(canonical["l1_negative_hit_probability"]),
                             "C": float(cat["l3_collision"]),
                             "l1_hard_er": float(canonical["l1_hard_er"]),
                             "l2_pos": float(canonical["positive_hit_rates_by_level"][1]),
                             "l3_pos": float(canonical["positive_hit_rates_by_level"][2])}
    (OUT / "EVAL_314.json").write_text(json.dumps(report, indent=1, default=str))
    print(json.dumps(report, indent=1, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
