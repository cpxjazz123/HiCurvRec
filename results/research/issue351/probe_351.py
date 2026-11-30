"""Issue #351 activation probe: pair regression error/rank correlation and high-J prefix sharing."""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent
RUN = REPO / "results/stage2_RQ-VAE/_runs/stage2_88520613cd2643d6b746206c9e398d67/TIGER_2018_jaccard_rq"
sys.path.insert(0, str(RUN / "src"))
import train_rqvae as t  # noqa: E402
from model import RQVAE  # noqa: E402
from jaccard import cosine_similarity  # noqa: E402


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def spearman(x: np.ndarray, y: np.ndarray) -> float:
    rx = np.argsort(np.argsort(x)).astype(np.float64)
    ry = np.argsort(np.argsort(y)).astype(np.float64)
    return float(np.corrcoef(rx, ry)[0, 1])


def main() -> int:
    data = np.load(OUT / "pairs_351.npz")
    pair, target = data["pair"].astype(np.int64), data["jaccard"].astype(np.float64)
    emb = np.load(REPO / "stage1_GeneEmbedding/output_2018/sentence_t5.npy").astype(np.float32)
    cfg = t._tokenizer_config()
    model = RQVAE(cfg, in_dim=emb.shape[1])
    ck = torch.load(RUN / "result/rqvae_best.pth", map_location="cpu", weights_only=False)
    model.load_state_dict(ck["state_dict"] if "state_dict" in ck else ck, strict=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device).eval()
    e = torch.from_numpy(emb).to(device)
    with torch.no_grad():
        pa = model.encoder(e[torch.from_numpy(pair[:20000, 0]).to(device)])
        pb = model.encoder(e[torch.from_numpy(pair[:20000, 1]).to(device)])
        pred = cosine_similarity(pa, pb).cpu().numpy()
    tgt = target[:len(pred)]
    sid = np.load(RUN / "result/sids_for_hgrec.npy")[:, :3]
    # directness is not stored in the frozen table; recompute from the graph for the first 20k rows
    import sys as _s
    _s.path.insert(0, str(REPO))
    from tools.graph_infra.behavior_graph_2018 import load as load_graph
    und = load_graph().undirected.tocsr()
    a, b = pair[:len(pred), 0], pair[:len(pred), 1]
    direct = np.asarray(und[a, b]).ravel() > 0
    same_l1 = (sid[a, 0] == sid[b, 0])
    same_l1l2 = ((sid[a, :2] == sid[b, :2]).all(axis=1))
    high = tgt >= 0.1
    low = tgt < 0.1
    record = {
        "schema": "genrec.issue351.activation/1",
        "run_id": "stage2_88520613cd2643d6b746206c9e398d67",
        "checkpoint_sha256": sha(RUN / "result/rqvae_best.pth"),
        "sid_sha256": sha(RUN / "result/item_sids.json"),
        "pairs_evaluated": int(len(pred)),
        "regression": {"mae": float(np.abs(pred - tgt).mean()),
                       "spearman": spearman(pred, tgt),
                       "mean_pred": float(pred.mean()), "mean_target": float(tgt.mean())},
        "by_directness": {
            "direct": {"rows": int(direct.sum()), "mae": float(np.abs(pred - tgt)[direct].mean()),
                       "spearman": spearman(pred[direct], tgt[direct])},
            "non_direct": {"rows": int((~direct).sum()), "mae": float(np.abs(pred - tgt)[~direct].mean()),
                           "spearman": spearman(pred[~direct], tgt[~direct])}},
        "prefix_sharing": {
            "high_j_l1": float(same_l1[high].mean()) if high.any() else None,
            "high_j_l1l2": float(same_l1l2[high].mean()) if high.any() else None,
            "low_j_l1": float(same_l1[low].mean()), "low_j_l1l2": float(same_l1l2[low].mean()),
            "high_rows": int(high.sum())},
        "collision": float(1 - len(np.unique(sid, axis=0)) / len(sid)),
    }
    (OUT / "ACTIVATION_351.json").write_text(json.dumps(record, indent=1))
    print(json.dumps(record, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
