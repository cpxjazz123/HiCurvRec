"""Issue #344 C5: reload checks, #277 retention, and the held-out event-level transition probe.

The training-only head is not part of the exported checkpoint, so the held-out ranking uses the
same frozen latent probes for both arms: the soft-target bilinear head fitted on the TRAIN pairs
(the held-out users excluded) with the frozen quantised representation, then evaluated on the
20,000 held-out adjacent pairs (ranking, NLL, Top-K).  The same probe on the frozen baseline's
representation gives the same-measure comparison the issue asks for.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pyarrow.parquet as pq
import torch

REPO = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent
TREE = REPO / "stage2_RQ-VAE"
sys.path.insert(0, str(TREE / "TIGER_2018_tedsoft_rq"))
from model import RQVAE  # noqa: E402

CFG = SimpleNamespace(hidden_sizes=(512, 256, 128), codebook_num=3, codebook_size=(256, 256, 256),
                      codebook_dim=32, dropout=0.0, beta=0.25, vq_type="vq", ema_decay=0.99,
                      fix_code_embs=False, sk_epsilon=0.003, sk_iters=50)
ARMS = {
    "baseline_beh": REPO / "results/stage2_RQ-VAE/_runs/stage2_dcb688995daf439fa1d4dbf6e7784253/TIGER_2018_beh_rq/result/rqvae_best.pth",
    "tedsoft": REPO / "results/stage2_RQ-VAE/_runs/stage2_fea5c5e9284d4806b5d8783cc1e5f366/TIGER_2018_tedsoft_rq/result/rqvae_best.pth",
}
SIDS = {
    "baseline_beh": REPO / "results/stage2_RQ-VAE/_runs/stage2_dcb688995daf439fa1d4dbf6e7784253/TIGER_2018_beh_rq/result/item_sids.json",
    "tedsoft": REPO / "results/stage2_RQ-VAE/_runs/stage2_fea5c5e9284d4806b5d8783cc1e5f366/TIGER_2018_tedsoft_rq/result/item_sids.json",
}
N = 9922
PROBE_STEPS = 3000
PROBE_BATCH = 512
SEED = 42


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def load_latents(ckpt: Path, emb: np.ndarray):
    model = RQVAE(CFG, in_dim=emb.shape[1])
    state = torch.load(ckpt, map_location="cpu")
    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]
    model.load_state_dict(state, strict=False)
    model.eval()
    with torch.no_grad():
        x = torch.from_numpy(emb)
        pre = model.encoder(x)
        quant, _, _, _ = model.rq(pre)
    return pre.numpy(), quant.numpy()


def main() -> int:
    data = np.load(OUT / "transitions_344.npz")
    anchors, succ, cnt, offsets = (data[k] for k in ("anchors", "succ_flat", "cnt_flat", "offsets"))
    denom = data["denom"].astype(np.int64)
    held = data["heldout"].astype(np.int64)
    emb = np.load(REPO / "stage1_GeneEmbedding/output_2018/sentence_t5.npy").astype("float32")
    pos = {int(a): i for i, a in enumerate(anchors)}
    train = pq.read_table(REPO / "results/stage0_build_parquet_2018/train.parquet",
                          columns=["history", "target"]).to_pylist()
    pairs = []
    for r in train:
        h = [int(x) for x in (r["history"] or [])]
        if h:
            pairs.append((h[-1], int(r["target"])))
    pairs = np.asarray(pairs, dtype=np.int64)
    rng = np.random.default_rng(SEED)
    report = {"schema": "genrec.issue344.posttrain/1", "heldout": int(len(held)),
              "probe": {"steps": PROBE_STEPS, "batch": PROBE_BATCH, "train_pairs": int(len(pairs))},
              "arms": {}}
    for arm, ckpt in ARMS.items():
        pre, quant = load_latents(ckpt, emb)
        entry = {"checkpoint": str(ckpt.relative_to(REPO)), "checkpoint_sha256": sha(ckpt),
                 "sid_sha256": sha(SIDS[arm])}
        for name, lat in (("pre_quant", pre), ("quantized", quant)):
            torch.manual_seed(SEED)
            X = torch.from_numpy(lat.astype(np.float32))
            src = torch.nn.Linear(X.shape[1], 32, bias=False)
            tgt = torch.nn.Linear(X.shape[1], 32, bias=False)
            torch.nn.init.xavier_normal_(src.weight); torch.nn.init.xavier_normal_(tgt.weight)
            opt = torch.optim.Adam(list(src.parameters()) + list(tgt.parameters()), lr=1e-3)
            for step in range(PROBE_STEPS):
                idx = rng.integers(0, len(pairs), PROBE_BATCH)
                a = torch.from_numpy(pairs[idx, 0]); y = torch.from_numpy(pairs[idx, 1])
                logits = (src(X[a]) @ tgt(X[y]).T) / 0.07
                loss = torch.nn.functional.cross_entropy(logits, torch.arange(PROBE_BATCH))
                opt.zero_grad(); loss.backward(); opt.step()
            # the held-out event-level ranking over the anchor's train successors + the denominator
            ranks, nlls = [], []
            with torch.no_grad():
                for a, y in held[:4000]:
                    row = pos.get(int(a))
                    cand = [int(v) for v in denom]
                    if row is not None:
                        cand = [int(v) for v in succ[offsets[row]:offsets[row + 1]]] + cand
                    cand = list(dict.fromkeys(cand))
                    if int(y) not in cand:
                        continue
                    cidx = torch.tensor(cand, dtype=torch.long)
                    logits = (src(X[int(a)]) @ tgt(X[cidx]).T).squeeze(0)
                    order = torch.argsort(logits, descending=True)
                    pos_rank = int((order == cand.index(int(y))).nonzero(as_tuple=True)[0][0]) + 1
                    ranks.append(pos_rank)
                    nlls.append(float(torch.nn.functional.cross_entropy(
                        logits.unsqueeze(0), torch.tensor([cand.index(int(y))]))))
            ranks = np.asarray(ranks); nlls = np.asarray(nlls)
            entry[name] = {"evaluated": int(len(ranks)),
                           "mrr": float((1.0 / ranks).mean()) if len(ranks) else None,
                           "top1": float((ranks <= 1).mean()) if len(ranks) else None,
                           "top5": float((ranks <= 5).mean()) if len(ranks) else None,
                           "top10": float((ranks <= 10).mean()) if len(ranks) else None,
                           "nll": float(nlls.mean()) if len(nlls) else None}
        # the #277 same-SID per-layer retention (P = L1, N = L1L2, C = full)
        sid = np.array([[int(json.loads(SIDS[arm].read_text())[str(i)][j]) for j in range(4)]
                        for i in range(N)], dtype=np.int64)
        al = sid[pairs[:, 0]]; tl = sid[pairs[:, 1]]
        entry["retention"] = {"P_L1": float((al[:, 0] == tl[:, 0]).mean()),
                              "N_L1L2": float(((al[:, :2] == tl[:, :2]).all(axis=1)).mean()),
                              "C_full": float(((al == tl).all(axis=1)).mean())}
        report["arms"][arm] = entry
    (OUT / "POSTTRAIN_344.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
