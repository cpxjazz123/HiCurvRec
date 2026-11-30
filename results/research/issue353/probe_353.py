"""Issue #353 activation probe: trained head state, early-fit/late-eval direct recall and structural ranking."""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

REPO = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent
RUN = REPO / "results/stage2_RQ-VAE/_runs/stage2_9e17028177284319abf5ca44fdd0c23f/TIGER_2018_mixpred_rq"
sys.path.insert(0, str(RUN / "src"))
import train_rqvae as t  # noqa: E402
from model import RQVAE  # noqa: E402
from mixpred import MixPredAux  # noqa: E402


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main() -> int:
    data = np.load(OUT / "targets_353.npz")
    indptr, indices, weights, mode = data["indptr"], data["indices"], data["data"], data["mode"]
    early_a, early_t = data["early_anchor"], data["early_target"]
    late_a, late_t = data["late_anchor"], data["late_target"]
    emb = np.load(REPO / "stage1_GeneEmbedding/output_2018/sentence_t5.npy").astype(np.float32)
    cfg = t._tokenizer_config()
    model = RQVAE(cfg, in_dim=emb.shape[1])
    ck = torch.load(RUN / "result/rqvae_best.pth", map_location="cpu", weights_only=False)
    model.load_state_dict(ck["state_dict"], strict=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device).eval()
    e = torch.from_numpy(emb).to(device)
    with torch.no_grad():
        z = model.encoder(e)
        q1, _, _, _ = model.rq.vq_layers[0](z)
        r = z - q1.detach()
        q2, _, _, _ = model.rq.vq_layers[1](r)
        codes = (q1 + q2).cpu()
    # the trained head (Stage2-only) state
    trained_head = ck.get("mixhead")
    head_note = "missing"
    if trained_head is not None:
        h = torch.nn.Sequential(torch.nn.Linear(32, 256), torch.nn.ReLU(), torch.nn.Linear(256, 9922))
        h.load_state_dict(trained_head)
        h.eval()
        with torch.no_grad():
            logits = h(codes)
            ce = F.cross_entropy(logits[:512], torch.from_numpy(
                [int(np.flatnonzero((indices >= 0))[0]) if False else 0] * 512), reduction="mean") \
                 if False else None
        head_note = "loaded"
    # diagnostic head: fit on EARLY pairs only, evaluate on LATE
    torch.manual_seed(42)
    diag = torch.nn.Linear(32, 9922)
    opt = torch.optim.Adam(diag.parameters(), lr=1e-2)
    ea, et = torch.from_numpy(early_a.astype(np.int64)), torch.from_numpy(early_t.astype(np.int64))
    for step in range(300):
        idx = torch.randint(0, len(ea), (2048,))
        logits = diag(codes[ea[idx]])
        loss = F.cross_entropy(logits, et[idx])
        opt.zero_grad(); loss.backward(); opt.step()
    diag.eval()
    with torch.no_grad():
        late_logits = diag(codes[torch.from_numpy(late_a.astype(np.int64))])
        ranks = (late_logits > late_logits.gather(1, torch.from_numpy(late_t.astype(np.int64))[:, None])).sum(1) + 1
    direct_eval = {"pairs": int(len(late_a)),
                   "recall@1": float((ranks <= 1).float().mean()),
                   "recall@5": float((ranks <= 5).float().mean()),
                   "recall@10": float((ranks <= 10).float().mean()),
                   "median_rank": float(ranks.median())}
    # structural ranking on late anchors: precision@10 of structural candidates and rank of the top-J candidate
    structural_rows = []
    seen = set()
    for a in late_a.tolist():
        if a in seen:
            continue
        seen.add(a)
        lo, hi = indptr[a], indptr[a + 1]
        if hi <= lo:
            continue
        structural = [(int(b), float(w)) for b, w in zip(indices[lo:hi], weights[lo:hi])]
        if not structural:
            continue
        structural_rows.append((a, structural))
    if structural_rows:
        a_t = torch.tensor([a for a, _ in structural_rows])
        with torch.no_grad():
            lg = diag(codes[a_t])
        precisions = []
        best_ranks = []
        for row, (a, st) in enumerate(structural_rows):
            top10 = set(torch.topk(lg[row], 10).indices.tolist())
            precisions.append(len(top10 & {b for b, _ in st}) / 10.0)
            best = max(st, key=lambda kv: kv[1])[0]
            best_ranks.append(int((lg[row] > lg[row, best]).sum().item()) + 1)
        structural_eval = {"anchors": len(structural_rows),
                           "precision@10": float(np.mean(precisions)),
                           "median_rank_top_jaccard": float(np.median(best_ranks))}
    else:
        structural_eval = {"anchors": 0}
    record = {
        "schema": "genrec.issue353.activation/1",
        "run_id": "stage2_9e17028177284319abf5ca44fdd0c23f",
        "checkpoint_sha256": sha(RUN / "result/rqvae_best.pth"),
        "sid_sha256": sha(RUN / "result/item_sids.json"),
        "trained_head": head_note,
        "coverage": {"anchors_nonempty": int((mode > 0).sum()),
                     "both": int((mode == 3).sum()), "struct_only": int((mode == 2).sum()),
                     "direct_only": int((mode == 1).sum()), "skip": int((mode == 0).sum()),
                     "early_pairs": int(len(early_a)), "late_pairs": int(len(late_a))},
        "direct_eval_early_fit_late": direct_eval,
        "structural_eval_early_fit_late": structural_eval,
        "codes": {"norm_mean": float(codes.norm(dim=1).mean())},
    }
    (OUT / "ACTIVATION_353.json").write_text(json.dumps(record, indent=1))
    print(json.dumps(record, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
