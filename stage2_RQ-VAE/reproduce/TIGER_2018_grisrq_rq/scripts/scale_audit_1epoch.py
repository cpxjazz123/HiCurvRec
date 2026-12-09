"""Issue #969 1-epoch scale audit for GrIS; no formal Stage2."""
from __future__ import annotations
import json, os, sys
from pathlib import Path
import numpy as np, torch

TREE = Path(__file__).resolve().parents[1]
REPO = TREE.parents[2]
if str(TREE) not in sys.path:
    sys.path.insert(0, str(TREE))
os.environ["GENREC_SINGLE_GPU"] = "1"
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import diagnostics, gris, train_rqvae as trainer
from model.model import RQVAE

OUT = REPO / "results" / "research" / "issue969" / "scale_audit_run"
OUT.mkdir(parents=True, exist_ok=True)
trainer.RESULT_DIR = OUT
trainer.OUTPUT_SID = OUT / "sids_for_hgrec.npy"
trainer.OUTPUT_JSON = OUT / "item_sids.json"
trainer.CHECKPOINT = OUT / "rqvae_best.pth"
trainer.LOG_DIR = OUT / "logs"
trainer.METRICS_PATH = OUT / "training_metrics.jsonl"
trainer.EPOCHS = 1
trainer.EVAL_INTERVAL = 1
trainer.NUM_WORKERS = 0


def fused_for(embeddings, frame, device):
    cache = OUT / "fused_features.pt"
    if cache.is_file():
        return torch.load(cache).cpu(), gris.build_item_graph(
            [[int(v) for v in h] + [int(t)] for h, t in
             zip(frame["history"].to_numpy(), frame["target"].to_numpy())], len(embeddings))
    seqs = [[int(v) for v in h] + [int(t)] for h, t in
            zip(frame["history"].to_numpy(), frame["target"].to_numpy())]
    graph = gris.build_item_graph(seqs, len(embeddings))
    adj = gris.gcn_normalized_adjacency(
        torch.stack([graph["src"], graph["dst"]]), graph["weight"], len(embeddings), device=device)
    with torch.no_grad():
        fused = gris.appnp_propagate(torch.from_numpy(embeddings).to(device), adj,
                                     trainer.GRAPH_ALPHA, trainer.GRAPH_STEPS).cpu()
    if trainer.INPUT_STANDARDIZE:
        fused = (fused - fused.mean(dim=0)) / fused.std(dim=0, unbiased=False).clamp_min(1e-6)
    return fused, graph


def post_diagnostics():
    embeddings = trainer.load_embeddings(trainer.EMBEDDING_FILE)
    frame = __import__("pandas").read_parquet(trainer.TRAIN_FILE)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    fused, graph = fused_for(embeddings, frame, device)
    model = RQVAE(trainer._tokenizer_config(), in_dim=embeddings.shape[1]).to(device)
    ck = torch.load(trainer.CHECKPOINT, map_location=device)
    model.load_state_dict(ck["state_dict"])
    model.eval()
    with torch.no_grad():
        live = diagnostics.codebook_diagnostics(model, torch.from_numpy(embeddings))
        restored = model.get_indices(torch.from_numpy(embeddings).to(device)).cpu().numpy().astype(np.int64)
    exported = np.load(trainer.OUTPUT_SID).astype(np.int64)[:, :3]
    live["reload_differing_items"] = int((restored != exported).any(axis=1).sum())
    live["graph"] = {"edges": graph["undirected_edges"],
                     "directed_edges": graph["directed_edges"],
                     "total_weight": graph["total_weight"]}
    live["checkpoint_graph"] = ck.get("graph")
    return live


def main():
    audit = {"batches": []}
    trainer.main(scale_audit=audit)
    rows = [json.loads(line) for line in
            trainer.METRICS_PATH.read_text(encoding="utf-8").splitlines() if line.strip()]
    start = next(r for r in rows if r.get("event") == "train_start")
    epoch_row = [r for r in rows if r.get("event") == "train" and r.get("epoch") == 1][-1]
    batches = audit["batches"]
    names = ("reconstruction", "quantization", "graph")
    losses = {n: float(np.mean([b["losses"][n] for b in batches])) for n in names}
    shares = {n: float(np.mean([b["grad_norm_share"][n] for b in batches])) for n in names}
    post = post_diagnostics()
    payload = {"epochs": 1, "batch_size_per_rank": start.get("batch_size_per_rank"),
               "world_size": start.get("world_size", 1), "lr": trainer.LR,
               "optimizer": trainer.OPTIMIZER, "weight_decay": trainer.WEIGHT_DECAY,
               "beta": trainer.BETA, "graph_alpha": trainer.GRAPH_ALPHA,
               "graph_steps": trainer.GRAPH_STEPS, "graph_tau": trainer.GRAPH_TAU,
               "graph_beta": trainer.GRAPH_BETA, "num_anchors": trainer.NUM_ANCHORS,
               "per_batch_optimizer_step": bool(start.get("per_batch_optimizer_step")),
               "steps_per_epoch": int(start.get("steps_per_epoch", 0)),
               "total_steps": int(start.get("total_steps", 0)),
               "losses": losses,
               "grad_norm_share": shares,
               "grad_norm_scope": "encoder.rq.decoder",
               "audit_batches": len(batches),
               "collision_after_1_epoch": float(epoch_row["collision"]),
               "raw_unique_after_1_epoch": int(epoch_row["raw_unique"]),
               "post_diagnostics": post,
               "sigma2_mode": "1.0*Var(Z)",
               "metrics": str(trainer.METRICS_PATH.relative_to(REPO))}
    (OUT.parent / "scale_audit.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps({k: payload[k] for k in ("steps_per_epoch", "losses", "grad_norm_share",
                                               "collision_after_1_epoch", "post_diagnostics")},
                     indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
