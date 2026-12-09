"""Issue #969 50-epoch dynamics sentinel for GrIS; no formal Stage2."""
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

OUT = REPO / "results" / "research" / "issue969" / "sentinel"
OUT.mkdir(parents=True, exist_ok=True)
trainer.RESULT_DIR = OUT
trainer.OUTPUT_SID = OUT / "sids_for_hgrec.npy"
trainer.OUTPUT_JSON = OUT / "item_sids.json"
trainer.CHECKPOINT = OUT / "rqvae_best.pth"
trainer.LOG_DIR = OUT / "logs"
trainer.METRICS_PATH = OUT / "training_metrics.jsonl"
trainer.EPOCHS = 50
trainer.EVAL_INTERVAL = 5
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


def reload_check():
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
    payload = json.loads(trainer.OUTPUT_JSON.read_text())
    official = np.asarray([payload[str(i)][:3] for i in range(len(payload))])
    result = {"items": int(len(official)),
              "differing_items": int((restored != official).any(axis=1).sum()),
              "raw_collision": live["collision"], "reported_collision": ck.get("collision"),
              "diagnostics": live, "graph": {"edges": graph["undirected_edges"],
                                              "directed_edges": graph["directed_edges"],
                                              "total_weight": graph["total_weight"]},
              "checkpoint_graph": ck.get("graph")}
    (OUT / "reload.json").write_text(json.dumps(result, indent=2) + "\n")
    if result["differing_items"] != 0:
        print("[reload] differing_items=%d" % result["differing_items"], flush=True)
    return result


def main():
    trainer.main()
    rows = [json.loads(line) for line in
            trainer.METRICS_PATH.read_text(encoding="utf-8").splitlines() if line.strip()]
    start = next(r for r in rows if r.get("event") == "train_start")
    end = next(r for r in rows if r.get("event") == "train_end")
    train_rows = [r for r in rows if r.get("event") == "train"]
    reload = reload_check()
    live = reload["diagnostics"]
    trend = [{"epoch": int(r["epoch"]), "collision": float(r["collision"]),
              "raw_unique": int(r["raw_unique"]), "recon": float(r.get("recon", 0.0)),
              "quant": float(r.get("quant", 0.0)), "graph": float(r.get("graph", 0.0)),
              "lr": float(r.get("lr", 0.0))} for r in train_rows if "collision" in r]
    payload = {"epochs": trainer.EPOCHS, "eval_interval": trainer.EVAL_INTERVAL,
               "batch_size_per_rank": start.get("batch_size_per_rank"),
               "world_size": start.get("world_size", 1), "lr": trainer.LR,
               "optimizer": trainer.OPTIMIZER, "weight_decay": trainer.WEIGHT_DECAY,
               "beta": trainer.BETA, "graph_alpha": trainer.GRAPH_ALPHA,
               "graph_steps": trainer.GRAPH_STEPS, "graph_tau": trainer.GRAPH_TAU,
               "graph_beta": trainer.GRAPH_BETA, "num_anchors": trainer.NUM_ANCHORS,
               "per_batch_optimizer_step": start.get("per_batch_optimizer_step"),
               "steps_per_epoch": start.get("steps_per_epoch"),
               "total_steps": start.get("total_steps"),
               "metrics": live, "graph": reload["graph"],
               "checkpoint_graph": reload["checkpoint_graph"], "trend": trend,
               "final_epoch_row": {k: train_rows[-1].get(k) for k in
                                   ("epoch", "loss", "recon", "quant", "graph", "lr")},
               "train_end": {k: end.get(k) for k in
                             ("final_collision", "unique_after_extend", "total_wall_time_s")},
               "reload_differing_items": reload["differing_items"],
               "sigma2_mode": "1.0*Var(Z)",
               "metrics_jsonl": str(trainer.METRICS_PATH.relative_to(REPO)),
               "policy": "50-epoch short-run diagnostics; not a formal Stage2 run"}
    (OUT.parent / "dynamics_sentinel.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps({k: payload[k] for k in ("epochs", "steps_per_epoch", "metrics", "graph",
                                               "reload_differing_items")}, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
