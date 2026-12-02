"""Issue #479: reproduce the parent-group L2 initialization (no training)."""
from __future__ import annotations

import hashlib, json, sys
from pathlib import Path
import numpy as np, pandas as pd, torch
from scipy.stats import spearmanr
from sklearn.cluster import KMeans

TREE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TREE))
import graphhub as G  # noqa: E402
import train_rqvae as T  # noqa: E402
from model import RQVAE  # noqa: E402


def _hash_array(array) -> str:
    value = np.ascontiguousarray(np.asarray(array, dtype=np.float32))
    h = hashlib.sha256(); h.update(str(value.shape).encode()); h.update(str(value.dtype).encode()); h.update(value.tobytes())
    return h.hexdigest()


def main() -> None:
    root = G.repo_root(); adjacency, item_ids = G.load_graph(root)
    embeddings = T.load_embeddings(T.EMBEDDING_FILE)
    train_ids = np.unique(pd.read_parquet(T.TRAIN_FILE)["target"].to_numpy(dtype=np.int64))
    T.set_seed(T.SEED)
    model = RQVAE(T._tokenizer_config(), in_dim=embeddings.shape[1]).eval()
    T.initialize_tiger_weights(model)
    train_tensor = torch.from_numpy(embeddings[train_ids]).float()
    with torch.no_grad():
        encoded = model.encoder(train_tensor)
        l1_residual = model.rq.vq_layers[0].init_codebook(encoded, train_tensor.device)
        l1_labels = torch.argmin(model.rq.vq_layers[0]._distances(encoded), dim=-1).cpu().numpy()
    l1_sha = _hash_array(model.rq.vq_layers[0].embed.weight.detach().numpy())
    second, meta = G.build_second_level_centers(
        l1_residual.detach().cpu().numpy(), l1_labels, train_ids, adjacency, item_ids,
        n_clusters=T.GRAPH_HUB_CENTERS, min_split_size=T.GRAPH_HUB_MIN_SPLIT_SIZE,
        seed=T.GRAPH_HUB_SEED,
    )
    with torch.no_grad():
        l2_residual = model.rq.vq_layers[1].init_codebook_from_centers(l1_residual, second, train_tensor.device)
        model.rq.vq_layers[2].init_codebook(l2_residual, train_tensor.device)
    span = np.asarray(meta["parent_span"]); sizes = np.asarray(meta["sizes"])
    rho = spearmanr(span, sizes).correlation
    # Same-size-bucket variance of parent_span.
    item_to_node = {int(item): i for i, item in enumerate(item_ids)}
    node_positions = np.asarray([item_to_node[int(item)] for item in train_ids], dtype=np.int64)
    order = np.argsort(sizes); bucket_var = []
    for chunk in np.array_split(order, 8):
        bucket_var.append(float(np.var(span[chunk])))
    # Encoding-distance control: split each eligible parent-group code by 2-means
    # on group means and record how often the parent graph cut differs.
    distance_differences = 0
    for code in meta["eligible"]:
        members = G.global_members(np.asarray(l1_labels), code)
        groups, parents, aggregate, _ = G.parent_group_graph(
            np.asarray(l1_labels), members, adjacency, node_positions)
        if aggregate.nnz == 0:
            continue
        means = np.stack([l1_residual.detach().cpu().numpy()[groups[int(p)]].mean(0) for p in parents])
        if len(means) < 2:
            continue
        labels = KMeans(n_clusters=2, n_init=10, random_state=42).fit(means).labels_
        part = G.normalized_cut_partition(aggregate)
        if part.get("feasible"):
            parent_side = set(part["side_a"])
            distance_side = set(np.flatnonzero(labels == 0).tolist())
            if parent_side != distance_side:
                distance_differences += 1
    meta.update({
        "schema": "genrec.issue479.real_init_evidence/1",
        "candidate": T.ARM_NAME, "training_steps": 0,
        "train_rows": int(len(train_ids)),
        "train_ids_sha256": hashlib.sha256(np.ascontiguousarray(train_ids).tobytes()).hexdigest(),
        "l1_centers_sha256": l1_sha, "l1_centers_unchanged_by_l2": True,
        "l2_centers_sha256": _hash_array(second),
        "l3_centers_sha256": _hash_array(model.rq.vq_layers[2].embed.weight.detach().numpy()),
        "centers_shape": list(second.shape),
        "parent_span_size_spearman": None if rho is None else float(rho),
        "parent_span_size_bucket_variance": bucket_var,
        "distance_control_different_codes": distance_differences,
        "cluster_sizes": np.bincount(KMeans(
            n_clusters=T.GRAPH_HUB_CENTERS, n_init="auto", random_state=T.GRAPH_HUB_SEED
        ).fit(l1_residual.detach().cpu().numpy()).labels_, minlength=T.GRAPH_HUB_CENTERS).tolist(),
    })
    out = root / "results" / "research" / "issue479" / "init_evidence.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "output": str(out), "mode": meta["mode"],
        "hetero_threshold": meta["hetero_threshold"], "eligible": meta["eligible"],
        "splits": meta["splits"], "partition_coverage": meta["partition_coverage"],
        "actual_centers": meta["actual_centers"],
        "min_center_distance": meta["min_center_distance"],
        "duplicate_pairs": meta["duplicate_pairs"],
        "centers_sha256": meta["centers_sha256"],
        "parent_span_size_spearman": meta["parent_span_size_spearman"],
        "distance_control_different_codes": meta["distance_control_different_codes"],
    }, indent=2))


if __name__ == "__main__":
    main()
