#!/usr/bin/env python3
"""RQ2 experiments: motif predictive value and multi-motif complementarity.

Experiment 1 compares the three local 4-node motif views (P4, K1,3, C4) under
the same next-item ranking task and analyses overlap of successful predictions.
Experiment 2 compares full co-purchase graph, three single motifs, multi-motif
uniform fusion and multi-motif task-oriented fusion under one frozen protocol.

All representations use the v3 MotifGraphSID structural-learning setup:
  * prefixed training graph built from train.parquet user histories;
  * motif-edge weighted adjacency -> diffusion operator S + 0.5 S^2 -> rank-32
    truncated SVD coordinates;
  * identical common valid item support and identical train/valid/test events;
  * same ViewFusion architecture, candidate table, full-catalog Euclidean CE,
    epochs=500, batch=2048, lr=1e-3, seed=42.
No RQ-VAE, SID export or Stage3 T5 is trained here.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path

for _key, _value in {
    "OMP_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "OPENBLAS_NUM_THREADS": "1",
    "VECLIB_MAXIMUM_THREADS": "1",
    "NUMEXPR_NUM_THREADS": "1",
    "PYTHONHASHSEED": "42",
    "CUBLAS_WORKSPACE_CONFIG": ":4096:8",
}.items():
    os.environ[_key] = _value

import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch
import torch.nn as nn
import torch.nn.functional as F


def repo_root() -> Path:
    here = Path(__file__).resolve()
    for candidate in (here, *here.parents):
        if (candidate / "stage2_RQ-VAE").is_dir() and (candidate / "results").is_dir():
            return candidate
    raise FileNotFoundError("repository root not found above " + str(here))


REPO = repo_root()
V3_TREE = REPO / "stage2_RQ-VAE" / "_archive" / "TIGER_2018_motifgraphsid_v3_rq"
sys.path.insert(0, str(V3_TREE))
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
from tools.research.motif_view_contract import build_views_contract  # noqa: E402
import motifgraphsid as M  # noqa: E402

OUT_DIR = REPO / "results" / "research" / "rq2_motif_predictive_value"
CACHE_PATH = OUT_DIR / "rq2_dataset_cache.npz"
METADATA_PATH = OUT_DIR / "rq2_dataset_metadata.json"
ARMS = (
    "full_graph",
    "p4",
    "k13",
    "c4",
    "uniform_fusion",
    "task_fusion",
)
ARM_LABELS = {
    "full_graph": "完整共购图",
    "p4": "四节点链 P4",
    "k13": "三叶星形 K1,3",
    "c4": "无弦四环 C4",
    "uniform_fusion": "多模体均匀融合",
    "task_fusion": "多模体任务导向融合",
}
SINGLE_MOTIF_ARMS = ("p4", "k13", "c4")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def collect_train_data(train_path: Path):
    frame = pd.read_parquet(train_path)
    last = frame.groupby("user", sort=False).tail(1)
    left: list[int] = []
    right: list[int] = []
    anchors: list[int] = []
    targets: list[int] = []
    catalog_set: set[int] = set(int(x) for x in frame["target"].unique())
    for history, target in zip(last["history"], last["target"]):
        sequence = [int(item) for item in history]
        if not sequence:
            raise ValueError("last training row has an empty history")
        catalog_set.update(sequence)
        for a, b in zip(sequence[:-1], sequence[1:]):
            if a != b:
                left.extend([a, b])
                right.extend([b, a])
        anchors.append(sequence[-1])
        targets.append(int(target))
    item_ids = np.load(
        REPO / "assets" / "behavior_graph_2018" / "item_ids.npy",
        allow_pickle=False,
    )
    n = int(len(item_ids))
    if not np.array_equal(np.asarray(item_ids, dtype=np.int64), np.arange(n, dtype=np.int64)):
        raise ValueError("item_ids.npy is not contiguous")
    prefix_graph = sp.csr_matrix(
        (np.ones(len(left), dtype=np.int8), (left, right)), shape=(n, n)
    )
    prefix_graph.sum_duplicates()
    prefix_graph.data[:] = 1
    prefix_graph.eliminate_zeros()
    catalog_ids = np.asarray(sorted(catalog_set), dtype=np.int64)
    return np.asarray(anchors, dtype=np.int64), np.asarray(targets, dtype=np.int64), catalog_ids, prefix_graph


def collect_eval_events(path: Path):
    frame = pd.read_parquet(path)
    anchors: list[int] = []
    targets: list[int] = []
    for history, target in zip(frame["history"], frame["target"]):
        sequence = [int(item) for item in history]
        if not sequence:
            continue
        anchors.append(sequence[-1])
        targets.append(int(target))
    return np.asarray(anchors, dtype=np.int64), np.asarray(targets, dtype=np.int64)


def prepare_dataset() -> dict:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    train_path = REPO / "results" / "stage0_build_parquet_2018" / "train.parquet"
    valid_path = REPO / "results" / "stage0_build_parquet_2018" / "valid.parquet"
    test_path = REPO / "results" / "stage0_build_parquet_2018" / "test.parquet"
    item_path = REPO / "assets" / "behavior_graph_2018" / "item_ids.npy"
    M.verify_file_sha256(train_path, M.TRAIN_SHA256, "train.parquet")
    M.verify_file_sha256(item_path, M.ITEMS_SHA256, "item_ids.npy")

    train_anchors, train_targets, catalog_ids, prefix_graph = collect_train_data(train_path)
    n = int(prefix_graph.shape[0])
    print(
        f"[rq2] nodes={n} prefix_edges={prefix_graph.nnz // 2} "
        f"train_events={len(train_anchors)} catalog={len(catalog_ids)}",
        flush=True,
    )
    t0 = time.time()
    weights = M.motif_edge_weights(prefix_graph)
    print(f"[rq2] motif edge weights {time.time() - t0:.2f}s", flush=True)
    motif_views: dict[str, np.ndarray] = {}
    motif_valid: dict[str, np.ndarray] = {}
    for index, name in enumerate(M.MOTIF_NAMES):
        t0 = time.time()
        operator = M.motif_diffusion(weights[name], second_order=M.SECOND_ORDER)
        coords, valid = M.truncated_view_coordinates(
            operator, rank=M.VIEW_DIM, seed=M.SEED + index
        )
        print(
            f"[rq2] motif={name} op_nnz={operator.nnz} valid={int(valid.sum())} "
            f"svd={time.time() - t0:.1f}s",
            flush=True,
        )
        motif_views[name] = coords
        motif_valid[name] = valid
    t0 = time.time()
    full_operator = M.motif_diffusion(prefix_graph, second_order=M.SECOND_ORDER)
    full_coords, full_valid = M.truncated_view_coordinates(
        full_operator, rank=M.VIEW_DIM, seed=M.SEED
    )
    print(
        f"[rq2] full_graph op_nnz={full_operator.nnz} valid={int(full_valid.sum())} "
        f"svd={time.time() - t0:.1f}s",
        flush=True,
    )

    common_valid = (
        motif_valid["P4"]
        & motif_valid["K1,3"]
        & motif_valid["C4"]
        & full_valid
    )
    train_keep = common_valid[train_anchors] & np.isin(train_targets, catalog_ids)
    train_anchors = train_anchors[train_keep]
    train_targets = train_targets[train_keep]
    valid_anchors, valid_targets = collect_eval_events(valid_path)
    valid_keep = common_valid[valid_anchors] & np.isin(valid_targets, catalog_ids)
    valid_anchors = valid_anchors[valid_keep]
    valid_targets = valid_targets[valid_keep]
    test_anchors, test_targets = collect_eval_events(test_path)
    test_keep = common_valid[test_anchors] & np.isin(test_targets, catalog_ids)
    test_anchors = test_anchors[test_keep]
    test_targets = test_targets[test_keep]
    if len(train_anchors) == 0 or len(valid_anchors) == 0 or len(test_anchors) == 0:
        raise RuntimeError("empty common-support RQ2 event split")

    np.savez(
        CACHE_PATH,
        view_p4=motif_views["P4"].astype(np.float32),
        valid_p4=motif_valid["P4"].astype(np.uint8),
        view_k13=motif_views["K1,3"].astype(np.float32),
        valid_k13=motif_valid["K1,3"].astype(np.uint8),
        view_c4=motif_views["C4"].astype(np.float32),
        valid_c4=motif_valid["C4"].astype(np.uint8),
        view_full=full_coords.astype(np.float32),
        valid_full=full_valid.astype(np.uint8),
        catalog_ids=catalog_ids.astype(np.int64),
        train_anchors=train_anchors.astype(np.int64),
        train_targets=train_targets.astype(np.int64),
        valid_anchors=valid_anchors.astype(np.int64),
        valid_targets=valid_targets.astype(np.int64),
        test_anchors=test_anchors.astype(np.int64),
        test_targets=test_targets.astype(np.int64),
    )
    metadata = {
        "schema": "genrec.rq2_motif_predictive_value.dataset/1",
        "train_path": str(train_path.relative_to(REPO)),
        "train_sha256": sha256_file(train_path),
        "valid_path": str(valid_path.relative_to(REPO)),
        "valid_sha256": sha256_file(valid_path),
        "test_path": str(test_path.relative_to(REPO)),
        "test_sha256": sha256_file(test_path),
        "second_order": float(M.SECOND_ORDER),
        "view_dim": int(M.VIEW_DIM),
        "seed": int(M.SEED),
        "nodes": n,
        "prefix_edges": int(prefix_graph.nnz // 2),
        "catalog_size": int(len(catalog_ids)),
        "common_valid_items": int(common_valid.sum()),
        "motif_valid_items": {name: int(mask.sum()) for name, mask in motif_valid.items()},
        "full_valid_items": int(full_valid.sum()),
        "train_events": int(len(train_anchors)),
        "valid_events": int(len(valid_anchors)),
        "test_events": int(len(test_anchors)),
        "protocol": {
            "epochs": int(M.FUSION_EPOCHS),
            "batch_size": int(M.FUSION_BATCH_SIZE),
            "lr": float(M.FUSION_LR),
            "weight_decay": float(M.FUSION_WEIGHT_DECAY),
            "candidate_weight_decay": float(M.CANDIDATE_WEIGHT_DECAY),
            "view_normalize": bool(M.VIEW_NORMALIZE),
            "fuse_normalize": bool(M.FUSE_NORMALIZE),
            "seed": int(M.SEED),
            "loss": "full_catalog_euclidean_cross_entropy",
        },
    }
    metadata["canonical_views"] = build_views_contract(CACHE_PATH)
    METADATA_PATH.write_text(json.dumps(metadata, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(metadata, indent=2, ensure_ascii=False))
    return metadata


def load_views(cache: dict, arm: str):
    if arm == "full_graph":
        return [cache["view_full"]], [cache["valid_full"]], False
    if arm == "p4":
        return [cache["view_p4"]], [cache["valid_p4"]], False
    if arm == "k13":
        return [cache["view_k13"]], [cache["valid_k13"]], False
    if arm == "c4":
        return [cache["view_c4"]], [cache["valid_c4"]], False
    views = [
        cache["view_p4"],
        cache["view_k13"],
        cache["view_c4"],
    ]
    valid = [
        cache["valid_p4"],
        cache["valid_k13"],
        cache["valid_c4"],
    ]
    return views, valid, arm == "uniform_fusion"


def eval_split(fusion, candidates, views_t, valid_t, anchors: np.ndarray,
               targets: np.ndarray, catalog_ids: np.ndarray, device: torch.device,
               batch_size: int = 2048) -> tuple[dict, np.ndarray]:
    fusion.eval()
    candidates.eval()
    catalog_index = {int(item): idx for idx, item in enumerate(catalog_ids)}
    target_idx = np.asarray([catalog_index[int(t)] for t in targets], dtype=np.int64)
    anchor_t = torch.as_tensor(anchors, dtype=torch.long, device=device)
    target_t = torch.as_tensor(target_idx, dtype=torch.long, device=device)
    hits = {1: 0, 5: 0, 10: 0}
    hit10 = np.zeros(len(anchors), dtype=bool)
    with torch.no_grad():
        fused_all, _ = fusion(views_t, valid_t)
        for start in range(0, len(anchors), batch_size):
            stop = min(start + batch_size, len(anchors))
            logits = fused_all[anchor_t[start:stop]] @ candidates.weight.t()
            top10 = torch.topk(logits, k=min(10, logits.shape[1]), dim=1).indices
            eq = top10 == target_t[start:stop].unsqueeze(1)
            for k in (1, 5, 10):
                hits[k] += int(eq[:, :k].any(dim=1).sum().item())
            hit10[start:stop] = eq.any(dim=1).detach().cpu().numpy()
    n = max(len(anchors), 1)
    summary = {
        "n_events": int(len(anchors)),
        "recall_at_1": hits[1] / n,
        "recall_at_5": hits[5] / n,
        "recall_at_10": hits[10] / n,
        "hits_at_1": int(hits[1]),
        "hits_at_5": int(hits[5]),
        "hits_at_10": int(hits[10]),
    }
    return summary, hit10


def train_arm(arm: str, device_name: str, *, epochs: int | None = None) -> dict:
    if not CACHE_PATH.is_file():
        raise FileNotFoundError(f"run --prepare first; missing {CACHE_PATH}")
    metadata = json.loads(METADATA_PATH.read_text())
    cache = dict(np.load(CACHE_PATH, allow_pickle=False))
    views, valid, uniform_attention = load_views(cache, arm)
    catalog_ids = np.asarray(cache["catalog_ids"], dtype=np.int64)
    train_anchors = np.asarray(cache["train_anchors"], dtype=np.int64)
    train_targets = np.asarray(cache["train_targets"], dtype=np.int64)
    valid_anchors = np.asarray(cache["valid_anchors"], dtype=np.int64)
    valid_targets = np.asarray(cache["valid_targets"], dtype=np.int64)
    test_anchors = np.asarray(cache["test_anchors"], dtype=np.int64)
    test_targets = np.asarray(cache["test_targets"], dtype=np.int64)
    seed = int(M.SEED)
    n_epochs = int(M.FUSION_EPOCHS if epochs is None else epochs)
    batch_size = int(M.FUSION_BATCH_SIZE)
    device = torch.device(device_name)
    torch.manual_seed(seed)
    np.random.seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    views_t = [torch.as_tensor(v, dtype=torch.float32, device=device) for v in views]
    valid_t = [torch.as_tensor(v.astype(bool), dtype=torch.bool, device=device) for v in valid]
    fusion = M.ViewFusion(
        num_views=len(views),
        view_dim=int(M.VIEW_DIM),
        fusion_dim=int(M.FUSION_DIM),
    ).to(device)
    if uniform_attention:
        for scorer in fusion.scorers:
            nn.init.zeros_(scorer.weight)
            nn.init.zeros_(scorer.bias)
            for parameter in scorer.parameters():
                parameter.requires_grad_(False)
    catalog_index = {int(item): idx for idx, item in enumerate(catalog_ids)}
    target_idx = np.asarray([catalog_index[int(t)] for t in train_targets], dtype=np.int64)
    anchor_t = torch.as_tensor(train_anchors, dtype=torch.long, device=device)
    target_t = torch.as_tensor(target_idx, dtype=torch.long, device=device)
    candidates = nn.Embedding(len(catalog_ids), fusion.fusion_dim).to(device)
    nn.init.xavier_normal_(candidates.weight)
    fusion_parameters = [p for p in fusion.parameters() if p.requires_grad]
    candidate_parameters = list(candidates.parameters())
    parameters = fusion_parameters + candidate_parameters
    optimizer = torch.optim.AdamW(
        [
            {"params": fusion_parameters, "weight_decay": float(M.FUSION_WEIGHT_DECAY)},
            {"params": candidate_parameters, "weight_decay": float(M.CANDIDATE_WEIGHT_DECAY)},
        ],
        lr=float(M.FUSION_LR),
    )
    generator = torch.Generator(device="cpu").manual_seed(seed)
    event_count = len(train_anchors)
    first_loss = None
    last_loss = None
    t0 = time.time()
    for epoch in range(1, n_epochs + 1):
        fusion.train()
        candidates.train()
        permutation = torch.randperm(event_count, generator=generator)
        losses = []
        for start in range(0, event_count, batch_size):
            batch_indices = permutation[start:start + batch_size].to(device)
            optimizer.zero_grad(set_to_none=True)
            fused_all, _ = fusion(views_t, valid_t)
            query = fused_all[anchor_t[batch_indices]]
            logits = query @ candidates.weight.t()
            loss = F.cross_entropy(logits, target_t[batch_indices])
            if not bool(torch.isfinite(loss)):
                raise RuntimeError(f"non-finite RQ2 training loss at epoch {epoch}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(parameters, 1.0)
            optimizer.step()
            losses.append(float(loss.detach().cpu()))
        mean_loss = float(np.mean(losses)) if losses else 0.0
        if first_loss is None:
            first_loss = mean_loss
        last_loss = mean_loss
        if epoch == 1 or epoch % 50 == 0 or epoch == n_epochs:
            print(
                f"[rq2:{arm}] epoch={epoch}/{n_epochs} loss={mean_loss:.6f} "
                f"elapsed={time.time() - t0:.1f}s",
                flush=True,
            )
    wall_s = time.time() - t0
    splits = {}
    hit_arrays = {}
    for split_name, anchors, targets in (
        ("train", train_anchors, train_targets),
        ("valid", valid_anchors, valid_targets),
        ("test", test_anchors, test_targets),
    ):
        split_summary, hit10 = eval_split(
            fusion,
            candidates,
            views_t,
            valid_t,
            anchors,
            targets,
            catalog_ids,
            device,
        )
        splits[split_name] = split_summary
        hit_arrays[f"{split_name}_top10"] = hit10
    result = {
        "schema": "genrec.rq2_motif_predictive_value.arm/1",
        "arm": arm,
        "label": ARM_LABELS[arm],
        "views": [name for name in (
            ("full_graph",) if arm == "full_graph" else
            ("P4",) if arm == "p4" else
            ("K1,3",) if arm == "k13" else
            ("C4",) if arm == "c4" else ("P4", "K1,3", "C4")
        )],
        "uniform_attention": bool(uniform_attention),
        "device": device_name,
        "epochs": n_epochs,
        "batch_size": batch_size,
        "lr": float(M.FUSION_LR),
        "seed": seed,
        "initial_loss": float(first_loss),
        "final_loss": float(last_loss),
        "wall_time_s": float(wall_s),
        "parameter_count": int(sum(p.numel() for p in parameters)),
        "splits": splits,
    }
    arm_json = OUT_DIR / f"arm_{arm}.json"
    arm_json.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
    np.savez(
        OUT_DIR / f"arm_{arm}_hits.npz",
        train_top10=hit_arrays["train_top10"],
        valid_top10=hit_arrays["valid_top10"],
        test_top10=hit_arrays["test_top10"],
    )
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return result


def mcnemar_exact_p(a_hits: np.ndarray, b_hits: np.ndarray) -> dict:
    from scipy.stats import binomtest

    candidate_only = int(np.sum(a_hits & ~b_hits))
    baseline_only = int(np.sum(~a_hits & b_hits))
    discordant = candidate_only + baseline_only
    if discordant == 0:
        p = 1.0
    else:
        p = float(binomtest(candidate_only, discordant, 0.5).pvalue)
    return {
        "candidate_only": candidate_only,
        "baseline_only": baseline_only,
        "discordant": discordant,
        "mcnemar_exact_p": p,
    }


def aggregate() -> dict:
    if not CACHE_PATH.is_file() or not METADATA_PATH.is_file():
        raise FileNotFoundError("dataset cache missing; run --prepare first")
    metadata = json.loads(METADATA_PATH.read_text())
    cache = dict(np.load(CACHE_PATH, allow_pickle=False))
    arm_results = {}
    arm_hits = {}
    for arm in ARMS:
        json_path = OUT_DIR / f"arm_{arm}.json"
        hits_path = OUT_DIR / f"arm_{arm}_hits.npz"
        if not json_path.is_file() or not hits_path.is_file():
            raise FileNotFoundError(f"missing RQ2 arm output: {arm}")
        arm_results[arm] = json.loads(json_path.read_text())
        hits = dict(np.load(hits_path, allow_pickle=False))
        arm_hits[arm] = {split: hits[f"{split}_top10"].astype(bool) for split in ("train", "valid", "test")}

    single_overlap = {}
    for split in ("valid", "test"):
        hits = {arm: arm_hits[arm][split] for arm in SINGLE_MOTIF_ARMS}
        n = int(len(hits["p4"]))
        subsets: dict[str, int] = {}
        for mask_bits in range(8):
            name = "+".join(
                arm for bit, arm in enumerate(SINGLE_MOTIF_ARMS) if mask_bits & (1 << bit)
            ) or "none"
            selected = np.ones(n, dtype=bool)
            for bit, arm in enumerate(SINGLE_MOTIF_ARMS):
                selected &= hits[arm] if (mask_bits & (1 << bit)) else ~hits[arm]
            subsets[name] = int(selected.sum())
        pairwise = {}
        for i, a in enumerate(SINGLE_MOTIF_ARMS):
            for b in SINGLE_MOTIF_ARMS[i + 1:]:
                pair = mcnemar_exact_p(hits[a], hits[b])
                union = int(np.sum(hits[a] | hits[b]))
                inter = int(np.sum(hits[a] & hits[b]))
                pairwise[f"{a}_vs_{b}"] = {
                    **pair,
                    "a_hits": int(hits[a].sum()),
                    "b_hits": int(hits[b].sum()),
                    "intersection": inter,
                    "jaccard": float(inter / union) if union else 0.0,
                }
        union_all = np.logical_or.reduce([hits[arm] for arm in SINGLE_MOTIF_ARMS])
        inter_all = np.logical_and.reduce([hits[arm] for arm in SINGLE_MOTIF_ARMS])
        single_overlap[split] = {
            "n_events": n,
            "hits": {arm: int(hits[arm].sum()) for arm in SINGLE_MOTIF_ARMS},
            "union_hits": int(union_all.sum()),
            "intersection_hits": int(inter_all.sum()),
            "unique_only": {
                arm: int(np.sum(hits[arm] & ~np.logical_or.reduce(
                    [hits[other] for other in SINGLE_MOTIF_ARMS if other != arm]
                ))) for arm in SINGLE_MOTIF_ARMS
            },
            "exact_subsets": subsets,
            "pairwise": pairwise,
        }

    complementarity = {}
    for split in ("valid", "test"):
        hits = {arm: arm_hits[arm][split] for arm in ARMS}
        single_union = np.logical_or.reduce([hits[arm] for arm in SINGLE_MOTIF_ARMS])
        single_inter = np.logical_and.reduce([hits[arm] for arm in SINGLE_MOTIF_ARMS])
        best_single_arm = max(
            SINGLE_MOTIF_ARMS,
            key=lambda arm: float(arm_results[arm]["splits"][split]["recall_at_10"]),
        )
        comp = {
            "best_single_motif_arm": best_single_arm,
            "best_single_motif_R@10": float(
                arm_results[best_single_arm]["splits"][split]["recall_at_10"]
            ),
            "single_motif_union_hits": int(single_union.sum()),
            "single_motif_intersection_hits": int(single_inter.sum()),
            "single_motif_union_R@10": float(single_union.mean()),
            "fusions": {},
        }
        for fusion_arm in ("uniform_fusion", "task_fusion"):
            fh = hits[fusion_arm]
            comp["fusions"][fusion_arm] = {
                "R@10": float(arm_results[fusion_arm]["splits"][split]["recall_at_10"]),
                "hits": int(fh.sum()),
                "delta_pp_vs_best_single": float(
                    100.0 * (
                        arm_results[fusion_arm]["splits"][split]["recall_at_10"]
                        - arm_results[best_single_arm]["splits"][split]["recall_at_10"]
                    )
                ),
                "fusion_only_vs_single_union": int(np.sum(fh & ~single_union)),
                "single_union_only_vs_fusion": int(np.sum(~fh & single_union)),
                "intersection_with_single_union": int(np.sum(fh & single_union)),
                "fusion_hits_not_all_motifs": int(np.sum(fh & ~single_inter)),
                "mcnemar_vs_best_single": mcnemar_exact_p(fh, hits[best_single_arm]),
            }
        comp["uniform_vs_task"] = {
            "uniform_only": int(np.sum(hits["uniform_fusion"] & ~hits["task_fusion"])),
            "task_only": int(np.sum(~hits["uniform_fusion"] & hits["task_fusion"])),
            **mcnemar_exact_p(hits["task_fusion"], hits["uniform_fusion"]),
        }
        comp["task_fusion_vs_full_graph"] = mcnemar_exact_p(
            hits["task_fusion"], hits["full_graph"]
        )
        comp["task_fusion_vs_full_graph"]["full_graph_hits"] = int(hits["full_graph"].sum())
        comp["task_fusion_vs_full_graph"]["task_fusion_hits"] = int(hits["task_fusion"].sum())
        comp["uniform_fusion_vs_full_graph"] = mcnemar_exact_p(
            hits["uniform_fusion"], hits["full_graph"]
        )
        comp["uniform_fusion_vs_full_graph"]["full_graph_hits"] = int(hits["full_graph"].sum())
        comp["uniform_fusion_vs_full_graph"]["uniform_fusion_hits"] = int(
            hits["uniform_fusion"].sum()
        )
        complementarity[split] = comp

    results = {
        "schema": "genrec.rq2_motif_predictive_value.results/1",
        "metadata": metadata,
        "arms": {
            arm: {
                "label": ARM_LABELS[arm],
                "views": arm_results[arm]["views"],
                "uniform_attention": arm_results[arm]["uniform_attention"],
                "wall_time_s": arm_results[arm]["wall_time_s"],
                "initial_loss": arm_results[arm]["initial_loss"],
                "final_loss": arm_results[arm]["final_loss"],
                "splits": arm_results[arm]["splits"],
            }
            for arm in ARMS
        },
        "experiment1_success_overlap": single_overlap,
        "experiment2_complementarity": complementarity,
    }
    result_path = OUT_DIR / "rq2_results.json"
    result_path.write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n")

    lines = [
        "# RQ2: 不同模体的预测价值与多模体互补性实验",
        "",
        "## 0. 实验口径",
        "",
        "- 数据：Amazon-2018 Instruments；结构表示学习只使用训练前缀图与训练转移，不训练 RQ-VAE 或 Stage3 T5。",
        f"- 共同有效商品集合：{metadata['common_valid_items']} / {metadata['nodes']} 个商品同时在 P4、K1,3、C4 和完整共购图视图中有非零扩散行。",
        f"- 训练事件：{metadata['train_events']}；valid 事件：{metadata['valid_events']}；test 事件：{metadata['test_events']}；候选 catalog：{metadata['catalog_size']}。",
        "- 六种表示与四个单视图实验共享完全相同的训练事件、评测事件、catalog、ViewFusion 结构、full-catalog Euclidean CE、500 epochs、batch 2048、lr 1e-3、候选表权重衰减 0.1、seed 42。",
        "- 多模体均匀融合：保留每视图投影与候选表训练，但冻结注意力 scorer 为零，使有效视图的注意力权重固定为均匀分布；任务导向融合：注意力 scorer 可学习。",
        "- 所有表示均使用 `S + 0.5 S^2` 对称归一化扩散与 rank-32 截断 SVD；完整共购图直接使用前缀共购图作为扩散输入。",
        "",
        "## 1. 实验一：不同局部连接模式的预测价值",
        "",
        "- 比较三种单模体表示 P4、K1,3、C4 在同一 next-item ranking 任务上的 Recall@10，并分析同一评测事件上命中集合的差异（unique-only、交集、精确子集、配对 McNemar 精确检验与 Jaccard）。",
        "",
        "| 表示方式 | valid R@10 | test R@10 | test R@5 | test R@1 |",
        "|---|---:|---:|---:|---:|",
    ]
    for arm in ("p4", "k13", "c4"):
        sp = arm_results[arm]["splits"]
        lines.append(
            f"| {ARM_LABELS[arm]} | {sp['valid']['recall_at_10']:.6f} | "
            f"{sp['test']['recall_at_10']:.6f} | {sp['test']['recall_at_5']:.6f} | "
            f"{sp['test']['recall_at_1']:.6f} |"
        )
    lines += [
        "",
        "### 实验一：同事件命中差异（valid / test）",
        "",
    ]
    for split in ("valid", "test"):
        s = single_overlap[split]
        lines.append(
            f"- {split}（n={s['n_events']}）：hits P4={s['hits']['p4']}，"
            f"K1,3={s['hits']['k13']}，C4={s['hits']['c4']}；三模体并集 hits={s['union_hits']}，"
            f"三者交集={s['intersection_hits']}；unique-only P4={s['unique_only']['p4']}，"
            f"K1,3={s['unique_only']['k13']}，C4={s['unique_only']['c4']}。"
        )
        for key, pair in s["pairwise"].items():
            lines.append(
                f"  - {key}: Jaccard={pair['jaccard']:.4f}, "
                f"candidate_only={pair['candidate_only']}, baseline_only={pair['baseline_only']}, "
                f"McNemar exact p={pair['mcnemar_exact_p']:.4g}"
            )
    lines += [
        "",
        "## 2. 实验二：多模体预测信息的互补性",
        "",
        "| 结构表示方式 | valid R@10 | test R@10 | test R@5 | test R@1 | 训练耗时(s) |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for arm in ARMS:
        sp = arm_results[arm]["splits"]
        lines.append(
            f"| {ARM_LABELS[arm]} | {sp['valid']['recall_at_10']:.6f} | "
            f"{sp['test']['recall_at_10']:.6f} | {sp['test']['recall_at_5']:.6f} | "
            f"{sp['test']['recall_at_1']:.6f} | {arm_results[arm]['wall_time_s']:.1f} |"
        )
    lines += [
        "",
        "### 互补性统计",
        "",
    ]
    for split in ("valid", "test"):
        comp = complementarity[split]
        lines.append(
            f"- {split}：最佳单模体 {comp['best_single_motif_arm']} R@10={comp['best_single_motif_R@10']:.6f}；"
            f"三单模体并集 hits={comp['single_motif_union_hits']}（并集 R@10={comp['single_motif_union_R@10']:.6f}），"
            f"交集 hits={comp['single_motif_intersection_hits']}。"
        )
        for fusion_arm in ("uniform_fusion", "task_fusion"):
            f = comp["fusions"][fusion_arm]
            lines.append(
                f"  - {ARM_LABELS[fusion_arm]}：R@10={f['R@10']:.6f}，"
                f"相对最佳单模体 {f['delta_pp_vs_best_single']:+.3f}pp；"
                f"fusion_only_vs_single_union={f['fusion_only_vs_single_union']}，"
                f"single_union_only_vs_fusion={f['single_union_only_vs_fusion']}，"
                f"命中但非三单模体全中={f['fusion_hits_not_all_motifs']}；"
                f"vs 最佳单模体 McNemar p={f['mcnemar_vs_best_single']['mcnemar_exact_p']:.4g}。"
            )
        lines.append(
            f"  - 任务导向融合 vs 均匀融合：task_only={comp['uniform_vs_task']['task_only']}，"
            f"uniform_only={comp['uniform_vs_task']['uniform_only']}，"
            f"McNemar p={comp['uniform_vs_task']['mcnemar_exact_p']:.4g}。"
        )
        lines.append(
            f"  - 任务导向融合 vs 完整共购图：hits "
            f"{comp['task_fusion_vs_full_graph']['task_fusion_hits']} vs "
            f"{comp['task_fusion_vs_full_graph']['full_graph_hits']}，"
            f"McNemar p={comp['task_fusion_vs_full_graph']['mcnemar_exact_p']:.4g}；"
            f"均匀融合 vs 完整共购图：hits "
            f"{comp['uniform_fusion_vs_full_graph']['uniform_fusion_hits']} vs "
            f"{comp['uniform_fusion_vs_full_graph']['full_graph_hits']}，"
            f"McNemar p={comp['uniform_fusion_vs_full_graph']['mcnemar_exact_p']:.4g}。"
        )
    lines += [
        "",
        "## 3. 输出",
        "",
        f"- 汇总 JSON：`{result_path.relative_to(REPO)}`",
        f"- 数据 cache 元数据：`{METADATA_PATH.relative_to(REPO)}`",
        "- 每个 arm 的 JSON 与命中数组位于同目录 `arm_<arm>.json`、`arm_<arm>_hits.npz`。",
    ]
    report_path = OUT_DIR / "REPORT_RQ2_MOTIF_PREDICTIVE_VALUE.md"
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(report_path)
    print(result_path)
    return results


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--arm", choices=ARMS)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--aggregate", action="store_true")
    args = parser.parse_args()
    if args.prepare:
        prepare_dataset()
    if args.arm:
        train_arm(args.arm, args.device)
    if args.aggregate:
        aggregate()
    if not (args.prepare or args.arm or args.aggregate):
        prepare_dataset()
        device = "cuda:0" if torch.cuda.is_available() else "cpu"
        for arm in ARMS:
            train_arm(arm, device)
        aggregate()


if __name__ == "__main__":
    main()
