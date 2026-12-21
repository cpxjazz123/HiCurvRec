#!/usr/bin/env python3
"""Revised RQ3 P3: SID sharing, quantization retention and gate status."""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import torch
from scipy.spatial.distance import cdist
from scipy.stats import spearmanr

REPO = Path(__file__).resolve().parents[2]
OUT_DIR = REPO / "results/research/rq3_revision2"
CLUSTER_PATH = REPO / "results/research/rq3_revision/p0_clusters.npz"
RADIAL_TREE = REPO / "stage2_RQ-VAE/_archive/TIGER_2018_motifgraphsid_rq3rev2_rms_rq"
RADIAL_RUN_ID = "stage2_52bfe52ecff5430b818fb512d055c2fd"
RADIAL_SID = (
    REPO / "results/stage2_RQ-VAE/_runs" / RADIAL_RUN_ID
    / RADIAL_TREE.name / "result/item_sids.json"
)
RADIAL_RESULT = RADIAL_SID.parent
RADIAL_ARM = RADIAL_TREE.name
RADIAL_SID_SHA = "9caf95a7c5dc2a1cc320616bc163d049d78424b3dd6830d5e30a592e5336e7b0"
EUCLID_RUN_ID = "stage2_bf824f427ce640c5892d4158366faa31"
EUCLID_ARM = "TIGER_2018_motifgraphsid_v3_rq"
EUCLID_SID = (
    REPO / "results/stage2_RQ-VAE/_runs" / EUCLID_RUN_ID
    / EUCLID_ARM / "result/item_sids.json"
)
EUCLID_RESULT = EUCLID_SID.parent
EUCLID_SID_SHA = "416021b4f405d402146a677f8510aa3d6dece385f0deafb4b8c93246ad17430c"
EUCLID_METRIC = (
    REPO / "results/stage2_RQ-VAE" / EUCLID_ARM / "stage2_metrics"
    / f"{EUCLID_SID_SHA}.json"
)
RADIAL_METRIC = (
    REPO / "results/stage2-RQ-VAE"
)
RADIAL_METRIC = (
    REPO / "results/stage2_RQ-VAE" / RADIAL_ARM / "stage2_metrics"
    / f"{RADIAL_SID_SHA}.json"
)
RADIAL_TARGET = OUT_DIR / "targets/R_H_rms_target.npz"
EUCLID_TARGET = REPO / "results/research/motifgraphsid/motifgraphsid_target_v3.npz"
SAMPLE_PAIRS = 100000
SEED = 42
NEIGHBOR_K = 10


def write_report_marker():
    pass


def load_sids(path: Path):
    payload = json.loads(path.read_text(encoding="utf-8"))
    array = np.asarray([payload[str(i)] for i in range(len(payload))], dtype=np.int64)
    return array


def encode_prefix(sid: np.ndarray, depth: int) -> np.ndarray:
    key = np.zeros(len(sid), dtype=np.int64)
    for level in range(depth):
        key = key * 256 + sid[:, level]
    return key


def prefix_match(key: np.ndarray, pair_i, pair_j) -> np.ndarray:
    return key[pair_i] == key[pair_j]


def neighbor_purity(distance, labels, k=NEIGHBOR_K):
    work = distance.copy()
    np.fill_diagonal(work, np.inf)
    neighbors = np.argpartition(work, kth=k - 1, axis=1)[:, :k]
    return float((labels[neighbors] == labels[:, None]).mean())


def neighbor_overlap(da, db, k=NEIGHBOR_K):
    wa, wb = da.copy(), db.copy()
    np.fill_diagonal(wa, np.inf)
    np.fill_diagonal(wb, np.inf)
    na = np.argpartition(wa, kth=k - 1, axis=1)[:, :k]
    nb = np.argpartition(wb, kth=k - 1, axis=1)[:, :k]
    overlap = 0
    for a, b in zip(na, nb):
        overlap += len(set(a.tolist()) & set(b.tolist()))
    return float(overlap / (na.shape[0] * k))


def prob_less(left, right):
    if left.size == 0 or right.size == 0:
        return None
    sorted_right = np.sort(right)
    counts = np.searchsorted(sorted_right, left, side="right")
    return float((right.size - counts).sum() / (left.size * right.size))


def analyze_distance(distance, pair_i, pair_j, labels, thresholds):
    values = distance[pair_i, pair_j].astype(np.float64)
    global_mean = float(values.mean())
    rng = np.random.default_rng(SEED)
    levels = []
    for level in range(1, len(thresholds)):
        coarse, fine = labels[level - 1], labels[level]
        ci, cj = coarse[pair_i], coarse[pair_j]
        fi, fj = fine[pair_i], fine[pair_j]
        same_fine = fi == fj
        same_coarse = ci == cj
        masks = {
            "fine_same": same_fine,
            "coarse_same_cross_fine": same_coarse & ~same_fine,
            "inter_coarse": ~same_coarse,
        }
        stats = {}
        samples = {}
        for name, mask in masks.items():
            inds = np.flatnonzero(mask)
            if inds.size == 0:
                stats[name] = {"n_pairs": 0, "mean_raw": None, "mean_normalized": None}
                samples[name] = np.zeros(0)
                continue
            vals = values[inds]
            stats[name] = {
                "n_pairs": int(inds.size),
                "mean_raw": float(vals.mean()),
                "mean_normalized": float(vals.mean() / global_mean),
            }
            if inds.size > SAMPLE_PAIRS:
                chosen = rng.choice(inds, size=SAMPLE_PAIRS, replace=False)
                samples[name] = values[chosen]
            else:
                samples[name] = vals
        fine_v = samples["fine_same"]
        coarse_v = samples["coarse_same_cross_fine"]
        inter_v = samples["inter_coarse"]
        n_joint = min(fine_v.size, coarse_v.size, inter_v.size, SAMPLE_PAIRS)
        joint = (
            float(np.mean(
                (fine_v[:n_joint] < coarse_v[:n_joint])
                & (coarse_v[:n_joint] < inter_v[:n_joint])
            )) if n_joint > 0 else None
        )
        f = stats["fine_same"]["mean_raw"]
        c = stats["coarse_same_cross_fine"]["mean_raw"]
        i = stats["inter_coarse"]["mean_raw"]
        levels.append({
            "level": int(level),
            "distance_means_raw": {name: stats[name]["mean_raw"] for name in stats},
            "distance_means_normalized": {
                name: stats[name]["mean_normalized"] for name in stats
            },
            "ideally_ordered": bool(f < c < i) if None not in (f, c, i) else None,
            "order_probabilities": {
                "fine_lt_coarse": prob_less(fine_v, coarse_v),
                "coarse_lt_inter": prob_less(coarse_v, inter_v),
                "fine_lt_inter": prob_less(fine_v, inter_v),
                "joint_triple_order": joint,
            },
            "coarse_neighbor_purity_at_10": neighbor_purity(distance, coarse),
            "fine_neighbor_purity_at_10": neighbor_purity(distance, fine),
        })
    return {"global_pair_mean_distance": global_mean, "levels": levels}


def load_readout_coords(result_dir: Path, device: torch.device):
    sys.path.insert(0, str(RADIAL_TREE))
    import train_rqvae as T
    from model import RQVAE
    from motifgraphsid import build_readout
    embeddings = T.maybe_apply_pca(
        T.load_embeddings(T.EMBEDDING_FILE), T.PCA_DIM, T.SEED
    )
    model = RQVAE(
        T._tokenizer_config(), in_dim=embeddings.shape[1], distance=T.DISTANCE
    ).to(device)
    ckpt = torch.load(
        result_dir / "rqvae_best.pth", map_location="cpu", weights_only=False
    )
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    head = build_readout(T.CODEBOOK_DIM, T.STRUCTURE_COORD_DIM).to(device)
    head_ckpt = torch.load(
        result_dir / "motifgraphsid_head.pth", map_location="cpu", weights_only=False
    )
    head.load_state_dict(head_ckpt["state_dict"])
    head.eval()
    outputs = []
    with torch.no_grad():
        for start in range(0, len(embeddings), 2048):
            batch = torch.from_numpy(
                embeddings[start:start + 2048].astype(np.float32)
            ).to(device)
            _, _, _, _, quantized = model(batch, return_quantized=True)
            outputs.append(head(quantized).detach().cpu().numpy())
    return np.concatenate(outputs, axis=0).astype(np.float64)


def main():
    with np.load(CLUSTER_PATH, allow_pickle=False) as clusters:
        items = np.asarray(clusters["item_ids"], dtype=np.int64)
        labels = np.asarray(clusters["labels"], dtype=np.int32)
        thresholds = np.asarray(clusters["thresholds"], dtype=np.float64)
    pair_i, pair_j = np.triu_indices(len(items), k=1)
    euclid_sid = load_sids(EUCLID_SID)
    radial_sid = load_sids(RADIAL_SID)
    euclid_sid3 = euclid_sid[:, :3]
    radial_sid3 = radial_sid[:, :3]
    euclid_metric = json.loads(EUCLID_METRIC.read_text(encoding="utf-8"))
    radial_metric = json.loads(RADIAL_METRIC.read_text(encoding="utf-8"))

    # 3.5 SID prefix sharing by multigranular pair class.
    sid_prefix = {}
    for model_name, sid3 in (("euclidean", euclid_sid3), ("radial_hyperbolic", radial_sid3)):
        prefix_keys = {
            depth: encode_prefix(sid3, depth) for depth in (1, 2, 3)
        }
        model_levels = []
        for level in range(1, len(thresholds)):
            coarse, fine = labels[level - 1], labels[level]
            ci, cj = coarse[pair_i], coarse[pair_j]
            fi, fj = fine[pair_i], fine[pair_j]
            same_fine = fi == fj
            same_coarse = ci == cj
            masks = {
                "fine_same": same_fine,
                "coarse_same_cross_fine": same_coarse & ~same_fine,
                "inter_coarse": ~same_coarse,
            }
            depth_report = {}
            for depth in (1, 2, 3):
                matches = prefix_match(prefix_keys[depth], pair_i, pair_j)
                depth_report[f"L{depth}"] = {
                    name: float(matches[mask].mean()) if mask.any() else None
                    for name, mask in masks.items()
                }
            model_levels.append({"level": int(level), "prefix_share": depth_report})
        sid_prefix[model_name] = model_levels

    # 3.6 quantization retention: target distance vs readout distance.
    with np.load(EUCLID_TARGET, allow_pickle=False) as data:
        euclid_target = np.asarray(data["coords"], dtype=np.float64)[items]
    with np.load(RADIAL_TARGET, allow_pickle=False) as data:
        radial_target = np.asarray(data["coords"], dtype=np.float64)[items]
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    euclid_readout = load_readout_coords(EUCLID_RESULT, device)[items]
    radial_readout = load_readout_coords(RADIAL_RESULT, device)[items]
    preservation = {}
    for model_name, target_coords, readout_coords in (
        ("euclidean", euclid_target, euclid_readout),
        ("radial_hyperbolic", radial_target, radial_readout),
    ):
        d_target = cdist(target_coords, target_coords, metric="euclidean")
        d_readout = cdist(readout_coords, readout_coords, metric="euclidean")
        target_values = d_target[pair_i, pair_j]
        readout_values = d_readout[pair_i, pair_j]
        rng = np.random.default_rng(SEED + 11)
        if target_values.size > 300000:
            sample = rng.choice(target_values.size, size=300000, replace=False)
        else:
            sample = np.arange(target_values.size)
        spearman = float(
            spearmanr(target_values[sample], readout_values[sample]).statistic
        )
        preservation[model_name] = {
            "target_distance_geometry": analyze_distance(
                d_target, pair_i, pair_j, labels, thresholds
            ),
            "readout_distance_geometry": analyze_distance(
                d_readout, pair_i, pair_j, labels, thresholds
            ),
            "spearman_target_vs_readout_pair_distance": spearman,
            "top10_neighbor_overlap_target_vs_readout": neighbor_overlap(
                d_target, d_readout
            ),
        }

    gate_passed = bool(radial_metric["l3_collision"] < 0.4)
    stage3_gate = {
        "collision": float(radial_metric["l3_collision"]),
        "collision_limit": 0.4,
        "passed": gate_passed,
        "formal_stage3_launched": bool(gate_passed),
        "reason": (
            "passed Stage3 collision gate; formal Stage3 launched"
            if gate_passed
            else "Stage2 three-code collision exceeds the hard Stage3 gate; refused"
        ),
    }
    report = {
        "schema": "genrec.rq3rev.p3_quantization/1",
        "dataset": "Amazon_2018_Instruments",
        "stage2": {
            "euclidean": {
                "arm": EUCLID_ARM,
                "run_id": EUCLID_RUN_ID,
                "sid_sha256": EUCLID_SID_SHA,
                "metrics_record": str(EUCLID_METRIC.relative_to(REPO)),
                "summary": {
                    key: euclid_metric.get(key) for key in (
                        "items", "l1_distinct", "distinct_l2_prefixes",
                        "distinct_l3_triples", "l1_collision", "l2_collision",
                        "l3_collision", "l4_collision", "conditional_g3_bits",
                        "l1_hard_er", "l1_positive_hit_rate",
                        "l1_negative_hit_probability", "max_bucket_by_level",
                        "codebook_occupancy", "entropy_bits",
                    )
                },
            },
            "radial_hyperbolic": {
                "arm": RADIAL_ARM,
                "run_id": RADIAL_RUN_ID,
                "sid_sha256": RADIAL_SID_SHA,
                "metrics_record": str(RADIAL_METRIC.relative_to(REPO)),
                "summary": {
                    key: radial_metric.get(key) for key in (
                        "items", "l1_distinct", "distinct_l2_prefixes",
                        "distinct_l3_triples", "l1_collision", "l2_collision",
                        "l3_collision", "l4_collision", "conditional_g3_bits",
                        "l1_hard_er", "l1_positive_hit_rate",
                        "l1_negative_hit_probability", "max_bucket_by_level",
                        "codebook_occupancy", "entropy_bits",
                    )
                },
            },
        },
        "sid_prefix_sharing": sid_prefix,
        "quantization_preservation": preservation,
        "stage3_gate": stage3_gate,
    }
    out_path = OUT_DIR / "p3_quantization_results.json"
    out_path.write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(json.dumps({
        "out": str(out_path),
        "stage2_summary": {
            model: {
                key: report["stage2"][model]["summary"][key]
                for key in (
                    "items", "l1_distinct", "distinct_l2_prefixes",
                    "distinct_l3_triples", "l3_collision", "l1_hard_er",
                )
            }
            for model in ("euclidean", "radial_hyperbolic")
        },
        "prefix_level5": {
            model: {
                "L1": sid_prefix[model][-1]["prefix_share"]["L1"],
                "L2": sid_prefix[model][-1]["prefix_share"]["L2"],
                "L3": sid_prefix[model][-1]["prefix_share"]["L3"],
            }
            for model in ("euclidean", "radial_hyperbolic")
        },
        "preservation": {
            model: {
                "spearman": preservation[model]["spearman_target_vs_readout_pair_distance"],
                "overlap": preservation[model]["top10_neighbor_overlap_target_vs_readout"],
                "target_L5_order": preservation[model]["target_distance_geometry"]["levels"][-1]["ideally_ordered"],
                "readout_L5_order": preservation[model]["readout_distance_geometry"]["levels"][-1]["ideally_ordered"],
            }
            for model in ("euclidean", "radial_hyperbolic")
        },
        "stage3_gate": stage3_gate,
    }, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
