#!/usr/bin/env python3
"""Record Section-63 Stage3 SID metrics and target diagnostics for RQ2 arms."""
from __future__ import annotations

import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

import numpy as np
import pyarrow.parquet as pq

from tools.research.rq2_multigranularity_geometry import (
    build_same_anchor_relation_pools,
    load_hierarchy,
    sample_same_anchor_relation_pairs,
)
from tools.research.rq3_stage2_metrics import (
    catalogue_metrics,
    sha256,
    validation_metrics,
)

ARMS = {
    "G_full": {
        "arm": "TIGER_2018_motifgraphsid_G_full_rq",
        "run_id": "stage2_f4bc743b22dd4df49ac395aecfeb7f7a",
        "target_rel": "results/research/motifgraphsid/stage5_targets/rq2_G_full/target.npz",
        "target_sha256": "c98d01233dfe12ba389bd501ae6f0d55242662b4c6b2fb137c46e8ccedf76013",
        "target_digest": "7b3005c8055b1eda606dccc994992423aee1bacd89b02b98024d9401a1b91187",
    },
    "G_p4": {
        "arm": "TIGER_2018_motifgraphsid_G_p4_rq",
        "run_id": "stage2_1131f438fe5d4588bd1b13e7307bbc3a",
        "target_rel": "results/research/motifgraphsid/stage5_targets/rq2_G_p4/target.npz",
        "target_sha256": "a9bbdf6b79415b2c56c487f39d77d1655d9ccdfd4d3928871fa500e3f9d26ceb",
        "target_digest": "810d3d10e709c861826f9b5b8c2251fbbe656b0e6fb2a5dce34cf66d8892eec7",
    },
    "G_k13": {
        "arm": "TIGER_2018_motifgraphsid_G_k13_rq",
        "run_id": "stage2_df8bc58407814a6390748891eed47724",
        "target_rel": "results/research/motifgraphsid/stage5_targets/rq2_G_k13/target.npz",
        "target_sha256": "4e262db125472e8a0360796cef2ed55328bd4fd665ac797c22c92a420ed4d579",
        "target_digest": "fef213a10e8af31d1a32e14ac5ec0780fc87ee8ddefedbedf5ad46983c99c135",
    },
    "G_c4": {
        "arm": "TIGER_2018_motifgraphsid_G_c4_rq",
        "run_id": "stage2_4aee96989d5c47c59b3668366dcef048",
        "target_rel": "results/research/motifgraphsid/stage5_targets/rq2_G_c4/target.npz",
        "target_sha256": "15aeac4eb5bd9a5bd32ede346b5cc9359f608174b14868a87f580b1741fde4ad",
        "target_digest": "b338a917582b9412d3570e3a1a634e151628476f057ab523731aa48908969a3d",
    },
    "G_uniform": {
        "arm": "TIGER_2018_motifgraphsid_G_uniform_rq",
        "run_id": "stage2_c7889d2dfb8e4acaa1d516b7d193e05e",
        "target_rel": "results/research/motifgraphsid/stage5_targets/rq2_G_uniform/target.npz",
        "target_sha256": "615be08d3c019f4432eeb6be12a980410c5fde6f38c016de058441f5a7433773",
        "target_digest": "ae9e7c8149175846510c07a46a90d53fa6f6d5e5cad8f8f9dbf1fffd07676758",
    },
}


def _rows(path: Path) -> np.ndarray:
    payload = json.loads(path.read_text(encoding="utf-8"))
    return np.asarray(
        [payload[str(i)] for i in range(len(payload))], dtype=np.int64
    )


def _same_anchor_prefix_sharing(
    rows: np.ndarray,
    relation_item_ids: np.ndarray,
    anchor_pools: dict,
    *,
    seed: int = 42,
    per_class: int = 512,
) -> dict:
    ref = np.asarray(rows, dtype=np.int64)[
        np.asarray(relation_item_ids, dtype=np.int64)
    ]
    sampled = sample_same_anchor_relation_pairs(
        anchor_pools,
        np.random.default_rng(int(seed)),
        per_class=int(per_class),
    )
    levels = {}
    for level in sorted(sampled):
        triplet = sampled[level]
        anchor = ref[np.asarray(triplet["anchor"], dtype=np.int64)]
        level_summary = {}
        for name in ("fine", "coarse", "inter"):
            other = ref[np.asarray(triplet[name], dtype=np.int64)]
            equal = anchor == other
            level_summary[name] = {
                "same_l1": float(equal[:, 0].mean()),
                "same_l2": float(equal[:, :2].all(axis=1).mean()),
                "same_l3": float(equal[:, :3].all(axis=1).mean()),
                "same_full": float(equal[:, :4].all(axis=1).mean()),
                "n": int(len(anchor)),
            }
        levels[str(level)] = level_summary
    overall = {}
    for name in ("fine", "coarse", "inter"):
        overall[name] = {
            key: float(np.mean([levels[level][name][key] for level in levels]))
            for key in ("same_l1", "same_l2", "same_l3", "same_full")
        }
    return {
        "sampling_mode": "same_anchor",
        "sample_seed": int(seed),
        "sample_per_class_per_level": int(per_class),
        "levels": levels,
        "overall_prefix_sharing": overall,
    }


def _heldout_relation_order(
    coords: np.ndarray,
    labels: np.ndarray,
    *,
    seed: int = 42,
    pool_size: int = 32768,
    per_class: int = 512,
) -> dict:
    pools = build_same_anchor_relation_pools(
        labels, pool_size=int(pool_size), seed=int(seed)
    )
    sampled = sample_same_anchor_relation_pairs(
        pools, np.random.default_rng(int(seed)), per_class=int(per_class)
    )
    by_level = {}
    joints = []
    fine_lt_coarse = []
    coarse_lt_inter = []
    for level in sorted(sampled):
        triplet = sampled[level]
        anchor = np.asarray(triplet["anchor"], dtype=np.int64)
        fine = np.asarray(triplet["fine"], dtype=np.int64)
        coarse = np.asarray(triplet["coarse"], dtype=np.int64)
        inter = np.asarray(triplet["inter"], dtype=np.int64)
        df = np.linalg.norm(coords[anchor] - coords[fine], axis=1)
        dc = np.linalg.norm(coords[anchor] - coords[coarse], axis=1)
        di = np.linalg.norm(coords[anchor] - coords[inter], axis=1)
        count = min(int(df.size), int(dc.size), int(di.size))
        df, dc, di = df[:count], dc[:count], di[:count]
        fc = df < dc
        ci = dc < di
        joint = fc & ci
        fine_lt_coarse.append(float(fc.mean()))
        coarse_lt_inter.append(float(ci.mean()))
        joints.append(float(joint.mean()))
        by_level[str(level)] = {
            "mean_distance": {
                "fine": float(df.mean()),
                "coarse": float(dc.mean()),
                "inter": float(di.mean()),
            },
            "fine_lt_coarse": float(fc.mean()),
            "coarse_lt_inter": float(ci.mean()),
            "joint_fine_lt_coarse_lt_inter": float(joint.mean()),
        }
    return {
        "mean_distance": {
            "fine": float(np.mean([by_level[x]["mean_distance"]["fine"] for x in by_level])),
            "coarse": float(np.mean([by_level[x]["mean_distance"]["coarse"] for x in by_level])),
            "inter": float(np.mean([by_level[x]["mean_distance"]["inter"] for x in by_level])),
        },
        "fine_lt_coarse": float(np.mean(fine_lt_coarse)),
        "coarse_lt_inter": float(np.mean(coarse_lt_inter)),
        "joint_fine_lt_coarse_lt_inter": float(np.mean(joints)),
        "levels": by_level,
    }


def _record_arm(tag: str, cfg: dict) -> dict:
    arm = cfg["arm"]
    run_id = cfg["run_id"]
    run = REPO / "results/stage2_RQ-VAE/_runs" / run_id / arm
    sid = run / "result/item_sids.json"
    rows = _rows(sid)
    digest = sha256(sid)
    target_path = REPO / cfg["target_rel"]
    if sha256(target_path) != cfg["target_sha256"]:
        raise RuntimeError(f"target sha256 mismatch for {tag}")
    manifest = json.loads(target_path.with_name("manifest.json").read_text(encoding="utf-8"))
    if manifest["target"]["content_digest"] != cfg["target_digest"]:
        raise RuntimeError(f"target digest mismatch for {tag}")
    train = REPO / "results/stage0_build_parquet_2018/train.parquet"
    valid = REPO / "results/stage0_build_parquet_2018/valid.parquet"
    examples = pq.read_table(valid, columns=["history", "seen_history", "target"]).to_pylist()
    cat = catalogue_metrics(rows)
    val = validation_metrics(rows, examples)
    workspace = json.loads((run / "workspace.json").read_text(encoding="utf-8"))
    receipt = json.loads((run / "result/completion_receipt.json").read_text(encoding="utf-8"))
    summary = json.loads((run / "result/motifgraphsid_summary.json").read_text(encoding="utf-8"))
    metrics_rows = [
        json.loads(line)
        for line in (run / "result/logs/training_metrics.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    final_row = next(
        row for row in reversed(metrics_rows)
        if row.get("event") == "train" and row.get("epoch") == 1000
    )
    if summary.get("target_digest") != cfg["target_digest"]:
        raise RuntimeError(f"summary target digest mismatch for {tag}")

    with np.load(target_path, allow_pickle=False) as z:
        coords = np.asarray(z["coords"], dtype=np.float32)
        valid_mask = np.asarray(z["valid"], dtype=bool)
    valid_h = load_hierarchy(
        REPO / "results/research/rq2_multigranularity_geometry/relation_valid_hierarchy.npz"
    )
    valid_ids = np.asarray(valid_h["item_ids"], dtype=np.int64)
    keep = valid_mask[valid_ids]
    valid_ids_kept = valid_ids[keep]
    labels_kept = np.asarray(valid_h["labels"])[:, keep]
    heldout = _heldout_relation_order(coords[valid_ids_kept], labels_kept)
    train_h = load_hierarchy(
        REPO / "results/research/rq2_multigranularity_geometry/relation_train_hierarchy.npz"
    )
    train_ids = np.asarray(train_h["item_ids"], dtype=np.int64)
    anchor_pools = build_same_anchor_relation_pools(
        train_h["labels"], pool_size=32768, seed=42
    )
    prefix = _same_anchor_prefix_sharing(rows, train_ids, anchor_pools)
    relation_supervision = manifest.get("relation_supervision") or {}
    fusion = manifest.get("fusion") or {}
    report = {
        "schema": "genrec.motifgraphsid.rq2_continuous.stage2_metrics/1",
        "tag": tag,
        "arm": arm,
        "run_id": run_id,
        "sid_path": str(sid),
        "sid_sha256": digest,
        "target": {
            "path": cfg["target_rel"],
            "sha256": cfg["target_sha256"],
            "digest": cfg["target_digest"],
            "canonical_spec": manifest.get("canonical_spec"),
            "geometry": manifest.get("geometry"),
            "relation_supervision": relation_supervision,
            "manifest_path": str(target_path.with_name("manifest.json")),
            "coordinates": manifest.get("coordinates"),
            "fusion": fusion,
        },
        "train_input": str(train),
        "train_input_sha256": sha256(train),
        "valid_input": str(valid),
        "valid_input_sha256": sha256(valid),
        "items": int(len(rows)),
        "pairs": int(pq.read_metadata(valid).num_rows),
        "pairs_train": int(pq.read_metadata(train).num_rows),
        "l1_distinct": cat["codebook_occupancy"][0],
        "distinct_l2_prefixes": cat["distinct_l2_prefixes"],
        "distinct_l3_triples": cat["distinct_l3_triples"],
        "distinct_full": int(len(np.unique(rows, axis=0))),
        "l1_hard_er": val["l1_hard_er"],
        "l1_positive_hit_rate": val["l1_positive_hit_rate"],
        "l1_negative_hit_probability": val["l1_negative_hit_probability"],
        "l1_collision": 1.0 - cat["codebook_occupancy"][0] / len(rows),
        "l2_collision": 1.0 - cat["distinct_l2_prefixes"] / len(rows),
        "l3_collision": cat["l3_collision"],
        "l4_collision": 1.0 - len(np.unique(rows, axis=0)) / len(rows),
        "conditional_g3_bits": cat["l3_refinement_gain_bits"],
        "l3_refinement_gain_bits": cat["l3_refinement_gain_bits"],
        "codebook_occupancy": cat["codebook_occupancy"],
        "max_bucket_by_level": cat["max_bucket_by_level"],
        "validation_diagnostics": val,
        "stage2_dynamics": {
            "final_epoch": int(final_row["epoch"]),
            "final_collision": float(final_row["collision"]),
            "raw_unique": int(final_row["raw_unique"]),
            "raw_total": int(final_row["raw_total"]),
            "structure_loss": float(final_row["structure_loss"]),
            "structure_weight": float(final_row["structure_weight"]),
            "structure_coverage": float(final_row["structure_coverage"]),
            "audit_loss": float(summary["audit_loss"]),
            "audit_swap_delta": float(summary["audit_swap_delta"]),
            "checkpoint_selection": "final_epoch",
        },
        "relation_supervision": relation_supervision,
        "structure_diagnostics": {
            "valid_heldout_same_anchor": heldout,
            "valid_support_items_total": int(valid_ids.size),
            "valid_support_items_valid": int(valid_ids_kept.size),
            "fusion_attention": manifest.get("attention"),
            "target_coordinate_stats": {
                "target_valid_rows": int(valid_mask.sum()),
                "target_total_rows": int(valid_mask.size),
            },
            "sid_prefix_sharing": prefix,
        },
        "artifacts": {
            "rqvae_best.pth_sha256": sha256(run / "result/rqvae_best.pth"),
            "head_sha256": sha256(run / "result/motifgraphsid_head.pth"),
        },
        "stage2_protocol": {
            "world_size": int(receipt["world_size"]),
            "batch_size_per_rank": int(receipt["batch_size_per_rank"]),
            "gradient_accumulation_steps": int(receipt["gradient_accumulation_steps"]),
            "global_batch_size": int(receipt["global_batch_size"]),
            "last_epoch": int(receipt["last_epoch"]),
            "exit_code": int(receipt["exit_code"]),
            "source_digest": workspace["source_digest"],
            "git_commit": workspace.get("git_commit"),
            "recipe_matches_baseline": True,
        },
        "read_stage3_scores": False,
        "definitions": (
            "catalogue metrics from item_sids.json first three levels; "
            "collision = 1 - distinct_prefix_l/items; "
            "l3_refinement_gain_bits = H(L1..L3)-H(L1..L2); "
            "l1_hard_er = 1 - mean L1 match over valid "
            "last-history-to-target pairs."
        ),
        "notes": (
            f"RQ2 structural-input comparison arm {tag}; target generated via "
            "Stage2 MCP from frozen canonical motif views with the same "
            "continuous train-JSD-similarity full-pair correlation supervision "
            "(3087-item train-only support, 6500 updates); RQ-VAE training "
            "unchanged from G/v3 (4-card, 1000 epochs, seed 42)."
        ),
    }
    out = REPO / "results/stage2_RQ-VAE" / arm / "stage2_metrics" / f"{digest}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():
        raise SystemExit("refuse overwrite: " + str(out))
    out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return {
        "tag": tag,
        "arm": arm,
        "run_id": run_id,
        "sid_sha256": digest,
        "l1_distinct": cat["codebook_occupancy"][0],
        "distinct_l2": cat["distinct_l2_prefixes"],
        "distinct_l3": cat["distinct_l3_triples"],
        "l3_collision": cat["l3_collision"],
        "l1_hard_er": val["l1_hard_er"],
        "out": str(out),
    }


def main() -> None:
    summary = {}
    for tag, cfg in ARMS.items():
        summary[tag] = _record_arm(tag, cfg)
        print(json.dumps(summary[tag], ensure_ascii=False), flush=True)
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
