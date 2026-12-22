"""Artifact inventory and leakage-safe grouping for Issue #1211.

Discovers real completed SID -> T5 artifacts on Amazon 2018 Instruments,
validates SID identity/hash, computes structural/gate summaries, records the
only available T5 label provenance (test_final test metrics), and marks
validation Recall@10 labels as MISSING because the historical Stage3 protocol
ran with no_eval=True and persisted no recommendation-validation record.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from . import features as F

DATASET = "Amazon_2018_Instruments"
ARTIFACT_SCHEMA = "genrec.sid_ranking_surrogate.artifact_index/1"
AUDIT_SCHEMA = "genrec.sid_ranking_surrogate.label_audit/1"

KNOWN_MECHANISMS = {
    "letter5": "reproduce_letter5",
    "cost3": "reproduce_cost3",
    "quasid2": "reproduce_quasid2",
    "hgrec3": "reproduce_hgrec3",
    "guided": "reproduce_guided",
    "drqk": "reproduce_drqk",
    "r3": "reproduce_r3",
    "grit3": "reproduce_grit3",
    "rot2": "reproduce_rot2",
    "qinco3": "reproduce_qinco3",
}


def find_repo_root(start: Optional[Path] = None) -> Path:
    current = Path(start or __file__).resolve()
    for parent in [current, *current.parents]:
        if (parent / "results").is_dir() and (parent / "stage2_RQ-VAE").is_dir():
            return parent
    raise RuntimeError("repository root not found above %s" % current)


def _rel(path: Path, root: Path) -> str:
    try:
        return str(path.resolve().relative_to(root.resolve()))
    except Exception:
        return str(path)


def discover_test_finals(
    stage3_root: Path,
    dataset: str = DATASET,
) -> List[Path]:
    stage3_root = Path(stage3_root)
    paths = []
    for path in stage3_root.rglob("test_final.json"):
        if dataset in path.parts:
            paths.append(path)
    return sorted(paths)


def arm_name_from_sid_path(sid_path: str) -> str:
    parts = Path(sid_path).parts
    if "result" in parts:
        index = len(parts) - 1 - list(reversed(parts)).index("result")
        if index > 0:
            return parts[index - 1]
    if len(parts) >= 2:
        return parts[-2]
    return "unknown"


def classify_family(arm_name: str) -> str:
    """Deterministic broad algorithm-family label used for grouped CV."""
    name = str(arm_name)
    if name.startswith("TIGER_2018_"):
        name = name[len("TIGER_2018_"):]
    elif name.startswith("TIGER_"):
        name = name[len("TIGER_"):]
    tokens = [t for t in name.split("_") if t]
    if not tokens:
        return "unknown"
    first = tokens[0]
    if first in KNOWN_MECHANISMS:
        return KNOWN_MECHANISMS[first]
    if first in ("graphm3", "graphm3w", "graphm34"):
        return "graphm3"
    if first == "graphm4":
        return "graphm4"
    if first in ("motifgraphsid", "graphrecip", "graphffl", "graphwedge"):
        return first
    if first == "rq2":
        return "rq2"
    if first == "base":
        return "base"
    if first == "beh":
        return "behavior"
    # Other arms are independent families keyed by their leading algorithm token.
    return first


def protocol_record(payload: Dict[str, object]) -> Dict[str, object]:
    cfg = payload.get("stage3_input_config") or {}
    if not isinstance(cfg, dict):
        cfg = {}
    invariants = {
        "dataset_name": cfg.get("dataset_name"),
        "num_epochs": cfg.get("num_epochs"),
        "seed": cfg.get("seed"),
        "lr": cfg.get("lr"),
        "weight_decay": cfg.get("weight_decay"),
        "batch_size": cfg.get("batch_size"),
        "infer_size": cfg.get("infer_size"),
        "fast": cfg.get("fast"),
        "compile": cfg.get("compile"),
        "deterministic": cfg.get("deterministic"),
        "bf16": cfg.get("bf16"),
        "num_layers": cfg.get("num_layers"),
        "num_decoder_layers": cfg.get("num_decoder_layers"),
        "d_model": cfg.get("d_model"),
        "d_ff": cfg.get("d_ff"),
        "num_heads": cfg.get("num_heads"),
        "dropout_rate": cfg.get("dropout_rate"),
        "max_len": cfg.get("max_len"),
        "beam_size": cfg.get("beam_size"),
        "sid_length": cfg.get("sid_length"),
        "no_eval": cfg.get("no_eval"),
        "skip_test": cfg.get("skip_test"),
        "world_size": payload.get("stage3_world_size"),
        "completed_epochs": payload.get("stage3_completed_epochs"),
        "trainer_sha256": payload.get("stage3_trainer_sha256"),
    }
    strict = (
        invariants["deterministic"] is True
        and invariants["fast"] is False
        and invariants["compile"] is False
        and invariants["seed"] == 42
        and invariants["num_epochs"] == 150
        and invariants["no_eval"] is True
        and invariants["dataset_name"] == DATASET
    )
    serialised = json.dumps(invariants, sort_keys=True, separators=(",", ":"))
    fingerprint = hashlib.sha256(serialised.encode("utf-8")).hexdigest()
    return {
        "invariants": invariants,
        "strict_deterministic": bool(strict),
        "protocol_cohort": "strict_deterministic" if strict else "legacy_noncomparable",
        "protocol_fingerprint": fingerprint,
    }


def scan_known_validation_sources(root: Path) -> Dict[str, object]:
    """Record any existing T5 recommendation-validation labels outside 2018 artifacts."""
    root = Path(root)
    sources = []
    matrix_path = root / "results/research/issue262/MATRIX.json"
    if matrix_path.is_file():
        try:
            matrix = json.loads(matrix_path.read_text(encoding="utf-8"))
            rows = []
            for row in matrix.get("rows", []):
                values = {
                    key: row.get(key)
                    for key in (
                        "validation_recall@5",
                        "validation_recall@10",
                        "validation_ndcg@5",
                        "validation_ndcg@10",
                    )
                }
                if any(value is not None for value in values.values()):
                    rows.append(
                        {
                            "arm": row.get("arm"),
                            "index": row.get("index"),
                            **values,
                        }
                    )
            if rows:
                sources.append(
                    {
                        "path": _rel(matrix_path, root),
                        "sha256": F.sha256_file(matrix_path),
                        "kind": "issue262_identity_bound_validation_records",
                        "dataset": "Amazon_2023_Instruments",
                        "arms": rows,
                        "usable_for_2018": False,
                        "reason": "2023 dataset; never used as 2018 evidence (CLAUDE.md §19g)",
                    }
                )
        except Exception as exc:
            sources.append(
                {"path": _rel(matrix_path, root), "error": repr(exc)}
            )
    return {
        "schema": AUDIT_SCHEMA,
        "scanned_scope": "results/research/issue262/MATRIX.json + all 2018 Stage3 test_final/training logs",
        "validation_sources_found": sources,
        "usable_validation_labels_for_2018": 0,
    }


def dataset_assets(root: Path, dataset: str) -> Dict[str, object]:
    """Identify the exact 2018 dataset/catalog/split assets used read-only."""
    if dataset == DATASET:
        base = root / "results/stage0_build_parquet_2018"
    else:
        base = root / "results/stage0_build_parquet"
    assets = {}
    for name in ("items", "train", "valid", "test"):
        path = base / ("%s.parquet" % name)
        if not path.is_file():
            assets[name] = {"path": _rel(path, root), "exists": False}
            continue
        entry = {
            "path": _rel(path, root),
            "exists": True,
            "bytes": path.stat().st_size,
            "sha256": F.sha256_file(path),
        }
        try:
            import pandas as pd

            frame = pd.read_parquet(path, columns=["user"] if name != "items" else ["item_id"])
            entry["rows"] = int(len(frame))
            if name != "items":
                entry["n_users"] = int(frame["user"].nunique())
            else:
                entry["n_items"] = int(frame["item_id"].nunique())
        except Exception:
            pass
        assets[name] = entry
    emb = root / "stage1_GeneEmbedding/output_2018/sentence_t5.npy"
    if emb.is_file():
        assets["stage1_embeddings"] = {
            "path": _rel(emb, root),
            "exists": True,
            "bytes": emb.stat().st_size,
            "sha256": F.sha256_file(emb),
        }
    return assets


def _union_find_groups(items: Sequence[str], links: Sequence[Tuple[str, str]]) -> Dict[str, str]:
    parent = {item: item for item in items}

    def find(x: str) -> str:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: str, b: str) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            if ra < rb:
                parent[rb] = ra
            else:
                parent[ra] = rb

    for a, b in links:
        if a in parent and b in parent:
            union(a, b)
    roots = {}
    labels = {}
    for item in sorted(parent):
        root = find(item)
        if root not in roots:
            roots[root] = "cvgroup_%03d" % len(roots)
        labels[item] = roots[root]
    return labels


def audit_artifacts(
    root: Path,
    dataset: str = DATASET,
    stage3_root: Optional[Path] = None,
    items_parquet: Optional[Path] = None,
    include_partition_links: bool = True,
) -> Dict[str, object]:
    root = Path(root)
    stage3_root = Path(stage3_root or (root / "results/stage3_T5Train"))
    items_parquet = Path(items_parquet or (root / "results/stage0_build_parquet_2018/items.parquet"))
    if items_parquet.is_file():
        import pandas as pd

        item_ids = pd.read_parquet(items_parquet, columns=["item_id"])["item_id"].tolist()
        if item_ids != list(range(len(item_ids))):
            raise ValueError("item catalog ids are not contiguous 0..N-1")
        n_items = len(item_ids)
    else:
        n_items = 9922

    test_final_paths = discover_test_finals(stage3_root, dataset)
    raw_runs: List[Dict[str, object]] = []
    exclusions: List[Dict[str, object]] = []
    table_cache: Dict[str, Dict[str, object]] = {}
    validation_event_files = []
    test_final_key_names = set()

    for test_final in test_final_paths:
        run_record: Dict[str, object] = {
            "test_final_path": _rel(test_final, root),
            "test_final_sha256": F.sha256_file(test_final),
        }
        try:
            payload = json.loads(test_final.read_text(encoding="utf-8"))
        except Exception as exc:
            run_record["error"] = "unreadable test_final: %r" % (exc,)
            raw_runs.append(run_record)
            exclusions.append({"test_final_path": run_record["test_final_path"], "reason": "unreadable_test_final"})
            continue
        test_final_key_names.update(payload.keys())
        cfg = payload.get("stage3_input_config") or {}
        if cfg.get("dataset_name") != dataset:
            exclusions.append(
                {
                    "test_final_path": run_record["test_final_path"],
                    "reason": "dataset_mismatch",
                    "dataset_name": cfg.get("dataset_name"),
                }
            )
            continue
        protocol = protocol_record(payload)
        run_record.update(
            {
                "stage3_run_id": payload.get("stage3_run_id"),
                "sid_path": payload.get("sid_path"),
                "sid_sha256_declared": payload.get("sid_sha256"),
                "stage2_run_id": payload.get("stage2_run_id"),
                "best_checkpoint": payload.get("best_checkpoint"),
                "best_checkpoint_exists": bool(
                    isinstance(payload.get("best_checkpoint"), str)
                    and Path(payload.get("best_checkpoint")).is_file()
                ),
                "stage3_checkpoint_sha256": payload.get("stage3_checkpoint_sha256"),
                "stage2_checkpoint": payload.get("stage2_checkpoint"),
                "stage2_checkpoint_sha256": payload.get("stage2_checkpoint_sha256"),
                "stage2_source_tree": payload.get("stage2_source_tree"),
                "stage2_export_manifest": payload.get("stage2_export_manifest"),
                "archive_binding": payload.get("archive_binding"),
                "vocab_rule": {
                    "vocab_size": cfg.get("vocab_size"),
                    "eos_token_id": cfg.get("eos_token_id"),
                    "pad_token_id": cfg.get("pad_token_id"),
                    "n_user_tokens": cfg.get("n_user_tokens"),
                    "sid_length": cfg.get("sid_length"),
                    "codebook_size": cfg.get("codebook_size"),
                },
                "split_files": {
                    "train_file": cfg.get("train_file"),
                    "valid_file": cfg.get("valid_file"),
                    "test_file": cfg.get("test_file"),
                    "dataset_path": cfg.get("dataset_path"),
                },
                "n_eval": payload.get("n_eval"),
                "test_recall@5": payload.get("test_recall@5"),
                "test_recall@10": payload.get("test_recall@10"),
                "test_ndcg@5": payload.get("test_ndcg@5"),
                "test_ndcg@10": payload.get("test_ndcg@10"),
                "stage3_completed_epochs": payload.get("stage3_completed_epochs"),
                "stage3_count_only": payload.get("stage3_count_only"),
                "stage3_trainer_sha256": payload.get("stage3_trainer_sha256"),
                "protocol": protocol,
                "validation_label": None,
                "validation_label_status": "MISSING",
                "validation_label_reason": (
                    "historical Stage3 protocol ran with no_eval=True and only "
                    "persisted test_final metrics; test_recall@10 is never a label"
                ),
            }
        )
        sid_path_raw = payload.get("sid_path")
        sid_path = Path(sid_path_raw) if isinstance(sid_path_raw, str) else None
        if sid_path is not None and not sid_path.is_absolute():
            sid_path = root / sid_path
        if sid_path is None or not sid_path.is_file():
            run_record["sid_status"] = "missing_sid_file"
            raw_runs.append(run_record)
            exclusions.append(
                {
                    "test_final_path": run_record["test_final_path"],
                    "reason": "missing_sid_file",
                    "sid_path": sid_path_raw,
                }
            )
            continue
        cache_key = str(sid_path.resolve())
        cached = table_cache.get(cache_key)
        if cached is None:
            actual_sha = F.sha256_file(sid_path)
            try:
                table = F.load_sid_table(sid_path, n_items)
            except F.InvalidSIDError as exc:
                cached = {
                    "actual_sha256": actual_sha,
                    "load_error": str(exc),
                }
            else:
                structural, gate = F.structural_features(table)
                cached = {
                    "actual_sha256": actual_sha,
                    "table": table,
                    "structural": structural,
                    "gate": gate,
                    "partition_hashes": F.partition_hashes(table),
                    "load_error": None,
                }
            table_cache[cache_key] = cached
        run_record["sid_actual_sha256"] = cached["actual_sha256"]
        if cached.get("load_error"):
            run_record["sid_status"] = "invalid_sid"
            run_record["sid_error"] = cached["load_error"]
            raw_runs.append(run_record)
            exclusions.append(
                {
                    "test_final_path": run_record["test_final_path"],
                    "reason": "invalid_sid",
                    "error": cached["load_error"],
                    "sid_path": sid_path_raw,
                }
            )
            continue
        if cached["actual_sha256"] != payload.get("sid_sha256"):
            run_record["sid_status"] = "sha256_mismatch"
            raw_runs.append(run_record)
            exclusions.append(
                {
                    "test_final_path": run_record["test_final_path"],
                    "reason": "sid_sha256_mismatch",
                    "declared": payload.get("sid_sha256"),
                    "actual": cached["actual_sha256"],
                    "sid_path": sid_path_raw,
                }
            )
            continue
        run_record["sid_status"] = "verified"
        run_record["arm"] = arm_name_from_sid_path(str(sid_path))
        run_record["family"] = classify_family(run_record["arm"])
        run_record["sid_path_resolved"] = _rel(sid_path, root)
        raw_runs.append(run_record)

        # Check adjacent training_metrics for any validation events.
        metrics_path = test_final.parent / "training_metrics.jsonl"
        if metrics_path.is_file():
            try:
                with open(metrics_path, "rb") as handle:
                    for line in handle:
                        low = line.lower()
                        if b"validation" in low or b'"valid' in low:
                            validation_event_files.append(_rel(metrics_path, root))
                            break
            except OSError:
                pass

    # Group verified runs into unique SID candidates.
    by_sid: Dict[str, List[Dict[str, object]]] = {}
    for run in raw_runs:
        if run.get("sid_status") != "verified":
            continue
        by_sid.setdefault(str(run["sid_sha256_declared"]), []).append(run)

    candidates: Dict[str, Dict[str, object]] = {}
    for sid_sha, runs in sorted(by_sid.items()):
        runs = sorted(runs, key=lambda r: str(r["test_final_path"]))
        first = runs[0]
        sid_path = root / str(first["sid_path_resolved"])
        cached = table_cache[str(sid_path.resolve())]
        arms = sorted({str(r["arm"]) for r in runs})
        families = sorted({str(r["family"]) for r in runs})
        recalls = [r.get("test_recall@10") for r in runs if r.get("test_recall@10") is not None]
        candidates[sid_sha] = {
            "sid_sha256": sid_sha,
            "sid_path": first["sid_path_resolved"],
            "sid_paths": sorted({str(r["sid_path_resolved"]) for r in runs}),
            "arms": arms,
            "families": families,
            "family": families[0],
            "n_runs": len(runs),
            "n_families": len(families),
            "structural_features": cached["structural"],
            "gate": cached["gate"],
            "partition_hashes": cached["partition_hashes"],
            "vocab_rules": sorted(
                {
                    json.dumps(r.get("vocab_rule") or {}, sort_keys=True)
                    for r in runs
                }
            ),
            "checkpoints": [
                {
                    "best_checkpoint": r.get("best_checkpoint"),
                    "exists": r.get("best_checkpoint_exists"),
                    "stage3_checkpoint_sha256": r.get("stage3_checkpoint_sha256"),
                    "stage2_checkpoint": r.get("stage2_checkpoint"),
                    "stage2_source_tree": r.get("stage2_source_tree"),
                    "stage3_run_id": r.get("stage3_run_id"),
                }
                for r in runs
            ],
            "test_recall@10_values": recalls,
            "test_recall@10_spread": (
                float(max(recalls) - min(recalls)) if len(recalls) > 1 else 0.0
            ),
            "runs": [
                {
                    "test_final_path": r["test_final_path"],
                    "test_final_sha256": r["test_final_sha256"],
                    "stage3_run_id": r["stage3_run_id"],
                    "arm": r["arm"],
                    "family": r["family"],
                    "test_recall@10": r["test_recall@10"],
                    "stage3_count_only": r["stage3_count_only"],
                    "best_checkpoint": r["best_checkpoint"],
                    "best_checkpoint_exists": r["best_checkpoint_exists"],
                    "vocab_rule": r["vocab_rule"],
                    "protocol_fingerprint": r["protocol"]["protocol_fingerprint"],
                    "protocol_cohort": r["protocol"]["protocol_cohort"],
                    "strict_deterministic": r["protocol"]["strict_deterministic"],
                }
                for r in runs
            ],
            "label_validation_r10": None,
            "label_status": "MISSING_VALIDATION_LABEL",
            "label_reason": (
                "no identity-bound T5 validation split Recall@10 exists for this "
                "run; test_recall@10 is recorded only as a test artifact and is "
                "not used as a training/tuning label"
            ),
            "gate_pass": bool(cached["gate"]["gate_pass"]),
            "strict_protocol_any_run": any(
                bool(r["protocol"]["strict_deterministic"]) for r in runs
            ),
        }

    # Leakage-safe CV groups: family + exact SID + same three-code partition
    # (+ same two-code partition when requested).  Identical or derived SIDs
    # never split across train/evaluation folds.
    candidate_ids = sorted(candidates)
    links: List[Tuple[str, str]] = []
    by_family: Dict[str, List[str]] = {}
    by_prefix3: Dict[str, List[str]] = {}
    by_prefix2: Dict[str, List[str]] = {}
    by_full: Dict[str, List[str]] = {}
    for sid_sha in candidate_ids:
        cand = candidates[sid_sha]
        for family in cand["families"]:
            by_family.setdefault(family, []).append(sid_sha)
        hashes = cand["partition_hashes"]
        by_prefix3.setdefault(hashes["prefix_l3"], []).append(sid_sha)
        by_prefix2.setdefault(hashes["prefix_l2"], []).append(sid_sha)
        by_full.setdefault(hashes["full_sid"], []).append(sid_sha)
    for members in list(by_family.values()) + list(by_prefix3.values()) + list(by_full.values()):
        for other in members[1:]:
            links.append((members[0], other))
    if include_partition_links:
        for members in by_prefix2.values():
            for other in members[1:]:
                links.append((members[0], other))
    group_labels = _union_find_groups(candidate_ids, links)
    for sid_sha, group in group_labels.items():
        candidates[sid_sha]["cv_group"] = group

    # Duplicate/derived diagnostics.
    l3_groups = [members for members in by_prefix3.values() if len(members) > 1]
    l2_groups = [members for members in by_prefix2.values() if len(members) > 1]

    summary = {
        "schema": AUDIT_SCHEMA,
        "dataset": dataset,
        "n_items": n_items,
        "dataset_assets": dataset_assets(root, dataset),
        "n_test_final_files_found": len(test_final_paths),
        "n_runs_verified": sum(1 for r in raw_runs if r.get("sid_status") == "verified"),
        "n_runs_excluded_or_flagged": len(exclusions),
        "exclusions": exclusions,
        "n_unique_sid_sha256": len(candidates),
        "n_duplicate_sid_sha_groups": sum(
            1 for c in candidates.values() if c["n_runs"] > 1
        ),
        "n_candidates_with_repeated_sid_runs": sum(
            1 for c in candidates.values() if c["n_runs"] > 1
        ),
        "n_duplicate_l3_partition_groups": len(l3_groups),
        "n_duplicate_l2_partition_groups": len(l2_groups),
        "n_families": len({c["family"] for c in candidates.values()}),
        "n_cv_groups": len(set(group_labels.values())),
        "n_candidates_gate_pass": sum(
            1 for c in candidates.values() if c["gate_pass"]
        ),
        "n_candidates_gate_fail": sum(
            1 for c in candidates.values() if not c["gate_pass"]
        ),
        "n_candidates_strict_protocol": sum(
            1 for c in candidates.values() if c["strict_protocol_any_run"]
        ),
        "n_candidates_with_validation_label": 0,
        "validation_label_coverage": 0.0,
        "label_policy": (
            "training labels must be identity-bound validation Recall@10 with "
            "label_kind=validation_recall@10; test_final test_recall@10 is never "
            "accepted as a label"
        ),
        "test_final_key_names": sorted(test_final_key_names),
        "validation_metric_events_in_training_metrics": sorted(set(validation_event_files)),
        "families": {
            family: sum(1 for c in candidates.values() if c["family"] == family)
            for family in sorted({c["family"] for c in candidates.values()})
        },
        "protocol_cohorts": {
            cohort: sum(
                1
                for c in candidates.values()
                for r in c["runs"]
                if r["protocol_cohort"] == cohort
            )
            for cohort in ("strict_deterministic", "legacy_noncomparable")
        },
        "validation_sources": scan_known_validation_sources(root),
    }
    return {
        "schema": ARTIFACT_SCHEMA,
        "dataset": dataset,
        "summary": summary,
        "candidates": candidates,
        "raw_runs": raw_runs,
    }


def audit_written_index_to_features_candidates(index: Dict[str, object]) -> Dict[str, str]:
    """Return sid_sha256 -> sid_path for candidates with verified SID tables."""
    result = {}
    for sid_sha, candidate in index.get("candidates", {}).items():
        result[str(sid_sha)] = str(candidate["sid_path"])
    return result
