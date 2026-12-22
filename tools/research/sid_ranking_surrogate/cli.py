"""Command line interface for the independent SID ranking surrogate prototype."""
from __future__ import annotations

import argparse
import json
import resource
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np

from . import audit as A
from . import features as F
from . import fixture as FX
from . import models as M
from . import replay as R

CLI_SCHEMA = "genrec.sid_ranking_surrogate.cli/1"


def _peak_rss_mb() -> float:
    return float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / 1024.0


def _read_json(path: Path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _write(path: Path, payload) -> None:
    F.write_json(Path(path), payload)


def _n_items_from_parquet(items_parquet: Path) -> int:
    import pandas as pd

    frame = pd.read_parquet(items_parquet, columns=["item_id"])
    ids = frame["item_id"].tolist()
    if ids != list(range(len(ids))):
        raise ValueError("item catalog ids are not contiguous 0..N-1")
    return len(ids)


def _build_behavior(repo_root: Path, items_parquet: Path, train_parquet: Path):
    sequences = F.load_train_sequences(train_parquet)
    n_items = _n_items_from_parquet(items_parquet)
    context = F.build_behavior_context(sequences, n_items)
    return context, sequences


def _extract_one(sid_path: Path, context: F.BehaviorContext, n_items: int):
    table = F.load_sid_table(sid_path, n_items)
    groups, gate = F.extract_feature_groups(table, context)
    flat, feature_groups = F.flatten_feature_groups(groups)
    return table, flat, feature_groups, gate


def cmd_audit(args) -> int:
    root = A.find_repo_root(Path(args.repo_root) if args.repo_root else None)
    start = time.perf_counter()
    stage3_root = Path(args.stage3_root) if args.stage3_root else None
    items_parquet = Path(args.items_parquet) if args.items_parquet else None
    index = A.audit_artifacts(
        root,
        dataset=args.dataset,
        stage3_root=stage3_root,
        items_parquet=items_parquet,
        include_partition_links=not args.disable_partition_links,
    )
    index["audit_cpu_seconds"] = float(time.perf_counter() - start)
    index["audit_peak_rss_mb"] = _peak_rss_mb()
    _write(Path(args.out), index)
    print(json.dumps(index["summary"], indent=2, sort_keys=True))
    return 0


def cmd_features(args) -> int:
    root = A.find_repo_root(Path(args.repo_root) if args.repo_root else None)
    index = _read_json(Path(args.artifacts))
    items_parquet = (
        Path(args.items_parquet)
        if args.items_parquet
        else root / "results/stage0_build_parquet_2018/items.parquet"
    )
    train_parquet = (
        Path(args.train_parquet)
        if args.train_parquet
        else root / "results/stage0_build_parquet_2018/train.parquet"
    )
    n_items = _n_items_from_parquet(items_parquet)
    start = time.perf_counter()
    context, _ = _build_behavior(root, items_parquet, train_parquet)
    behavior_seconds = time.perf_counter() - start
    candidates = index.get("candidates", {})
    feature_payload_candidates = {}
    feature_groups = None
    per_candidate_times = []
    errors = []
    for position, sid_sha in enumerate(sorted(candidates)):
        candidate = candidates[sid_sha]
        sid_path = Path(candidate["sid_path"])
        if not sid_path.is_absolute():
            sid_path = root / sid_path
        candidate_start = time.perf_counter()
        try:
            table, flat, groups_map, gate = _extract_one(sid_path, context, n_items)
        except Exception as exc:
            errors.append({"sid_sha256": sid_sha, "error": str(exc)})
            continue
        if table.sha256 != sid_sha:
            errors.append(
                {
                    "sid_sha256": sid_sha,
                    "error": "sha256 changed since audit: %s" % table.sha256,
                }
            )
            continue
        elapsed = time.perf_counter() - candidate_start
        per_candidate_times.append(elapsed)
        if feature_groups is None:
            feature_groups = groups_map
        elif feature_groups != groups_map:
            raise RuntimeError("inconsistent feature schema across candidates")
        entry = {
            "sid_sha256": sid_sha,
            "sid_path": candidate["sid_path"],
            "arms": candidate.get("arms", []),
            "families": candidate.get("families", []),
            "family": candidate.get("family"),
            "cv_group": candidate.get("cv_group"),
            "gate_pass": bool(candidate.get("gate_pass", gate["gate_pass"])),
            "strict_protocol_any_run": bool(candidate.get("strict_protocol_any_run")),
            "gate": gate,
            "label_validation_r10": None,
            "label_status": candidate.get("label_status", "MISSING_VALIDATION_LABEL"),
            "features": flat,
        }
        feature_payload_candidates[sid_sha] = entry
        if position and position % 50 == 0:
            print(
                "features: %d/%d candidates elapsed=%.1fs"
                % (position, len(candidates), time.perf_counter() - start),
                file=sys.stderr,
            )
    if not feature_payload_candidates:
        raise RuntimeError("no candidate SID tables were processed")
    total_seconds = time.perf_counter() - start
    payload = {
        "schema": F.FEATURE_SCHEMA,
        "dataset": args.dataset,
        "source_artifacts": str(args.artifacts),
        "source_artifacts_sha256": F.sha256_file(Path(args.artifacts)),
        "feature_groups": feature_groups,
        "behavior_context": context.summary(),
        "timing": {
            "total_cpu_seconds": float(total_seconds),
            "behavior_context_cpu_seconds": float(behavior_seconds),
            "n_candidates": len(feature_payload_candidates),
            "per_candidate_cpu_seconds_min": (
                float(min(per_candidate_times)) if per_candidate_times else None
            ),
            "per_candidate_cpu_seconds_mean": (
                float(np.mean(per_candidate_times)) if per_candidate_times else None
            ),
            "per_candidate_cpu_seconds_max": (
                float(max(per_candidate_times)) if per_candidate_times else None
            ),
            "peak_rss_mb": _peak_rss_mb(),
        },
        "errors": errors,
        "n_candidates": len(feature_payload_candidates),
        "candidates": feature_payload_candidates,
    }
    _write(Path(args.out), payload)
    print(
        json.dumps(
            {
                "n_candidates": len(feature_payload_candidates),
                "n_errors": len(errors),
                "timing": payload["timing"],
                "feature_counts": {
                    k: len(v) for k, v in (feature_groups or {}).items()
                },
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0


def assemble_feature_matrix(
    feature_payload: Dict[str, object],
    selected_groups: Optional[Sequence[str]] = None,
):
    candidates = feature_payload["candidates"]
    feature_groups = feature_payload["feature_groups"]
    if selected_groups is None:
        selected_groups = ["structural", "behavior", "sequence"]
    names: List[str] = []
    for group in ("structural", "behavior", "sequence"):
        if group not in selected_groups:
            continue
        for name in feature_groups.get(group, []):
            if name not in names:
                names.append(name)
    sids = sorted(candidates)
    X = np.full((len(sids), len(names)), np.nan, dtype=np.float64)
    for row, sid in enumerate(sids):
        values = candidates[sid]["features"]
        for column, name in enumerate(names):
            value = values.get(name)
            if value is not None:
                X[row, column] = float(value)
    groups = [str(candidates[sid].get("cv_group")) for sid in sids]
    families = [str(candidates[sid].get("family")) for sid in sids]
    return sids, names, X, groups, families


def _run_variants(
    X: np.ndarray,
    y: np.ndarray,
    groups: Sequence[str],
    feature_names: Sequence[str],
    variants: Sequence[Dict[str, object]],
    n_boot: int = 50,
):
    reports = {}
    for variant in variants:
        kind = str(variant["kind"])
        label = str(variant["label"])
        if kind == "single_metric":
            scores = M.single_metric_scores(
                feature_names,
                X,
                str(variant["metric"]),
                variant.get("direction"),
            )
            reports[label] = {
                "kind": kind,
                "metric": variant["metric"],
                "metrics": M.evaluate_ranking(
                    y, scores, groups=groups, n_boot=0
                ),
            }
        elif kind == "model":
            reports[label] = M.grouped_cv_evaluate(
                X,
                y,
                groups,
                feature_names,
                model_kind=str(variant["model"]),
                strategy=str(variant.get("strategy", "uniform")),
                n_boot=n_boot,
                seed=int(variant.get("seed", 42)),
            )
        else:
            raise ValueError("unknown variant kind: %s" % kind)
    return reports


def cmd_train(args) -> int:
    feature_payload = _read_json(Path(args.features))
    dataset = feature_payload.get("dataset")
    ledger = _read_json(Path(args.labels))
    sids, names, X, groups, families = assemble_feature_matrix(
        feature_payload,
        selected_groups=(
            [g.strip() for g in args.feature_groups.split(",") if g.strip()]
            if args.feature_groups else None
        ),
    )
    # Fail-closed label provenance/leakage validation happens before any fitting.
    label_map = M.validate_label_ledger(ledger, sids, dataset=dataset)
    keep = [index for index, sid in enumerate(sids) if sid in label_map]
    if len(keep) < 2:
        raise M.LabelLeakageError("need at least two labeled candidates")
    X_keep = X[keep]
    y_keep = np.asarray([label_map[sids[i]] for i in keep], dtype=np.float64)
    groups_keep = [groups[i] for i in keep]
    sids_keep = [sids[i] for i in keep]
    # Drop columns with zero finite values in this labeled subset; keep all others.
    finite_counts = np.isfinite(X_keep).sum(axis=0)
    keep_cols = [j for j in range(len(names)) if finite_counts[j] > 0]
    X_keep = X_keep[:, keep_cols]
    used_names = [names[j] for j in keep_cols]
    start = time.perf_counter()
    evaluation = M.grouped_cv_evaluate(
        X_keep,
        y_keep,
        groups_keep,
        used_names,
        model_kind=args.model_kind,
        strategy=args.strategy,
        n_boot=args.n_boot,
        seed=42,
    )
    train_seconds = time.perf_counter() - start
    # Fit the final deployable model on all labeled candidates.
    if args.model_kind == "ridge":
        model = M.RidgeRegressor(alpha=1.0).fit(X_keep, y_keep)
    else:
        max_per = (
            M.PAIR_CAP_PER_GROUP_PAIR if args.strategy in ("balanced", "hard") else None
        )
        model = M.PairwiseLinearSurrogate(max_per_group_pair=max_per, seed=42)
        oof = None
        use_hard = False
        if args.strategy == "hard":
            oof = M.inner_oof_scores(X_keep, y_keep, groups_keep, seed=42)
            use_hard = oof is not None
        model.fit(
            X_keep,
            y_keep,
            groups=groups_keep,
            oof_scores=oof,
            use_hard=use_hard,
        )
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    model_doc = model.to_dict()
    model_doc["feature_names"] = used_names
    model_doc["dataset"] = dataset
    model_doc["label_kind"] = ledger.get("label_kind")
    model_doc["label_provenance"] = {
        "source": ledger.get("source"),
        "evaluation_split": ledger.get("evaluation_split"),
    }
    combined = model.to_dict()
    combined.update(
        {
            "feature_names": used_names,
            "dataset": dataset,
            "label_kind": ledger.get("label_kind"),
            "label_provenance": model_doc["label_provenance"],
        }
    )
    _write(out_dir / "model.json", combined)
    result = {
        "schema": "genrec.sid_ranking_surrogate.train_result/1",
        "dataset": dataset,
        "n_labeled_candidates": len(sids_keep),
        "n_groups": len(set(groups_keep)),
        "feature_groups": args.feature_groups,
        "feature_names": used_names,
        "evaluation": evaluation,
        "training_cpu_seconds": float(train_seconds),
        "training_peak_rss_mb": _peak_rss_mb(),
        "model_path": str(out_dir / "model.json"),
    }
    _write(out_dir / "evaluation.json", result)
    print(
        json.dumps(
            {
                "n_labeled_candidates": len(sids_keep),
                "n_groups": len(set(groups_keep)),
                "oof_metrics": evaluation["oof_metrics"],
                "training_cpu_seconds": result["training_cpu_seconds"],
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0


def cmd_score(args) -> int:
    root = A.find_repo_root(Path(args.repo_root) if args.repo_root else None)
    items_parquet = (
        Path(args.items_parquet)
        if args.items_parquet
        else root / "results/stage0_build_parquet_2018/items.parquet"
    )
    train_parquet = (
        Path(args.train_parquet)
        if args.train_parquet
        else root / "results/stage0_build_parquet_2018/train.parquet"
    )
    n_items = _n_items_from_parquet(items_parquet)
    sid_path = Path(args.sid_file)
    if not sid_path.is_absolute():
        # Keep paths relative to cwd or repository root as the caller supplied.
        candidate = Path(args.sid_file)
        if not candidate.is_file():
            candidate = root / args.sid_file
        sid_path = candidate
    if not sid_path.is_file():
        raise FileNotFoundError("SID file not found: %s" % args.sid_file)
    context, _ = _build_behavior(root, items_parquet, train_parquet)
    start = time.perf_counter()
    table, flat, feature_groups, gate = _extract_one(sid_path, context, n_items)
    extraction_seconds = time.perf_counter() - start
    result = {
        "schema": "genrec.sid_ranking_surrogate.score/1",
        "sid_file": str(sid_path),
        "sid_sha256": table.sha256,
        "gate": gate,
        "feature_groups": feature_groups,
        "features": flat,
    }
    if args.model:
        model, payload = M.load_model(Path(args.model))
        feature_names = list(payload.get("feature_names") or [])
        if not feature_names:
            raise ValueError("model file does not declare feature_names")
        X = np.asarray(
            [[flat.get(name) if flat.get(name) is not None else np.nan for name in feature_names]],
            dtype=np.float64,
        )
        start_score = time.perf_counter()
        score = float(model.predict(X)[0])
        result.update(
            {
                "score_kind": "trained_model",
                "model_path": str(args.model),
                "model_schema": payload.get("schema"),
                "model_type": payload.get("model_type"),
                "feature_names": feature_names,
                "score": score,
                "scoring_cpu_seconds": float(time.perf_counter() - start_score),
            }
        )
    elif args.metric:
        metric_names = sorted(flat)
        X = np.asarray(
            [[flat.get(name) if flat.get(name) is not None else np.nan for name in metric_names]],
            dtype=np.float64,
        )
        start_score = time.perf_counter()
        score = float(
            M.single_metric_scores(
                metric_names, X, args.metric, direction=args.direction
            )[0]
        )
        result.update(
            {
                "score_kind": "single_metric",
                "metric": args.metric,
                "direction": float(
                    args.direction
                    if args.direction is not None
                    else M.SINGLE_METRIC_DIRECTIONS.get(args.metric, 1.0)
                ),
                "score": score,
                "scoring_cpu_seconds": float(time.perf_counter() - start_score),
            }
        )
    else:
        raise ValueError("score requires --model or --metric")
    result["extraction_cpu_seconds"] = float(extraction_seconds)
    result["peak_rss_mb"] = _peak_rss_mb()
    _write(Path(args.out), result)
    print(json.dumps({"sid_sha256": table.sha256, "score": result["score"], "score_kind": result["score_kind"]}, indent=2))
    return 0


def run_fixture_demo(
    out_dir: Path,
    feature_groups: Optional[Dict[str, Sequence[str]]] = None,
    n_boot: int = 50,
) -> Dict[str, object]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    fixture = FX.make_fixture(feature_groups=feature_groups)
    X = fixture["X"]
    y = fixture["labels"]
    groups = fixture["groups"]
    names = fixture["feature_names"]
    sids = fixture["sids"]
    start = time.perf_counter()
    variants = [
        {"kind": "single_metric", "label": "single:l1_utilization", "metric": "l1_utilization"},
        {"kind": "single_metric", "label": "single:prefix_behavior", "metric": "beh_prefix_lift_abs"},
        {"kind": "single_metric", "label": "single:sequence_accuracy", "metric": "seq_full_id_accuracy"},
        {"kind": "model", "label": "ridge_all", "model": "ridge"},
        {"kind": "model", "label": "pairwise_uniform_all", "model": "pairwise", "strategy": "uniform"},
        {"kind": "model", "label": "pairwise_balanced_all", "model": "pairwise", "strategy": "balanced"},
        {"kind": "model", "label": "pairwise_hard_all", "model": "pairwise", "strategy": "hard"},
    ]
    group_names = list((fixture.get("feature_groups") or {}).keys())
    available = [g for g in ("structural", "behavior", "sequence") if g in group_names]
    ablation_results = {}
    for group in available:
        cols = [
            index
            for index, name in enumerate(names)
            if name in fixture["feature_groups"][group]
        ]
        if len(cols) == 0:
            continue
        for model_kind, strategy, label in (
            ("pairwise", "balanced", "ablation_%s_pairwise" % group),
            ("ridge", "uniform", "ablation_%s_ridge" % group),
        ):
            ablation_results[label] = M.grouped_cv_evaluate(
                X[:, cols],
                y,
                groups,
                [names[index] for index in cols],
                model_kind=model_kind,
                strategy=strategy,
                n_boot=n_boot,
                seed=42,
            )
    variants_results = _run_variants(
        X, y, groups, names, variants, n_boot=n_boot
    )
    variants_results.update(ablation_results)
    # Final deployable pairwise model on the synthetic fixture.
    final_model = M.PairwiseLinearSurrogate(seed=42).fit(X, y, groups=groups)
    model_doc = final_model.to_dict()
    model_doc.update(
        {
            "feature_names": names,
            "dataset": "synthetic_fixture",
            "evidence_scope": FX.FIXTURE_NOTE,
            "feature_groups": fixture["feature_groups"],
        }
    )
    _write(out_dir / "fixture_demo_model.json", model_doc)
    # Offline label-budget replay on the same fixture (not an online experiment).
    unique_groups = sorted(set(groups))
    initial = []
    for group in unique_groups[: min(6, len(unique_groups))]:
        initial.append(groups.index(group))
    replay = R.replay_budget(
        X,
        y,
        names,
        initial_indices=initial,
        budget=min(12, len(sids) - len(initial)),
        seed=42,
    )
    demo = {
        "schema": "genrec.sid_ranking_surrogate.fixture_demo/1",
        "evidence_scope": FX.FIXTURE_NOTE,
        "fixture": {
            "n_candidates": len(sids),
            "n_groups": len(unique_groups),
            "n_features": len(names),
            "feature_groups": fixture["feature_groups"],
            "seed": fixture["seed"],
        },
        "variants": variants_results,
        "replay": replay,
        "model_path": str(out_dir / "fixture_demo_model.json"),
        "model_weights_summary": {
            "n_weights": len(final_model.weights),
            "l2_norm": float(np.linalg.norm(final_model.weights)),
        },
        "cpu_seconds": float(time.perf_counter() - start),
        "peak_rss_mb": _peak_rss_mb(),
    }
    _write(out_dir / "FIXTURE_DEMO.json", demo)
    return demo


def cmd_demo_fixture(args) -> int:
    feature_groups = None
    if args.features:
        feature_payload = _read_json(Path(args.features))
        feature_groups = feature_payload.get("feature_groups")
    demo = run_fixture_demo(
        Path(args.out_dir), feature_groups=feature_groups, n_boot=args.n_boot
    )
    print(
        json.dumps(
            {
                "evidence_scope": demo["evidence_scope"],
                "variants": {
                    key: {
                        "model": value.get("model"),
                        "strategy": value.get("strategy"),
                        "oof_metrics": value.get("oof_metrics", value.get("metrics")),
                    }
                    for key, value in demo["variants"].items()
                },
                "cpu_seconds": demo["cpu_seconds"],
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="sid_ranking_surrogate",
        description="Issue #1211 SID ranking surrogate prototype (CPU only)",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    audit = sub.add_parser("audit", help="build the 2018 SID->T5 artifact index")
    audit.add_argument("--repo-root", default=None)
    audit.add_argument("--dataset", default=A.DATASET)
    audit.add_argument("--stage3-root", default=None)
    audit.add_argument("--items-parquet", default=None)
    audit.add_argument("--disable-partition-links", action="store_true")
    audit.add_argument("--out", required=True)
    audit.set_defaults(func=cmd_audit)

    feat = sub.add_parser("features", help="extract structural/behaviour/sequence features")
    feat.add_argument("--repo-root", default=None)
    feat.add_argument("--dataset", default=A.DATASET)
    feat.add_argument("--artifacts", required=True)
    feat.add_argument("--items-parquet", default=None)
    feat.add_argument("--train-parquet", default=None)
    feat.add_argument("--out", required=True)
    feat.set_defaults(func=cmd_features)

    train = sub.add_parser("train", help="train/evaluate a surrogate from a label ledger")
    train.add_argument("--features", required=True)
    train.add_argument("--labels", required=True)
    train.add_argument("--out-dir", required=True)
    train.add_argument("--model-kind", choices=["pairwise", "ridge"], default="pairwise")
    train.add_argument("--strategy", choices=["uniform", "balanced", "hard"], default="balanced")
    train.add_argument("--feature-groups", default=None)
    train.add_argument("--n-boot", type=int, default=50)
    train.set_defaults(func=cmd_train)

    score = sub.add_parser("score", help="score one new SID file without training T5")
    score.add_argument("--repo-root", default=None)
    score.add_argument("--sid-file", required=True)
    score.add_argument("--items-parquet", default=None)
    score.add_argument("--train-parquet", default=None)
    score.add_argument("--model", default=None)
    score.add_argument("--metric", default=None)
    score.add_argument("--direction", type=float, default=None)
    score.add_argument("--out", required=True)
    score.set_defaults(func=cmd_score)

    demo = sub.add_parser("demo-fixture", help="run synthetic-fixture training/eval/replay demo")
    demo.add_argument("--out-dir", required=True)
    demo.add_argument("--features", default=None)
    demo.add_argument("--n-boot", type=int, default=50)
    demo.set_defaults(func=cmd_demo_fixture)
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except M.LabelLeakageError as exc:
        print(json.dumps({"error": "LABEL_LEAKAGE_REJECTED", "detail": str(exc)}), file=sys.stderr)
        return 3
    except Exception as exc:
        print(json.dumps({"error": type(exc).__name__, "detail": str(exc)}), file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
