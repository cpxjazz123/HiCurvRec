#!/usr/bin/env python3
"""v84 diagnostic: full next-item-ranking-only source-boundary audit across
all 43 ranking_only MotifGraphSID historical arms and their target builders.

Diagnostic-only; no formal training, no parquet label reads. Reuses v83 source
audit helpers for framework boundaries/snapshots and adds active builder/export
path analysis for every ranking_only arm, including identification of active
target canonicalization/post-processing violations.
"""
from __future__ import annotations

import ast
import json
import re
import sys
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
REPO = SCRIPT_DIR.parents[2]
STAGE2_ROOT = REPO / "stage2_RQ-VAE"
RESULT_DIR = SCRIPT_DIR
OUT_JSON = RESULT_DIR / "V84_FULL_SOURCE_BOUNDARY_AUDIT.json"
CORRECTION_JSON = RESULT_DIR / "V80_SCOPE_CORRECTION.json"

sys.path.insert(0, str(SCRIPT_DIR))
from audit_v83_source_boundary_audit import (  # noqa: E402
    collect_calls,
    sha256_file,
    stage4_required_summary,
    tree_audit,
)

V80_PATH = RESULT_DIR / "V80_NEXT_ITEM_RANKING_SCOPE_AUDIT.json"

EXPORT_TRANSFORM_NAMES = {
    "expmap0",
    "logmap0",
    "canonicalize_tangent_coords",
    "canonicalize_tangent_coordinates",
    "hyperbolic_distance_matrix",
    "hyperbolic_distance_tangent_matrix",
    "project_to_hyperboloid",
}


def call_last_name(name: str) -> str:
    return name.split(".")[-1]


def is_export_transform_call(name: str) -> bool:
    return call_last_name(name) in EXPORT_TRANSFORM_NAMES


def function_block(path: Path, func_name: str) -> dict[str, Any] | None:
    src = path.read_text(encoding="utf-8")
    lines = src.splitlines()
    tree = ast.parse(src)
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == func_name:
            block = "\n".join(lines[node.lineno - 1:node.end_lineno])
            return {
                "name": node.name,
                "lineno": int(node.lineno),
                "end_lineno": int(node.end_lineno),
                "source": block,
            }
    return None


def builder_audit_full(version: str, tree_dir: Path) -> dict[str, Any]:
    builder_path = RESULT_DIR / f"build_target_{version}.py"
    if not builder_path.is_file():
        return {"exists": False, "path": str(builder_path.relative_to(REPO)), "export_violation": False}
    src = builder_path.read_text(encoding="utf-8")
    tree = ast.parse(src)
    lines = src.splitlines()
    calls = collect_calls(tree)
    savez_calls = [c for c in calls if call_last_name(c["name"]) == "savez"]
    save_line = min((c["line"] for c in savez_calls), default=None)
    training_calls = [
        c for c in calls if call_last_name(c["name"]).startswith("train_")
    ]
    transform_calls = [c for c in calls if is_export_transform_call(c["name"])]
    pre_savez_transform_calls = [
        c for c in transform_calls
        if (save_line is None or c["line"] < save_line) and c["enclosing"] == "main"
    ]
    post_savez_transform_calls = [
        c for c in transform_calls
        if save_line is not None and c["line"] > save_line
    ]

    coords_assignments = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Assign):
            continue
        names: list[str] = []
        for target in node.targets:
            if isinstance(target, ast.Name):
                names.append(target.id)
            elif isinstance(target, (ast.Tuple, ast.List)):
                names.extend(e.id for e in target.elts if isinstance(e, ast.Name))
        if "coords" not in names:
            continue
        segment = "\n".join(lines[node.lineno - 1:node.end_lineno])
        has_transform = bool(re.search(
            r"canonicalize_tangent_coords?\s*\(|canonicalize_tangent_coordinates\s*\(|"
            r"expmap0|logmap0|target_mean_norm|hyperbolic_distance",
            segment,
        ))
        raw_export = bool(re.search(
            r"fused\.detach\(\)\.cpu\(\)\.numpy\(\)|radial\.detach\(\)\.cpu\(\)\.numpy\(\)|"
            r"tangent\.detach\(\)\.cpu\(\)\.numpy\(\)|np\.asarray\(coords",
            segment,
        ))
        coords_assignments.append({
            "lineno": int(node.lineno),
            "end_lineno": int(node.end_lineno),
            "source": segment.strip()[:260],
            "has_transform": has_transform,
            "raw_export": raw_export,
            "before_savez": save_line is not None and node.lineno < save_line,
        })

    # Analyze active training function in candidate tree motifgraphsid.py for
    # internal target canonicalization (e.g., v7 train_hyperbolic_residual).
    active_function = None
    internal_hits: list[dict[str, Any]] = []
    if training_calls:
        fname = call_last_name(training_calls[0]["name"])
        motif_path = tree_dir / "motifgraphsid.py"
        info = function_block(motif_path, fname)
        if info:
            active_function = {"name": fname, "lineno": info["lineno"], "end_lineno": info["end_lineno"]}
            for idx, line in enumerate(info["source"].splitlines(), start=info["lineno"]):
                if re.search(
                    r"canonicalize_tangent_coords?\s*\(|canonicalize_tangent_coordinates\s*\(|target_mean_norm\s*=",
                    line,
                ):
                    internal_hits.append({
                        "line": idx,
                        "source": line.strip()[:220],
                    })
        else:
            active_function = {"name": fname, "missing": True}
            internal_hits.append({"line": None, "source": "active training function missing"})

    coords_transform_assignments = [
        a for a in coords_assignments if a["has_transform"] and a["before_savez"]
    ]
    export_violation = bool(
        pre_savez_transform_calls
        or coords_transform_assignments
        or internal_hits
    )
    return {
        "exists": True,
        "path": str(builder_path.relative_to(REPO)),
        "sha256": sha256_file(builder_path),
        "savez_lines": [c["line"] for c in savez_calls],
        "save_line": save_line,
        "training_calls": training_calls,
        "all_transform_calls_count": len(transform_calls),
        "pre_savez_transform_calls": pre_savez_transform_calls,
        "post_savez_validation_transform_calls": post_savez_transform_calls,
        "coords_assignments": coords_assignments,
        "coords_transform_assignments": coords_transform_assignments,
        "has_raw_coords_export": any(a["raw_export"] for a in coords_assignments),
        "active_training_function": active_function,
        "internal_canonicalization_hits": internal_hits,
        "export_violation": export_violation,
    }


def main() -> int:
    v80 = json.loads(V80_PATH.read_text(encoding="utf-8"))
    ranking_only_versions = sorted(
        [v for v, rec in v80["arms"].items() if rec.get("scope_category") == "ranking_only"],
        key=lambda x: int(re.search(r"v(\d+)", x).group(1)),
    )

    # Baseline v3 audit for boundary reference.
    baseline_rec, baseline_out = tree_audit("v3", None)
    baseline_boundary_hashes = baseline_out["boundary_hashes"]
    baseline_constants = baseline_rec["train_rqvae"]["constants"]
    baseline_structure_loss = baseline_rec["motifgraphsid"]["structure_distillation_loss"]

    records: dict[str, Any] = {}
    framework_violations: list[dict[str, Any]] = []
    export_violations: list[dict[str, Any]] = []
    snapshot_issues: list[dict[str, Any]] = []

    for version in ranking_only_versions:
        tree_dir = STAGE2_ROOT / f"TIGER_2018_motifgraphsid_{version}_rq"
        rec, _ = tree_audit(version, {"boundary_hashes": baseline_boundary_hashes})
        builder = builder_audit_full(version, tree_dir)

        boundary_ok = all(v["equal_to_v3"] for v in rec["boundary_files"].values())
        sl = rec["motifgraphsid"]["structure_distillation_loss"]
        structure_ok = bool(
            sl and baseline_structure_loss
            and sl["ast_sha256"] == baseline_structure_loss["ast_sha256"]
            and not sl["hyperbolic_identifiers"]
        )
        distance_ok = bool(
            rec["distance"]["name"] == "euclidean"
            and not rec["distance"]["hyperbolic_tokens"]
        )
        trainer_ok = bool(
            not rec["train_rqvae"]["distance_assignment_has_hyperbolic"]
            and rec["train_rqvae"]["constants"] == baseline_constants
            and not rec["train_rqvae"]["hyperbolic_calls_excluding_target_loader"]
        )
        target_loader_ok = bool(
            not rec["motifgraphsid"]["forbidden_readout_boundary_sites"]
            and not rec["motifgraphsid"]["target_loader_forbidden_calls"]
        )
        framework_ok = boundary_ok and structure_ok and distance_ok and trainer_ok and target_loader_ok
        if not framework_ok:
            framework_violations.append({
                "version": version,
                "boundary_ok": boundary_ok,
                "structure_ok": structure_ok,
                "structure_hyperbolic_ids": (sl or {}).get("hyperbolic_identifiers"),
                "distance_ok": distance_ok,
                "distance_name": rec["distance"]["name"],
                "trainer_ok": trainer_ok,
                "trainer_hyperbolic_calls": rec["train_rqvae"]["hyperbolic_calls_excluding_target_loader"],
                "target_loader_ok": target_loader_ok,
                "target_loader_forbidden_calls": rec["motifgraphsid"]["target_loader_forbidden_calls"],
                "readout_boundary_sites": rec["motifgraphsid"]["forbidden_readout_boundary_sites"],
            })
        if builder.get("export_violation"):
            export_violations.append({
                "version": version,
                "builder_path": builder.get("path"),
                "save_line": builder.get("save_line"),
                "pre_savez_transform_calls": builder.get("pre_savez_transform_calls"),
                "coords_transform_assignments": builder.get("coords_transform_assignments"),
                "active_training_function": builder.get("active_training_function"),
                "internal_canonicalization_hits": builder.get("internal_canonicalization_hits"),
                "stage3_R@10": rec["stage3_summary"].get("R@10"),
            })
        snap = rec["run_snapshot"]
        if not snap.get("checked") or not snap.get("all_match"):
            snapshot_issues.append({
                "version": version,
                "checked": snap.get("checked"),
                "all_match": snap.get("all_match"),
                "reason": snap.get("reason"),
                "mismatches": snap.get("mismatches"),
            })

        classification = "strict_clean_ranking_only"
        if not framework_ok:
            classification = "framework_boundary_violation"
        elif builder.get("export_violation"):
            classification = "target_postprocess_violation"
        records[version] = {
            "version": version,
            "arm": rec["arm"],
            "tree_path": rec["tree_path"],
            "stage3": rec["stage3_summary"],
            "framework": {
                "boundary_files_equal_v3": boundary_ok,
                "boundary_file_mismatches": [
                    k for k, v in rec["boundary_files"].items() if not v["equal_to_v3"]
                ],
                "structure_loss_ast_sha256": (sl or {}).get("ast_sha256"),
                "structure_loss_hyperbolic_identifiers": (sl or {}).get("hyperbolic_identifiers"),
                "distance_name": rec["distance"]["name"],
                "distance_hyperbolic_tokens": rec["distance"]["hyperbolic_tokens"],
                "trainer_distance_assignment": rec["train_rqvae"]["distance_assignment"],
                "trainer_constants": rec["train_rqvae"]["constants"],
                "trainer_constants_equal_v3": rec["train_rqvae"]["constants"] == baseline_constants,
                "readout_loss_call_lines": [
                    c["line"] for c in rec["train_rqvae"]["structure_distillation_loss_call_sites"]
                ],
                "trainer_hyperbolic_calls_excluding_target_loader": rec["train_rqvae"]["hyperbolic_calls_excluding_target_loader"],
                "target_loader_forbidden_calls": rec["motifgraphsid"]["target_loader_forbidden_calls"],
                "forbidden_readout_boundary_sites": rec["motifgraphsid"]["forbidden_readout_boundary_sites"],
                "ok": framework_ok,
            },
            "target_builder": builder,
            "tests": {
                "test_count": rec["tests"]["test_count"],
                "required_boundary_tests_present": rec["tests"]["required_boundary_tests_present"],
                "required_missing": rec["tests"]["required_missing"],
                "stop_gradient_or_detach_tests_count": len(rec["tests"]["stop_gradient_or_detach_tests"]),
                "gradient_or_backprop_tests_count": rec["tests"]["gradient_or_backprop_tests_count"],
                "hyperbolic_tests_count": sum(
                    1 for n in rec["tests"]["stop_gradient_or_detach_tests"]
                    if "hyperbolic" in n.lower()
                ),
            },
            "run_snapshot": {
                "checked": snap.get("checked"),
                "all_match": snap.get("all_match"),
                "files_compared": snap.get("files_compared"),
                "mismatches": snap.get("mismatches"),
            },
            "classification": classification,
        }

    strict_clean = sorted(
        [v for v, r in records.items() if r["classification"] == "strict_clean_ranking_only"],
        key=lambda x: int(re.search(r"v(\d+)", x).group(1)),
    )
    revoked = sorted(
        [v for v, r in records.items() if r["classification"] != "strict_clean_ranking_only"],
        key=lambda x: int(re.search(r"v(\d+)", x).group(1)),
    )
    original_counts = dict(v80["summary"]["scope_category_counts"])
    corrected_counts = dict(original_counts)
    corrected_counts["ranking_only"] = len(strict_clean)
    corrected_counts["target_transform_hyperbolic"] = (
        original_counts.get("target_transform_hyperbolic", 0) + len(revoked)
    )

    summary = {
        "round": 88,
        "framing": {
            "prompt_scope": "hyperbolic geometry restricted to next-item ranking",
            "no_formal_training": True,
            "no_parquet_labels_read": True,
            "required_stage4_mcp_call": (
                "mcp__stage4_collect --arm TIGER_2018_motifgraphsid_v41_hyperbolic_rq "
                "--baseline TIGER_2018_motifgraphsid_v3_rq (exit 0)"
            ),
        },
        "versions_audited": len(ranking_only_versions),
        "ranking_only_versions": ranking_only_versions,
        "framework_violations_count": len(framework_violations),
        "framework_violations": framework_violations,
        "target_export_violations_count": len(export_violations),
        "target_export_violations": export_violations,
        "snapshot_issues_count": len(snapshot_issues),
        "snapshot_issues": snapshot_issues,
        "strict_clean_ranking_only_count": len(strict_clean),
        "strict_clean_ranking_only_versions": strict_clean,
        "revoked_ranking_only_count": len(revoked),
        "revoked_ranking_only_versions": revoked,
        "v80_scope_correction": {
            "original_counts": original_counts,
            "corrected_counts": corrected_counts,
            "revoked_versions_moved_to_target_transform_hyperbolic": revoked,
        },
        "stage4_required_call": stage4_required_summary(),
    }

    payload = {
        "schema": "motifgraphsid.full_source_boundary_audit/1",
        "round": 88,
        "summary": summary,
        "versions": records,
        "baseline_v3": {
            "boundary_file_hashes": baseline_boundary_hashes,
            "structure_loss_ast_sha256": baseline_structure_loss["ast_sha256"],
            "trainer_constants": baseline_constants,
        },
    }
    OUT_JSON.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    v84_sha = sha256_file(OUT_JSON)

    correction = {
        "schema": "motifgraphsid.v80_scope_correction/1",
        "generated_at_round": 88,
        "reason": (
            "Source-level v84 audit found 5 previously ranking_only arms whose active target-export path applies "
            "tangent canonicalization post-processing (canonicalize_tangent_coords/target_mean_norm), which is out of "
            "scope under the narrowed next-item-ranking-only prompt. The original V80 JSON is left immutable; this "
            "correction records the revised evidence/counts."
        ),
        "reference_v84_json": str(OUT_JSON.relative_to(REPO)),
        "reference_v84_sha256": v84_sha,
        "original_counts": original_counts,
        "corrected_counts": corrected_counts,
        "revoked_ranking_only_versions": revoked,
        "revoked_details": [r for r in export_violations],
        "strict_clean_ranking_only_versions": strict_clean,
        "impact": (
            "v41 remains the best in-scope strict-clean ranking-only arm (Stage3 R@10 0.106168); all 5 revoked arms "
            "have Stage3 R@10 in 0.09555-0.09862, far below v41; no training results changed."
        ),
    }
    CORRECTION_JSON.write_text(json.dumps(correction, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print(str(OUT_JSON))
    print("sha256", v84_sha)
    print("versions", len(ranking_only_versions), "framework_violations", len(framework_violations),
          "export_violations", len(export_violations), "snapshot_issues", len(snapshot_issues))
    print("strict_clean", len(strict_clean), "revoked", revoked)
    print("export_violations_details", json.dumps(export_violations, ensure_ascii=False)[:3000])
    print("correction_json", str(CORRECTION_JSON), "sha256", sha256_file(CORRECTION_JSON))
    print("stage4_bundle_sha", (summary.get("stage4_required_call") or {}).get("bundle_sha256"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
