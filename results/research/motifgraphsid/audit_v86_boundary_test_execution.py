#!/usr/bin/env python3
"""v86 diagnostic: focused boundary-test execution audit for next batch of
strict-clean in-scope MotifGraphSID candidate trees.

Runs selected common readout/STE/Huber/switch + stop-gradient/detach and
mechanism-specific boundary tests for v29/v30/v39/v42/v43/v45 (no formal
training, no full suite/benchmark, no parquet labels).
"""
from __future__ import annotations

import ast
import glob
import hashlib
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
REPO = SCRIPT_DIR.parents[2]
STAGE2_ROOT = REPO / "stage2_RQ-VAE"
RESULT_DIR = SCRIPT_DIR
OUT_JSON = RESULT_DIR / "V86_BOUNDARY_TEST_AUDIT.json"
PYTHON = "/home/wlia0047/ar57_scratch/wenyu/genrec_env_v2/bin/python3.9"

VERSIONS = [
    "v29_hyperbolic",
    "v30_hyperbolic",
    "v39_hyperbolic",
    "v42_hyperbolic",
    "v43_hyperbolic",
    "v45_hyperbolic",
]

COMMON_READOUT_TESTS = [
    "tests/test_motifgraphsid_grad.py::test_structure_distillation_loss_reaches_readout_and_encoder",
    "tests/test_motifgraphsid_grad.py::test_cumulative_quantized_forward_value_and_ste_backward",
    "tests/test_motifgraphsid_grad.py::test_structure_loss_is_disabled_with_zero_weight_and_empty_mask",
    "tests/test_motifgraphsid_grad.py::test_huber_formula_matches_reference",
]
COMMON_WIRING_TEST = "tests/test_trainer_wiring.py::test_fixed_structure_weight_and_switch_gate"
STOPGRAD_COMMON_TEST = (
    "tests/test_motifgraphsid_grad.py::"
    "test_stop_gradient_prototype_hyperbolic_logits_detaches_prototypes_and_backprops_anchor"
)
MECHANISM_TESTS = {
    "v29_hyperbolic": [
        "tests/test_motifgraphsid_grad.py::test_v3_faithful_euclidean_logits_and_dual_loss_terms",
        "tests/test_motifgraphsid_grad.py::test_v3_faithful_dual_geometry_training_reduces_loss",
    ],
    "v30_hyperbolic": [
        "tests/test_motifgraphsid_grad.py::test_radial_prototype_hyperbolic_logits_detaches_table_prototypes",
        "tests/test_motifgraphsid_grad.py::test_radial_prototype_dual_geometry_training_reduces_loss",
    ],
    "v39_hyperbolic": [
        "tests/test_motifgraphsid_grad.py::test_reverse_consensus_hyperbolic_consistency_detaches_views_and_trains_fused_anchor_rows",
        "tests/test_motifgraphsid_grad.py::test_dual_reverse_consensus_consistency_dual_geometry_training_reduces_loss",
    ],
    "v42_hyperbolic": [
        "tests/test_motifgraphsid_grad.py::test_dual_consensus_reverse_consensus_detaches_views_attention_and_table",
        "tests/test_motifgraphsid_grad.py::test_dual_consensus_reverse_consensus_uses_fixed_equal_uniform_attention_mixture",
    ],
    "v43_hyperbolic": [
        "tests/test_motifgraphsid_grad.py::test_attention_weighted_logit_consensus_detaches_views_attention_and_table",
        "tests/test_motifgraphsid_grad.py::test_attention_weighted_logit_consensus_uses_weighted_mean_logits_teacher",
    ],
    "v45_hyperbolic": [
        "tests/test_motifgraphsid_grad.py::test_dense_dual_row_reverse_consensus_averages_anchors_and_targets_and_grad_rows",
        "tests/test_motifgraphsid_grad.py::test_attention_weighted_reverse_consensus_detaches_views_attention_and_table",
    ],
}


def test_name_in_file(tree_dir: Path, selector: str) -> tuple[bool, str]:
    rel_file, _, test_name = selector.partition("::")
    path = tree_dir / rel_file
    if not path.is_file():
        return False, "missing test file"
    parsed = ast.parse(path.read_text(encoding="utf-8"))
    names = {
        node.name
        for node in ast.walk(parsed)
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name.startswith("test_")
    }
    return (test_name in names, "ok" if test_name in names else "missing test function")


def parse_pytest_counts(output: str) -> dict[str, int]:
    counts = {"passed": 0, "failed": 0, "errors": 0, "skipped": 0}
    tail = "\n".join(output.strip().splitlines()[-8:])
    for key in ("passed", "failed", "errors", "skipped"):
        total = 0
        for pat in ([key] if key != "errors" else ["errors", "error"]):
            for match in re.finditer(r"(\d+)\s+" + pat + r"\b", tail):
                total = max(total, int(match.group(1)))
        counts[key] = total
    return counts


def stage4_bundle_summary() -> dict[str, Any]:
    arm = "TIGER_2018_motifgraphsid_v29_hyperbolic_rq"
    baseline = "TIGER_2018_motifgraphsid_v3_rq"
    paths = sorted(glob.glob(str(RESULT_DIR / "stage4" / arm / baseline / "*" / "collect.json")))
    if not paths:
        return {"found": False}
    path = Path(paths[-1])
    data = json.loads(path.read_text(encoding="utf-8"))
    vp = data.get("validation_paired") or {}
    levels = vp.get("levels") or {}
    sl = data.get("sid_layers") or {}
    tg = data.get("target_geometry") or {}
    return {
        "found": True,
        "bundle_path": str(path.relative_to(REPO)),
        "bundle_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "arm": data.get("arm"),
        "baseline": data.get("baseline"),
        "validation_paired": {
            "n": vp.get("n_validation_rows"),
            "levels": {
                k: {
                    "n": (levels.get(k) or {}).get("n"),
                    "candidate_hits": (levels.get(k) or {}).get("candidate_hits"),
                    "baseline_hits": (levels.get(k) or {}).get("baseline_hits"),
                    "delta_pp": (levels.get(k) or {}).get("delta_pp"),
                    "mcnemar_p": (levels.get(k) or {}).get("mcnemar_p"),
                    "bootstrap_ci95_pp": (levels.get(k) or {}).get("bootstrap_ci95_pp"),
                    "discordant": (levels.get(k) or {}).get("discordant"),
                }
                for k in ("top10", "top5", "top1")
            },
        },
        "sid_layers": {
            "candidate_global": sl.get("candidate_global"),
            "baseline_global": sl.get("baseline_global"),
            "bucket_migration": sl.get("bucket_migration"),
        },
        "target_geometry": {
            "neighbor_overlap_at_10_vs_baseline": tg.get("neighbor_overlap_at_10_vs_baseline"),
            "valid_mask_agreement": tg.get("valid_mask_agreement"),
            "candidate": tg.get("candidate_geometry"),
            "baseline": tg.get("baseline_geometry"),
        },
    }


def main() -> int:
    results: dict[str, Any] = {}
    for version in VERSIONS:
        tree_dir = STAGE2_ROOT / f"TIGER_2018_motifgraphsid_{version}_rq"
        selected = (
            list(COMMON_READOUT_TESTS)
            + [COMMON_WIRING_TEST, STOPGRAD_COMMON_TEST]
            + list(MECHANISM_TESTS[version])
        )
        selector_checks = []
        missing = []
        for selector in selected:
            ok, reason = test_name_in_file(tree_dir, selector)
            selector_checks.append({"selector": selector, "present": ok, "reason": reason})
            if not ok:
                missing.append(selector)
        if missing:
            results[version] = {
                "version": version,
                "arm": tree_dir.name,
                "tree_path": str(tree_dir.relative_to(REPO)),
                "selected_tests": selected,
                "selector_checks": selector_checks,
                "missing_tests": missing,
                "executed": False,
                "passed": False,
                "returncode": None,
            }
            continue
        env = dict(os.environ)
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        env["CUDA_VISIBLE_DEVICES"] = ""
        cmd = [PYTHON, "-m", "pytest", "-q", "-p", "no:cacheprovider", *selected]
        started = time.monotonic()
        try:
            proc = subprocess.run(
                cmd,
                cwd=str(tree_dir),
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                timeout=180,
            )
            returncode = int(proc.returncode)
            output = proc.stdout
            timed_out = False
        except subprocess.TimeoutExpired as exc:
            returncode = 124
            output = (exc.stdout or "") + (exc.stderr or "")
            timed_out = True
        wall_s = time.monotonic() - started
        counts = parse_pytest_counts(output)
        passed = returncode == 0 and counts["failed"] == 0 and counts["errors"] == 0 and not timed_out
        results[version] = {
            "version": version,
            "arm": tree_dir.name,
            "tree_path": str(tree_dir.relative_to(REPO)),
            "selected_tests": selected,
            "selector_checks": selector_checks,
            "missing_tests": [],
            "executed": True,
            "command": cmd,
            "returncode": returncode,
            "wall_time_s": round(wall_s, 3),
            "timed_out": timed_out,
            "passed": passed,
            "counts": counts,
            "output_tail": "\n".join(output.strip().splitlines()[-20:]),
        }

    passed_trees = sorted([v for v, r in results.items() if r.get("passed")])
    failed_trees = sorted([v for v in VERSIONS if not results.get(v, {}).get("passed")])
    summary = {
        "round": 90,
        "framing": {
            "prompt_scope": "hyperbolic geometry restricted to next-item ranking",
            "no_formal_training": True,
            "no_full_suite": True,
            "no_parquet_labels_read": True,
            "required_stage4_mcp_call": (
                "mcp__stage4_collect --arm TIGER_2018_motifgraphsid_v29_hyperbolic_rq "
                "--baseline TIGER_2018_motifgraphsid_v3_rq (exit 0)"
            ),
        },
        "versions": VERSIONS,
        "passed_trees": passed_trees,
        "failed_trees": failed_trees,
        "all_passed": len(failed_trees) == 0,
        "total_selected_tests": sum(len(r.get("selected_tests", [])) for r in results.values()),
        "total_passed_counts": sum(max(0, (r.get("counts") or {}).get("passed", 0)) for r in results.values()),
        "stage4_required_call": stage4_bundle_summary(),
    }
    payload = {
        "schema": "motifgraphsid.boundary_test_audit/2",
        "round": 90,
        "summary": summary,
        "trees": results,
    }
    OUT_JSON.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(str(OUT_JSON))
    print("sha256", hashlib.sha256(OUT_JSON.read_bytes()).hexdigest())
    print("passed_trees", passed_trees)
    print("failed_trees", failed_trees)
    for v in VERSIONS:
        r = results[v]
        print(
            f"{v:16s} pass={r.get('passed')} rc={r.get('returncode')} "
            f"wall={r.get('wall_time_s')} counts={r.get('counts')} selected={len(r.get('selected_tests', []))}"
        )
    return 0 if summary["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
