#!/usr/bin/env python3
"""v85 diagnostic: focused boundary-test execution audit for top strict-clean
in-scope MotifGraphSID candidate trees and v3 baseline reference.

Runs only selected readout/STE/Huber/switch and stop-gradient/detach boundary
tests in each tree (no formal training, no full benchmark/suite, no parquet
labels). Records pass/fail and wall time per tree.
"""
from __future__ import annotations

import ast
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
OUT_JSON = RESULT_DIR / "V85_BOUNDARY_TEST_AUDIT.json"
PYTHON = "/home/wlia0047/ar57_scratch/wenyu/genrec_env_v2/bin/python3.9"

sys.path.insert(0, str(SCRIPT_DIR))
from audit_v83_source_boundary_audit import (  # noqa: E402
    stage4_required_summary,
)

VERSIONS = [
    "v3",
    "v38_hyperbolic",
    "v40_hyperbolic",
    "v41_hyperbolic",
    "v44_hyperbolic",
    "v48_hyperbolic",
    "v70_hyperbolic",
]
CANDIDATE_VERSIONS = [v for v in VERSIONS if v != "v3"]

COMMON_READOUT_TESTS = [
    "tests/test_motifgraphsid_grad.py::test_structure_distillation_loss_reaches_readout_and_encoder",
    "tests/test_motifgraphsid_grad.py::test_cumulative_quantized_forward_value_and_ste_backward",
    "tests/test_motifgraphsid_grad.py::test_structure_loss_is_disabled_with_zero_weight_and_empty_mask",
    "tests/test_motifgraphsid_grad.py::test_huber_formula_matches_reference",
]
COMMON_WIRING_TESTS = [
    "tests/test_trainer_wiring.py::test_fixed_structure_weight_and_switch_gate",
]
STOPGRAD_COMMON_TEST = (
    "tests/test_motifgraphsid_grad.py::"
    "test_stop_gradient_prototype_hyperbolic_logits_detaches_prototypes_and_backprops_anchor"
)
MECHANISM_TESTS = {
    "v38_hyperbolic": [
        "tests/test_motifgraphsid_grad.py::"
        "test_reverse_consensus_consistency_detaches_views_and_table_and_trains_fused_anchor_rows",
    ],
    "v40_hyperbolic": [
        "tests/test_motifgraphsid_grad.py::"
        "test_reverse_consensus_consistency_detaches_views_and_table_and_trains_fused_anchor_rows",
        "tests/test_motifgraphsid_grad.py::"
        "test_logit_mean_reverse_consensus_uses_mean_view_logits_teacher",
    ],
    "v41_hyperbolic": [
        "tests/test_motifgraphsid_grad.py::"
        "test_attention_weighted_reverse_consensus_detaches_views_attention_and_table",
    ],
    "v44_hyperbolic": [
        "tests/test_motifgraphsid_grad.py::"
        "test_attention_weighted_view_consensus_prototypes_and_stop_gradient_logits",
    ],
    "v48_hyperbolic": [
        "tests/test_motifgraphsid_grad.py::"
        "test_symmetric_entropy_radial_prototype_hyperbolic_logits_uses_anchor_and_prototype_radii_and_detaches",
    ],
    "v70_hyperbolic": [
        "tests/test_motifgraphsid_grad.py::"
        "test_hyperbolic_reverse_consensus_loss_formula_masking_and_detachment",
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
    # Look at the last pytest summary segment, e.g. "6 passed in 2.34s".
    tail = "\n".join(output.strip().splitlines()[-8:])
    for key in ("passed", "failed", "errors", "skipped"):
        patterns = [key] if key != "errors" else ["errors", "error"]
        total = 0
        for pat in patterns:
            for match in re.finditer(r"(\d+)\s+" + pat + r"\b", tail):
                total = max(total, int(match.group(1)))
        counts[key] = total
    return counts


def main() -> int:
    results: dict[str, Any] = {}
    for version in VERSIONS:
        tree_dir = STAGE2_ROOT / f"TIGER_2018_motifgraphsid_{version}_rq"
        if version == "v3":
            selected = list(COMMON_READOUT_TESTS) + list(COMMON_WIRING_TESTS)
        else:
            selected = (
                list(COMMON_READOUT_TESTS)
                + list(COMMON_WIRING_TESTS)
                + [STOPGRAD_COMMON_TEST]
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
        "round": 89,
        "framing": {
            "prompt_scope": "hyperbolic geometry restricted to next-item ranking",
            "no_formal_training": True,
            "no_full_suite": True,
            "no_parquet_labels_read": True,
            "required_stage4_mcp_call": (
                "mcp__stage4_collect --arm TIGER_2018_motifgraphsid_v41_hyperbolic_rq "
                "--baseline TIGER_2018_motifgraphsid_v3_rq (exit 0)"
            ),
        },
        "versions": VERSIONS,
        "candidate_versions": CANDIDATE_VERSIONS,
        "passed_trees": passed_trees,
        "failed_trees": failed_trees,
        "all_passed": len(failed_trees) == 0,
        "total_selected_tests": sum(len(r.get("selected_tests", [])) for r in results.values()),
        "total_passed_counts": sum(max(0, (r.get("counts") or {}).get("passed", 0)) for r in results.values()),
        "stage4_required_call": stage4_required_summary(),
    }
    payload = {
        "schema": "motifgraphsid.boundary_test_audit/1",
        "round": 89,
        "summary": summary,
        "trees": results,
    }
    OUT_JSON.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(str(OUT_JSON))
    import hashlib
    print("sha256", hashlib.sha256(OUT_JSON.read_bytes()).hexdigest())
    print("passed_trees", passed_trees)
    print("failed_trees", failed_trees)
    for v in VERSIONS:
        r = results[v]
        print(
            f"{v:16s} pass={r.get('passed')} rc={r.get('returncode')} "
            f"wall={r.get('wall_time_s')} counts={r.get('counts')} "
            f"selected={len(r.get('selected_tests', []))}"
        )
    return 0 if summary["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
