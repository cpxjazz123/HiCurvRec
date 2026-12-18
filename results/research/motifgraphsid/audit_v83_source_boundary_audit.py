#!/usr/bin/env python3
"""v83 diagnostic: source-level next-item-ranking-only boundary and
stop-gradient audit for top in-scope MotifGraphSID candidate trees.

Diagnostic-only; no formal training, no parquet label reads. Inspects candidate
tree sources, their frozen run snapshots, active target-builder scripts, and
candidate-specific tests. Also records the required Stage4 MCP collect summary.
"""
from __future__ import annotations

import ast
import glob
import hashlib
import json
import re
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
REPO = SCRIPT_DIR.parents[2]
STAGE2_ROOT = REPO / "stage2_RQ-VAE"
SNAPSHOT_ROOT = REPO / "results" / "stage2_RQ-VAE"
RESULT_DIR = SCRIPT_DIR
OUT_JSON = RESULT_DIR / "V83_SOURCE_BOUNDARY_AUDIT.json"

VERSIONS = [
    "v3",
    "v38_hyperbolic",
    "v40_hyperbolic",
    "v41_hyperbolic",
    "v44_hyperbolic",
    "v48_hyperbolic",
    "v70_hyperbolic",
]
BASELINE_VERSION = "v3"
CANDIDATE_VERSIONS = [v for v in VERSIONS if v != BASELINE_VERSION]

BOUNDARY_FILES = [
    "distances/__init__.py",
    "distances/distance.py",
    "losses/__init__.py",
    "losses/_pairs.py",
    "losses/codebook.py",
    "losses/commitment.py",
    "losses/quantization.py",
    "losses/reconstruction.py",
    "model/__init__.py",
    "model/layers.py",
    "model/model.py",
    "model/utils.py",
    "config/train_config.json",
    "train_config.py",
]

MECHANISM_TEST_PATTERNS = {
    "v38_hyperbolic": r"reverse_consensus_consistency",
    "v40_hyperbolic": r"logit_mean_reverse_consensus",
    "v41_hyperbolic": r"attention_weighted_reverse_consensus",
    "v44_hyperbolic": r"attention_weighted_view_consensus_prototypes|attention_weighted_reverse_consensus",
    "v48_hyperbolic": r"attention_entropy_radial_prototypes|symmetric_entropy_radial_prototype",
    "v70_hyperbolic": r"hyperbolic_reverse_consensus",
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def read_text(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def call_name(node: ast.AST) -> str:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        base = call_name(node.value)
        return f"{base}.{node.attr}" if base else node.attr
    return ""


class CallCollector(ast.NodeVisitor):
    def __init__(self) -> None:
        self.stack: list[str] = []
        self.calls: list[dict[str, Any]] = []

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        self.stack.append(node.name)
        self.generic_visit(node)
        self.stack.pop()

    visit_AsyncFunctionDef = visit_FunctionDef  # type: ignore[assignment]

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        self.stack.append(node.name)
        self.generic_visit(node)
        self.stack.pop()

    def visit_Call(self, node: ast.Call) -> None:
        self.calls.append({
            "name": call_name(node.func),
            "line": int(node.lineno),
            "enclosing": ".".join(self.stack),
        })
        self.generic_visit(node)


def collect_calls(tree: ast.AST) -> list[dict[str, Any]]:
    collector = CallCollector()
    collector.visit(tree)
    return collector.calls


def module_assignments(tree: ast.Module) -> dict[str, str]:
    out: dict[str, str] = {}
    lines = getattr(tree, "_source_lines", [])
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            name = node.targets[0].id
            if lines and node.lineno and node.end_lineno:
                segment = " ".join(lines[node.lineno - 1:node.end_lineno]).strip()
            else:
                segment = ast.unparse(node) if hasattr(ast, "unparse") else name
            out[name] = segment
    return out


def function_info(path: Path, func_name: str) -> dict[str, Any] | None:
    src = read_text(path)
    lines = src.splitlines()
    tree = ast.parse(src)
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == func_name:
            block = "\n".join(lines[node.lineno - 1:node.end_lineno])
            names = []
            for child in ast.walk(node):
                if isinstance(child, ast.Name):
                    names.append(child.id)
                elif isinstance(child, ast.Attribute):
                    names.append(child.attr)
            hyperbolic_ids = sorted({
                n for n in names
                if re.search(r"hyperbolic|lorentz|expmap|logmap|tangent", n.lower())
            })
            return {
                "lineno": int(node.lineno),
                "end_lineno": int(node.end_lineno),
                "ast_sha256": sha256_text(ast.dump(node, include_attributes=False)),
                "raw_sha256": sha256_text(block),
                "hyperbolic_identifiers": hyperbolic_ids,
            }
    return None


def target_loader_info(path: Path) -> dict[str, Any]:
    src = read_text(path)
    tree = ast.parse(src)
    result: dict[str, Any] = {"classes": []}
    for node in tree.body:
        if not isinstance(node, ast.ClassDef):
            continue
        if not node.name.endswith("Target"):
            continue
        methods = []
        forbidden_calls: list[dict[str, Any]] = []
        for item in node.body:
            if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                calls = collect_calls(item)
                bad = [c for c in calls if re.search(r"expmap|logmap|hyperbolic|canonicalize|tangent", c["name"].lower())]
                forbidden_calls.extend(bad)
                methods.append({
                    "name": item.name,
                    "lineno": int(item.lineno),
                    "end_lineno": int(item.end_lineno),
                    "forbidden_calls": bad,
                    "calls": sorted({c["name"] for c in calls}),
                })
        result["classes"].append({
            "name": node.name,
            "lineno": int(node.lineno),
            "methods": methods,
            "forbidden_transform_calls": forbidden_calls,
        })
    return result


def test_audit(tree_dir: Path, version: str) -> dict[str, Any]:
    tests_dir = tree_dir / "tests"
    files = sorted(tests_dir.glob("test_*.py")) if tests_dir.is_dir() else []
    names: list[dict[str, Any]] = []
    for path in files:
        parsed = ast.parse(read_text(path))
        for node in ast.walk(parsed):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name.startswith("test_"):
                names.append({"name": node.name, "file": path.name, "lineno": int(node.lineno)})
    name_set = {item["name"] for item in names}
    required = {
        "structure_readout_gradient": "test_structure_distillation_loss_reaches_readout_and_encoder",
        "ste_quantized_backward": "test_cumulative_quantized_forward_value_and_ste_backward",
        "huber_formula": "test_huber_formula_matches_reference",
        "structure_disabled_empty": "test_structure_loss_is_disabled_with_zero_weight_and_empty_mask",
        "stop_gradient_prototype_detach": "test_stop_gradient_prototype_hyperbolic_logits_detaches_prototypes_and_backprops_anchor",
    }
    required_present = {key: expected in name_set for key, expected in required.items()}
    stop_grad_tests = sorted([
        item["name"] for item in names
        if re.search(r"stop_gradient|detach", item["name"].lower())
    ])
    gradient_tests = sorted([
        item["name"] for item in names
        if re.search(r"gradient|backprop|backward|reaches_readout|training_reduces_loss", item["name"].lower())
    ])
    pattern = MECHANISM_TEST_PATTERNS.get(version)
    mechanism_tests = sorted([
        item["name"] for item in names
        if pattern and re.search(pattern, item["name"].lower())
    ])
    wiring_tests = sorted([
        item["name"] for item in names
        if item["file"] == "test_trainer_wiring.py"
    ])
    return {
        "test_files": [p.name for p in files],
        "test_count": len(names),
        "required_boundary_tests_present": required_present,
        "required_missing": [k for k, v in required_present.items() if not v],
        "stop_gradient_or_detach_tests": stop_grad_tests,
        "gradient_or_backprop_tests_count": len(gradient_tests),
        "gradient_or_backprop_tests_sample": gradient_tests[:12],
        "mechanism_specific_tests": mechanism_tests,
        "wiring_tests": wiring_tests,
        "mechanism_specific_pattern": pattern,
    }


def snapshot_compare(tree_dir: Path, version: str) -> dict[str, Any]:
    result_path = RESULT_DIR / f"STAGE3_RESULT_{version}.json"
    result = json.loads(read_text(result_path))
    sp = result.get("stage2_provenance") or {}
    run_id = sp.get("run_id")
    arm = result.get("arm")
    if not run_id or not arm:
        return {"checked": False, "reason": "missing run_id/arm"}
    snap_src = SNAPSHOT_ROOT / "_runs" / run_id / arm / "src"
    if not snap_src.is_dir():
        return {"checked": False, "reason": "missing snapshot src", "snapshot": str(snap_src.relative_to(REPO))}
    mismatches = []
    compared = 0
    for path in sorted(tree_dir.rglob("*")):
        if not path.is_file() or "__pycache__" in path.parts or ".pytest_cache" in path.parts:
            continue
        rel = path.relative_to(tree_dir)
        snap_path = snap_src / rel
        if not snap_path.is_file():
            mismatches.append({"file": str(rel), "problem": "missing in snapshot"})
            continue
        compared += 1
        if sha256_file(path) != sha256_file(snap_path):
            mismatches.append({"file": str(rel), "problem": "sha mismatch"})
    return {
        "checked": True,
        "run_id": run_id,
        "snapshot_src": str(snap_src.relative_to(REPO)),
        "files_compared": compared,
        "mismatches": mismatches,
        "all_match": not mismatches,
    }


def builder_audit(version: str) -> dict[str, Any]:
    path = RESULT_DIR / f"build_target_{version}.py"
    if not path.is_file():
        return {"exists": False, "path": str(path.relative_to(REPO))}
    src = read_text(path)
    tree = ast.parse(src)
    lines = src.splitlines()
    calls = collect_calls(tree)
    training_calls = [
        c for c in calls
        if "train" in c["name"].lower() and "fusion" in c["name"].lower()
    ]
    transform_calls = [
        c for c in calls
        if re.search(r"expmap|logmap|canonicalize|tangent|hyperbolic_distance", c["name"].lower())
    ]
    coords_assignments = []
    for idx, line in enumerate(lines, start=1):
        m = re.match(r"^\s*coords\s*=\s*(.+)$", line)
        if m:
            coords_assignments.append({"line": idx, "source": line.strip()})
    forbidden_export_tokens = sorted(set(re.findall(
        r"\b(?:expmap0|logmap0|torch\.exp|np\.exp|torch\.tanh|np\.tanh|np\.arctanh|torch\.atanh)\b",
        src,
    )))
    return {
        "exists": True,
        "path": str(path.relative_to(REPO)),
        "sha256": sha256_file(path),
        "training_calls": training_calls,
        "transform_calls": transform_calls,
        "forbidden_export_tokens": forbidden_export_tokens,
        "coords_assignments": coords_assignments,
        "has_fused_detach_export": any("fused.detach().cpu().numpy()" in row["source"] for row in coords_assignments),
        "has_unit_norm_validation": bool(re.search(r"allclose\(valid_norms,\s*1\.0", src)),
        "has_savez": any(c["name"].endswith("savez") for c in calls),
        "savez_lines": [c["line"] for c in calls if c["name"].endswith("savez")],
    }


def tree_audit(version: str, baseline: dict[str, Any] | None) -> tuple[dict[str, Any], dict[str, Any]]:
    tree_dir = STAGE2_ROOT / f"TIGER_2018_motifgraphsid_{version}_rq"
    arm = tree_dir.name
    result_path = RESULT_DIR / f"STAGE3_RESULT_{version}.json"
    result = json.loads(read_text(result_path))
    sr = result.get("stage3_run") or {}
    sp = result.get("stage2_provenance") or {}

    file_hashes: dict[str, str] = {}
    for path in sorted(tree_dir.rglob("*")):
        if path.is_file() and "__pycache__" not in path.parts and ".pytest_cache" not in path.parts:
            file_hashes[str(path.relative_to(tree_dir))] = sha256_file(path)

    boundary = {}
    for rel in BOUNDARY_FILES:
        path = tree_dir / rel
        boundary[rel] = {
            "exists": path.is_file(),
            "sha256": sha256_file(path) if path.is_file() else None,
            "equal_to_v3": bool(baseline and path.is_file() and sha256_file(path) == baseline["boundary_hashes"].get(rel)),
        }

    motif_path = tree_dir / "motifgraphsid.py"
    motif_src = read_text(motif_path)
    motif_tree = ast.parse(motif_src)
    motif_calls = collect_calls(motif_tree)
    structure_loss = function_info(motif_path, "structure_distillation_loss")
    target_digest_info = function_info(motif_path, "compute_target_digest")
    target_loader = target_loader_info(motif_path)
    all_funcs = [
        node for node in motif_tree.body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
    ]
    hyperbolic_named_functions = [
        {"name": node.name, "lineno": int(node.lineno)}
        for node in all_funcs
        if re.search(r"hyperbolic|lorentz|expmap|logmap", node.name.lower())
    ]
    target_loader_forbidden = [
        {"class": cls["name"], "calls": cls["forbidden_transform_calls"]}
        for cls in target_loader["classes"]
        if cls["forbidden_transform_calls"]
    ]
    # Call sites of hyperbolic distance inside motifgraphsid.py, grouped by enclosing qualified name.
    hyper_distance_sites = [
        {"call": c["name"], "line": c["line"], "enclosing": c["enclosing"]}
        for c in motif_calls
        if re.search(r"hyperbolic_distance|expmap0|logmap0", c["name"].lower())
    ]
    forbidden_readout_sites = [
        s for s in hyper_distance_sites
        if re.search(r"structure_distillation_loss|compute_target_digest|Target\.|Target$|tensors|build_readout", s["enclosing"])
    ]

    trainer_path = tree_dir / "train_rqvae.py"
    trainer_src = read_text(trainer_path)
    trainer_tree = ast.parse(trainer_src)
    trainer_tree._source_lines = trainer_src.splitlines()  # type: ignore[attr-defined]
    assignments = module_assignments(trainer_tree)
    trainer_calls = collect_calls(trainer_tree)
    trainer_hyperbolic_calls = [
        c for c in trainer_calls
        if re.search(r"hyperbolic|lorentz|expmap|logmap", c["name"].lower())
        and not c["name"].endswith("HyperbolicTarget")
    ]
    structure_calls = [
        c for c in trainer_calls if c["name"].split(".")[-1] == "structure_distillation_loss"
    ]
    trainer_constant_names = [
        "EPOCHS", "BATCH_SIZE_PER_RANK", "SEED", "SK_EPSILON", "SK_ITERS",
        "STRUCTURE_ENABLED", "STRUCTURE_WEIGHT", "STRUCTURE_HUBER_DELTA",
    ]
    trainer_constants = {name: assignments.get(name) for name in trainer_constant_names}

    distance_path = tree_dir / "distances" / "distance.py"
    distance_src = read_text(distance_path)
    distance_tree = ast.parse(distance_src)
    distance_tree._source_lines = distance_src.splitlines()  # type: ignore[attr-defined]
    distance_assignments = module_assignments(distance_tree)
    distance_name = distance_assignments.get("NAME")
    if distance_name:
        m = re.search(r"['\"]([^'\"]+)['\"]", distance_name)
        distance_name = m.group(1) if m else distance_name

    builder = builder_audit(version)
    tests = test_audit(tree_dir, version)
    snap = snapshot_compare(tree_dir, version)

    rec = {
        "version": version,
        "arm": arm,
        "tree_path": str(tree_dir.relative_to(REPO)),
        "tree_file_hashes": file_hashes,
        "boundary_files": boundary,
        "motifgraphsid": {
            "sha256": sha256_file(motif_path),
            "structure_distillation_loss": structure_loss,
            "compute_target_digest": target_digest_info,
            "target_loader": target_loader,
            "target_loader_forbidden_calls": target_loader_forbidden,
            "hyperbolic_named_functions_count": len(hyperbolic_named_functions),
            "hyperbolic_named_functions": hyperbolic_named_functions,
            "hyperbolic_distance_call_sites_count": len(hyper_distance_sites),
            "hyperbolic_distance_call_enclosing_unique": sorted({s["enclosing"] for s in hyper_distance_sites if s["enclosing"]}),
            "forbidden_readout_boundary_sites": forbidden_readout_sites,
        },
        "train_rqvae": {
            "sha256": sha256_file(trainer_path),
            "distance_assignment": assignments.get("DISTANCE"),
            "distance_assignment_has_hyperbolic": bool(re.search(
                r"hyperbolic|lorentz", assignments.get("DISTANCE", "") or "", re.IGNORECASE
            )),
            "constants": trainer_constants,
            "hyperbolic_calls_excluding_target_loader": trainer_hyperbolic_calls,
            "structure_distillation_loss_call_sites": structure_calls,
            "structure_distillation_loss_call_count": len(structure_calls),
        },
        "distance": {
            "sha256": sha256_file(distance_path),
            "name": distance_name,
            "hyperbolic_tokens": sorted(set(re.findall(
                r"hyperbolic|lorentz", distance_src, re.IGNORECASE
            ))),
        },
        "target_builder": builder,
        "tests": tests,
        "run_snapshot": snap,
        "stage3_summary": {
            "R@10": (sr.get("metrics") or {}).get("test_R@10"),
            "R@5": (sr.get("metrics") or {}).get("test_R@5"),
            "NDCG@10": (sr.get("metrics") or {}).get("test_NDCG@10"),
            "full_hits": (sr.get("layer_hits") or {}).get("full"),
            "run_id": sp.get("run_id"),
        },
    }
    baseline_out = {"boundary_hashes": {k: v["sha256"] for k, v in boundary.items()}}
    return rec, baseline_out


def stage4_required_summary() -> dict[str, Any]:
    bundle_paths = sorted(glob.glob(str(
        RESULT_DIR / "stage4" / "TIGER_2018_motifgraphsid_v41_hyperbolic_rq" /
        "TIGER_2018_motifgraphsid_v3_rq" / "*" / "collect.json"
    )))
    if not bundle_paths:
        return {"found": False}
    path = Path(bundle_paths[-1])
    data = json.loads(read_text(path))
    vp = data.get("validation_paired") or {}
    levels = vp.get("levels") or {}
    sl = data.get("sid_layers") or {}
    tg = data.get("target_geometry") or {}
    return {
        "found": True,
        "bundle_path": str(path.relative_to(REPO)),
        "bundle_sha256": sha256_file(path),
        "arm": data.get("arm"),
        "baseline": data.get("baseline"),
        "validation_paired": {
            "n": vp.get("n_validation_rows"),
            "levels": {
                k: {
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
    trees: dict[str, Any] = {}
    baseline_info: dict[str, Any] | None = None
    for version in VERSIONS:
        rec, baseline_out = tree_audit(version, baseline_info)
        trees[version] = rec
        if version == BASELINE_VERSION:
            baseline_info = baseline_out

    # Compare candidate trees to baseline constants/functions after baseline audit.
    violations: list[dict[str, Any]] = []
    for version in CANDIDATE_VERSIONS:
        rec = trees[version]
        base = trees[BASELINE_VERSION]
        if not all(v["equal_to_v3"] for v in rec["boundary_files"].values()):
            violations.append({"version": version, "type": "boundary_file_differs_from_v3"})
        sl = rec["motifgraphsid"]["structure_distillation_loss"]
        bsl = base["motifgraphsid"]["structure_distillation_loss"]
        if not sl or not bsl or sl["ast_sha256"] != bsl["ast_sha256"]:
            violations.append({"version": version, "type": "structure_loss_not_identical_to_v3"})
        if sl and sl["hyperbolic_identifiers"]:
            violations.append({"version": version, "type": "structure_loss_has_hyperbolic_identifiers", "ids": sl["hyperbolic_identifiers"]})
        if rec["distance"]["name"] != "euclidean" or rec["distance"]["hyperbolic_tokens"]:
            violations.append({"version": version, "type": "distance_not_euclidean"})
        if rec["train_rqvae"]["distance_assignment_has_hyperbolic"]:
            violations.append({"version": version, "type": "trainer_distance_has_hyperbolic"})
        if rec["train_rqvae"]["constants"] != base["train_rqvae"]["constants"]:
            violations.append({"version": version, "type": "trainer_constants_differ_from_v3"})
        if rec["train_rqvae"]["hyperbolic_calls_excluding_target_loader"]:
            violations.append({"version": version, "type": "trainer_hyperbolic_calls_present", "calls": rec["train_rqvae"]["hyperbolic_calls_excluding_target_loader"]})
        if rec["motifgraphsid"]["forbidden_readout_boundary_sites"]:
            violations.append({"version": version, "type": "hyperbolic_call_in_readout_or_target_loader"})
        if rec["motifgraphsid"]["target_loader_forbidden_calls"]:
            violations.append({"version": version, "type": "target_loader_hyperbolic_transform_calls"})
        tb = rec["target_builder"]
        if not tb.get("exists"):
            violations.append({"version": version, "type": "target_builder_missing"})
        else:
            if not tb["training_calls"]:
                violations.append({"version": version, "type": "builder_training_call_missing"})
            if tb["transform_calls"] or tb["forbidden_export_tokens"]:
                violations.append({
                    "version": version,
                    "type": "builder_export_transform_tokens",
                    "transform_calls": tb["transform_calls"],
                    "tokens": tb["forbidden_export_tokens"],
                })
            if not tb["has_fused_detach_export"] or not tb["has_unit_norm_validation"] or not tb["has_savez"]:
                violations.append({"version": version, "type": "builder_export_raw_unit_coords_check_failed"})
        if rec["tests"]["required_missing"]:
            violations.append({"version": version, "type": "required_boundary_test_missing", "missing": rec["tests"]["required_missing"]})
        if not rec["tests"]["stop_gradient_or_detach_tests"]:
            violations.append({"version": version, "type": "stop_gradient_test_missing"})
        if not rec["tests"]["mechanism_specific_tests"]:
            violations.append({"version": version, "type": "mechanism_specific_test_missing"})
        snap = rec["run_snapshot"]
        if snap.get("checked") and not snap.get("all_match"):
            violations.append({"version": version, "type": "run_snapshot_mismatch", "mismatches": snap.get("mismatches")})
        if not snap.get("checked"):
            violations.append({"version": version, "type": "run_snapshot_not_checked", "reason": snap.get("reason")})

    summary = {
        "round": 87,
        "framing": {
            "prompt_scope": "hyperbolic geometry restricted to next-item ranking",
            "no_formal_training": True,
            "no_parquet_labels_read": True,
            "required_stage4_mcp_call": (
                "mcp__stage4_collect --arm TIGER_2018_motifgraphsid_v41_hyperbolic_rq "
                "--baseline TIGER_2018_motifgraphsid_v3_rq (exit 0)"
            ),
        },
        "versions_audited": VERSIONS,
        "candidate_versions": CANDIDATE_VERSIONS,
        "violations_count": len(violations),
        "violations": violations,
        "all_candidates_boundary_clean": len(violations) == 0,
        "boundary_files": BOUNDARY_FILES,
        "stage4_required_call": stage4_required_summary(),
        "candidate_trees": {
            v: {
                "arm": trees[v]["arm"],
                "stage3": trees[v]["stage3_summary"],
                "boundary_files_all_equal_v3": (
                    all(x["equal_to_v3"] for x in trees[v]["boundary_files"].values())
                    if v != BASELINE_VERSION else True
                ),
                "structure_loss_ast_sha": (
                    (trees[v]["motifgraphsid"]["structure_distillation_loss"] or {}).get("ast_sha256")
                ),
                "structure_loss_hyperbolic_ids": (
                    (trees[v]["motifgraphsid"]["structure_distillation_loss"] or {}).get("hyperbolic_identifiers")
                ),
                "target_loader_forbidden_calls": trees[v]["motifgraphsid"]["target_loader_forbidden_calls"],
                "hyperbolic_distance_call_enclosing_unique": trees[v]["motifgraphsid"]["hyperbolic_distance_call_enclosing_unique"],
                "trainer_distance_assignment": trees[v]["train_rqvae"]["distance_assignment"],
                "trainer_constants": trees[v]["train_rqvae"]["constants"],
                "trainer_structure_loss_call_lines": [
                    c["line"] for c in trees[v]["train_rqvae"]["structure_distillation_loss_call_sites"]
                ],
                "trainer_hyperbolic_calls_excluding_target_loader": trees[v]["train_rqvae"]["hyperbolic_calls_excluding_target_loader"],
                "distance_name": trees[v]["distance"]["name"],
                "target_builder": {
                    "path": trees[v]["target_builder"].get("path"),
                    "sha256": trees[v]["target_builder"].get("sha256"),
                    "training_calls": trees[v]["target_builder"].get("training_calls"),
                    "transform_calls": trees[v]["target_builder"].get("transform_calls"),
                    "coords_assignments": trees[v]["target_builder"].get("coords_assignments"),
                    "has_fused_detach_export": trees[v]["target_builder"].get("has_fused_detach_export"),
                    "has_unit_norm_validation": trees[v]["target_builder"].get("has_unit_norm_validation"),
                    "savez_lines": trees[v]["target_builder"].get("savez_lines"),
                },
                "tests": trees[v]["tests"],
                "run_snapshot": trees[v]["run_snapshot"],
            }
            for v in VERSIONS
        },
    }

    payload = {
        "schema": "motifgraphsid.source_boundary_audit/1",
        "round": 87,
        "summary": summary,
        "trees": trees,
    }
    OUT_JSON.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(str(OUT_JSON))
    print("sha256", sha256_file(OUT_JSON))
    print("versions", len(VERSIONS), "violations", len(violations), "clean", len(violations) == 0)
    if violations:
        print("violations", json.dumps(violations, ensure_ascii=False)[:2000])
    for v in VERSIONS:
        c = summary["candidate_trees"][v]
        print(
            f"{v:16s} boundary={c['boundary_files_all_equal_v3']} "
            f"dist={c['distance_name']} readout_calls={c['trainer_structure_loss_call_lines']} "
            f"target_loader_forbidden={c['target_loader_forbidden_calls']} "
            f"builder_transform={c['target_builder']['transform_calls']} "
            f"tests={c['tests']['test_count']} stopgrad={len(c['tests']['stop_gradient_or_detach_tests'])} "
            f"mech_tests={len(c['tests']['mechanism_specific_tests'])} snapshot={c['run_snapshot'].get('all_match')}"
        )
    s4 = summary["stage4_required_call"]
    if s4.get("found"):
        print("stage4_bundle_sha", s4["bundle_sha256"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
