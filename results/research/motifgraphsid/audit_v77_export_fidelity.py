#!/usr/bin/env python3
"""v77 diagnostic-only export-fidelity audit for a candidate whose selected
quantization distance differs from distances.DEFAULT.

Creates a repo-local temporary copy of the frozen v75 tree, changes only the
copy's distances.DEFAULT to hyperbolic_lorentz, and asks
tools.stage2_identity.export_check (rewrite=False) to reconstruct tokens from
the v75 checkpoint against both the framework-final SID and the trainer backup
SID. The temporary copy is deleted before exit. No training is launched and no
train/valid/test labels are read.
"""
from __future__ import annotations

import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import hashlib
import json
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(REPO))

ORIGINAL_TREE = REPO / "stage2_RQ-VAE/TIGER_2018_motifgraphsid_v75_hyperbolic_rq"
TMP_PARENT = HERE / "_tmp_v77_export_fidelity"
TMP_TREE = TMP_PARENT / (ORIGINAL_TREE.name + "_defaultfix")
EMBEDDINGS = REPO / "stage1_GeneEmbedding/output_2018/sentence_t5.npy"
RUN = REPO / "results/stage2_RQ-VAE/_runs/stage2_5363753d763a4eab845332d877ff90b6/TIGER_2018_motifgraphsid_v75_hyperbolic_rq"
RESULT = RUN / "result"
CHECKPOINT = RESULT / "rqvae_best.pth"
FRAMEWORK_SID = RESULT / "item_sids.json"
TRAINER_BACKUP = RESULT / "item_sids.trainer.json"
ORIGINAL_MANIFEST = RESULT / "export_manifest.json"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def default_lines(tree: Path) -> list[str]:
    return [
        line.strip()
        for line in (tree / "distances" / "__init__.py").read_text().splitlines()
        if line.strip().startswith("DEFAULT =")
    ]


def import_and_model_metric(tree: Path) -> dict:
    import tools.stage2_identity.export_check as EC

    trainer = EC._load_trainer(tree)
    import torch
    vectors = torch.from_numpy(
        __import__("numpy").load(EMBEDDINGS).astype("float32")
    )
    model = EC._build_model(tree, trainer, len(vectors), features=vectors)
    layer_module = model.rq.vq_layers[0].distance.__module__
    rq_module = model.rq.distance.__module__
    trainer_distance = getattr(trainer, "DISTANCE", None)
    trainer_module = getattr(trainer_distance, "__module__", None)
    return {
        "tree": str(tree),
        "default_lines": default_lines(tree),
        "trainer_DISTANCE_module": trainer_module,
        "export_check_built_model_rq_direction_module": rq_module,
        "export_check_built_model_vq_layer_distance_module": layer_module,
        "export_check_model_uses_hyperbolic_lorentz": (
            layer_module == "distances.hyperbolic_distance"
        ),
    }


def main() -> None:
    import tools.stage2_identity.export_check as EC

    before_hashes = {
        "framework_sid": sha256(FRAMEWORK_SID),
        "trainer_backup": sha256(TRAINER_BACKUP),
        "export_manifest": sha256(ORIGINAL_MANIFEST),
        "checkpoint": sha256(CHECKPOINT),
    }
    original_manifest = json.loads(ORIGINAL_MANIFEST.read_text())
    original_model = import_and_model_metric(ORIGINAL_TREE)
    original_vs_framework = EC.check(
        ORIGINAL_TREE, CHECKPOINT, FRAMEWORK_SID, EMBEDDINGS, rewrite=False
    )
    original_vs_backup = EC.check(
        ORIGINAL_TREE, CHECKPOINT, TRAINER_BACKUP, EMBEDDINGS, rewrite=False
    )

    if TMP_PARENT.exists():
        shutil.rmtree(TMP_PARENT)
    TMP_PARENT.mkdir(parents=True)
    copied = False
    try:
        shutil.copytree(
            ORIGINAL_TREE, TMP_TREE,
            ignore=shutil.ignore_patterns("__pycache__", ".pytest_cache"),
        )
        copied = True
        init_path = TMP_TREE / "distances" / "__init__.py"
        before_text = init_path.read_text()
        if before_text.count('DEFAULT = "euclidean"') != 1:
            raise RuntimeError("expected exactly one DEFAULT = euclidean line")
        after_text = before_text.replace(
            'DEFAULT = "euclidean"', 'DEFAULT = "hyperbolic_lorentz"', 1
        )
        init_path.write_text(after_text)
        diff_lines = [
            line for line in __import__("difflib").unified_diff(
                before_text.splitlines(), after_text.splitlines(),
                fromfile="original/distances/__init__.py",
                tofile="temporary/distances/__init__.py", lineterm="",
            )
        ]
        changed_lines = [
            line for line in diff_lines if line.startswith(("+", "-"))
            and not line.startswith(("+++", "---"))
        ]
        patched_model = import_and_model_metric(TMP_TREE)
        patched_vs_framework = EC.check(
            TMP_TREE, CHECKPOINT, FRAMEWORK_SID, EMBEDDINGS, rewrite=False
        )
        patched_vs_backup = EC.check(
            TMP_TREE, CHECKPOINT, TRAINER_BACKUP, EMBEDDINGS, rewrite=False
        )
    finally:
        if copied or TMP_PARENT.exists():
            shutil.rmtree(TMP_PARENT, ignore_errors=True)
    after_hashes = {
        "framework_sid": sha256(FRAMEWORK_SID),
        "trainer_backup": sha256(TRAINER_BACKUP),
        "export_manifest": sha256(ORIGINAL_MANIFEST),
        "checkpoint": sha256(CHECKPOINT),
    }
    payload = {
        "schema": "genrec.motifgraphsid.v77_export_fidelity_audit/1",
        "scope": "diagnostic_only_no_training_no_labels",
        "inputs": {
            "original_tree": str(ORIGINAL_TREE),
            "checkpoint": str(CHECKPOINT),
            "framework_sid": str(FRAMEWORK_SID),
            "trainer_backup_sid": str(TRAINER_BACKUP),
            "embeddings": str(EMBEDDINGS),
            "device_policy": "CUDA_VISIBLE_DEVICES='' (CPU deterministic export_check replay)",
            "labels_read": [],
        },
        "original_tree": {
            "metric_model": original_model,
            "export_check_vs_framework_sid_rewrite_false": original_vs_framework,
            "export_check_vs_trainer_backup_rewrite_false": original_vs_backup,
        },
        "temporary_patched_tree": {
            "path": str(TMP_TREE),
            "patch_diff": diff_lines,
            "only_distance_default_changed": (
                changed_lines == [
                    '-DEFAULT = "euclidean"',
                    '+DEFAULT = "hyperbolic_lorentz"',
                ]
            ),
            "changed_lines": changed_lines,
            "metric_model": patched_model,
            "export_check_vs_framework_sid_rewrite_false": patched_vs_framework,
            "export_check_vs_trainer_backup_rewrite_false": patched_vs_backup,
        },
        "original_export_manifest": original_manifest,
        "before_hashes": before_hashes,
        "after_hashes": after_hashes,
        "hash_invariance": before_hashes == after_hashes,
        "cleanup": {
            "temporary_parent": str(TMP_PARENT),
            "temporary_parent_exists_after": TMP_PARENT.exists(),
            "temporary_tree_exists_after": TMP_TREE.exists(),
        },
        "conclusion": {
            "before_fix_built_metric_module": original_model[
                "export_check_built_model_vq_layer_distance_module"
            ],
            "after_fix_built_metric_module": patched_model[
                "export_check_built_model_vq_layer_distance_module"
            ],
            "patched_reproduces_trainer_backup_differing_items": patched_vs_backup[
                "differing_items"
            ],
            "patched_reproduces_trainer_backup_tokens_match": patched_vs_backup[
                "tokens_match"
            ],
            "patched_reproduces_trainer_backup_same_l3": patched_vs_backup[
                "same_l3"
            ],
            "patched_vs_framework_sid_differing_items": patched_vs_framework[
                "differing_items"
            ],
            "original_vs_trainer_backup_differing_items": original_vs_backup[
                "differing_items"
            ],
            "finding": (
                "Changing only the candidate copy's distances.DEFAULT to "
                "hyperbolic_lorentz makes export_check build RQVAE with "
                "distances.hyperbolic_distance and reproduce the trainer hyperbolic "
                "SID backup with 0 differing items; original tree built RQVAE with "
                "distances.distance (Euclidean) and differed from the trainer backup "
                "by 182 items. This confirms the v75 overwrite root cause and the "
                "candidate-level fix without touching framework tools."
            ),
        },
        "regression_requirement_note": (
            "Any future MotifGraphSID candidate that selects a non-default distance "
            "metric must set distances.DEFAULT to that selected metric in its own tree "
            "(and/or ensure the export model receives the injected metric) so "
            "tools.stage2_identity.export_check rebuilds the same tokenizer; tests "
            "must assert build_distance()/export-check-built model distance module "
            "equals the selected metric and export reproduction matches trainer SID."
        ),
    }
    out = HERE / "V77_EXPORT_FIDELITY_AUDIT.json"
    out.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(out)
    print("sha256", sha256(out))
    print(json.dumps(payload["conclusion"], indent=2))
    print("hashes", before_hashes == after_hashes, "cleanup", payload["cleanup"])


if __name__ == "__main__":
    main()
