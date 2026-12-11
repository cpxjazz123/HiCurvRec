"""Rebind a completed top-level Stage2 result into an immutable run workspace.

The historical direct-launcher runs wrote a checkpoint without the immutable
``run_id``/``source_tree``/``provenance`` payload.  This utility does not
retrain, re-export the SID, or change weights: it copies the executed source into
an `_runs` workspace, writes a copy of the same state dict with an explicit
provenance payload, rebuilds the export manifest against that copy, and creates
the binding through the same archive audit used by formal runs.

Usage:
    python -m tools.stage2_runtime.rebind_top_level_run TIGER_2018_graphfrag_rq \
        --generation Dec-02-2026_18-06-32
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

import torch  # noqa: E402

from tools.stage2_runtime import run_workspace  # noqa: E402
from tools.stage2_runtime.archive_audit import (  # noqa: E402
    imported_repo_sources, sha256, source_hashes,
)
from tools.stage2_runtime.archive_audit import create_binding, validate_binding  # noqa: E402


def _test_final(result3: Path, generation: str) -> Path:
    candidates = sorted(result3.glob("logs/*/*/test_final.json"))
    if generation:
        candidates = [path for path in candidates if generation in str(path)]
    if len(candidates) != 1:
        raise SystemExit("expected one Stage3 test_final, found " + repr([str(p) for p in candidates]))
    return candidates[0]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("arm")
    parser.add_argument("--generation", default="")
    args = parser.parse_args()
    arm = args.arm
    tree = REPO / "stage2_RQ-VAE" / arm
    old_result = REPO / "results" / "stage2_RQ-VAE" / arm
    if not tree.is_dir() or not old_result.is_dir():
        raise SystemExit("missing candidate/result: " + str(tree) + " " + str(old_result))
    old_sid = old_result / "item_sids.json"
    old_checkpoint = old_result / "rqvae_best.pth"
    old_export = old_result / "export_manifest.json"
    for path in (old_sid, old_checkpoint, old_export):
        if not path.is_file():
            raise SystemExit("missing necessary input: " + str(path))
    sid_sha = sha256(old_sid)
    run_id = "stage2_rebind_" + sid_sha[:12]
    base = run_workspace._paths(REPO, run_id, arm)
    if Path(base["workspace"]).exists():
        run_id = run_id + "_2"
    run = run_workspace.freeze_run(REPO, tree, run_id, arm)
    source = Path(run["source"])
    result = Path(run["result"])
    for name in ("sids_for_hgrec.npy", "frag_head.pth", "frag_head.json",
                 "graphcoord_head.pth", "graphcoord_head.json",
                 "graphcoord_summary.json"):
        source_file = old_result / name
        if source_file.is_file():
            shutil.copy2(source_file, result / name)
    shutil.copy2(old_sid, result / "item_sids.json")
    payload = torch.load(old_checkpoint, map_location="cpu", weights_only=False)
    if not isinstance(payload, dict):
        raise SystemExit("checkpoint payload is not a mapping")
    payload["run_id"] = run_id
    payload["source_tree"] = str(source)
    payload["provenance"] = {
        "candidate_sources": source_hashes(source),
        "infrastructure_sources": imported_repo_sources(source, REPO),
    }
    new_checkpoint = result / "rqvae_best.pth"
    torch.save(payload, new_checkpoint)
    manifest = json.loads(old_export.read_text(encoding="utf-8"))
    manifest.update({
        "tree": str(source),
        "checkpoint": str(new_checkpoint),
        "checkpoint_sha256": sha256(new_checkpoint),
        "sid": str(result / "item_sids.json"),
        "sid_sha256": sha256(result / "item_sids.json"),
    })
    new_export = result / "export_manifest.json"
    new_export.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    binding = result / "archive_binding.json"
    create_binding(source, new_checkpoint, result / "item_sids.json", new_export,
                   output=binding, repo=REPO)
    validate_binding(binding, result / "item_sids.json", new_checkpoint, source)
    final = _test_final(REPO / "results" / "stage3_T5Train" / arm, args.generation)
    backup = final.with_name("test_final.pre_rebind.json")
    if not backup.exists():
        backup.write_text(final.read_text(encoding="utf-8"), encoding="utf-8")
    final_payload = json.loads(final.read_text(encoding="utf-8"))
    final_payload.update({
        "sid_path": str(result / "item_sids.json"),
        "sid_sha256": sha256(result / "item_sids.json"),
        "stage2_checkpoint": str(new_checkpoint),
        "stage2_checkpoint_sha256": sha256(new_checkpoint),
        "stage2_export_manifest": str(new_export),
        "stage2_export_manifest_sha256": sha256(new_export),
        "archive_binding": str(binding),
        "archive_binding_sha256": sha256(binding),
        "stage2_run_id": run_id,
        "stage2_source_tree": str(source.relative_to(REPO)),
    })
    final.write_text(json.dumps(final_payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "arm": arm, "run_id": run_id, "source": str(source), "result": str(result),
        "checkpoint_sha256": sha256(new_checkpoint), "sid_sha256": sha256(result / "item_sids.json"),
        "binding": str(binding), "test_final": str(final),
    }, indent=2))


if __name__ == "__main__":
    main()
