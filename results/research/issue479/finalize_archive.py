"""Attach the executed Stage2 source/checkpoint binding to the Stage3 final receipt.

The Stage2 run was started through the framework launcher rather than an immutable
``_runs`` workspace, so its checkpoint has no embedded run_id. This script records the
actual source/checkpoint/SID/export hashes in a separate archive binding and adds the
binding hash to the Stage3 ``test_final.json``. It never trains, re-exports, rewrites the
checkpoint or changes the SID.
"""
from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))
from tools.stage2_runtime.archive_audit import source_hashes, imported_repo_sources, sha256  # noqa: E402

ARM = "TIGER_2018_graphhub_rq"
TREE = REPO / "stage2_RQ-VAE" / ARM
RESULT2 = REPO / "results" / "stage2_RQ-VAE" / ARM
RESULT3 = REPO / "results" / "stage3_T5Train" / ARM
RUN_ID = "stage2_graphhub_20261202T163835"


def main() -> None:
    sid = RESULT2 / "item_sids.json"
    checkpoint = RESULT2 / "rqvae_best.pth"
    manifest = RESULT2 / "export_manifest.json"
    binding_path = RESULT2 / "archive_binding.json"
    binding = {
        "schema": "genrec.stage2.archive_binding/1",
        "repository": str(REPO),
        "run_id": RUN_ID,
        "source_tree": str(TREE.relative_to(REPO)),
        "candidate_sources": source_hashes(TREE),
        "infrastructure_sources": imported_repo_sources(TREE, REPO),
        "sid": {"path": str(sid), "sha256": sha256(sid)},
        "checkpoint": {"path": str(checkpoint), "sha256": sha256(checkpoint)},
        "export_manifest": {"path": str(manifest), "sha256": sha256(manifest)},
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "provenance_note": (
            "Stage2 was launched directly through tools.research.stage2.launcher.launch; "
            "the checkpoint payload predates the immutable-run provenance writer. "
            "The sidecar records the actual executed source, checkpoint, SID and export hashes."
        ),
    }
    binding_path.write_text(json.dumps(binding, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    finals = sorted(RESULT3.glob("logs/*/*/test_final.json"))
    if len(finals) != 1:
        raise SystemExit("expected exactly one Stage3 test_final.json, found " + repr([str(p) for p in finals]))
    final_path = finals[0]
    backup = final_path.with_name("test_final.pre_archive_binding.json")
    if not backup.exists():
        backup.write_text(final_path.read_text(encoding="utf-8"), encoding="utf-8")
    final = json.loads(final_path.read_text(encoding="utf-8"))
    final["archive_binding"] = str(binding_path)
    final["archive_binding_sha256"] = sha256(binding_path)
    final["stage2_run_id"] = RUN_ID
    final["stage2_source_tree"] = str(TREE.relative_to(REPO))
    final_path.write_text(json.dumps(final, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"binding": str(binding_path), "sha256": sha256(binding_path),
                      "test_final": str(final_path)}, indent=2))


if __name__ == "__main__":
    main()
