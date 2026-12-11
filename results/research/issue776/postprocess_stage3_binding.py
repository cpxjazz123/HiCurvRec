#!/usr/bin/env python3
"""Issue #776 postprocessor: create the official Stage2 archive binding and
attach the archive metadata the frozen trainer a0780aa6 does not write.

The frozen trainer adds ``archive_binding`` only when the Stage2 result already
has one; this run started via ``frozen_run.py`` and therefore skipped the MCP
export gate that creates it.  The helper below is the same
``stage3_archive_binding`` the Stage3 MCP uses; it validates the immutable
Stage2 source/checkpoint/SID/manifest before creating the binding.  Recall
numbers are not touched.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
SERVER = REPO / "tools/genrec-mcp/server.py"
SID = (REPO / "results/stage2_RQ-VAE/_runs/"
       "stage2_f26fe808ac8b42ee85cf02e2450f4fb2/"
       "TIGER_2018_diger_rq/result/item_sids.json")
STAGE3 = (REPO / "results/stage3_T5Train/TIGER_2018_diger_rq/logs/"
          "Amazon_2018_Instruments/Dec-07-2026_00-42-46")


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    if str(REPO) not in sys.path:
        sys.path.insert(0, str(REPO))
    spec = importlib.util.spec_from_file_location("genrec_mcp_server", SERVER)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    from tools.stage2_runtime.run_workspace import run_from_sid

    run = run_from_sid(REPO, SID)
    if run is None:
        raise SystemExit("Stage2 run workspace not found for " + str(SID))
    manifest = SID.parent / "export_manifest.json"
    binding = module.stage3_archive_binding(SID, run, manifest, create=True)
    print("binding", json.dumps(binding, indent=2))
    if not binding.get("allow"):
        raise SystemExit("archive binding refused: " + str(binding.get("reason")))
    binding_path = Path(binding["path"])
    binding_data = json.loads(binding_path.read_text())
    test_path = STAGE3 / "test_final.json"
    result = json.loads(test_path.read_text())
    result["archive_binding"] = str(binding_path)
    result["archive_binding_sha256"] = sha256(binding_path)
    result["stage3_checkpoint_sha256"] = sha256(Path(result["best_checkpoint"]))
    result["stage2_run_id"] = binding_data.get("run_id")
    result["stage2_source_tree"] = binding_data.get("source_tree")
    test_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: result.get(k) for k in (
        "archive_binding", "archive_binding_sha256", "stage3_checkpoint_sha256",
        "stage2_run_id", "stage2_source_tree")}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
