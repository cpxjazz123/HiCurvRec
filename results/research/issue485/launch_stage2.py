"""Freeze and launch the issue #485 four-rank Stage2 run.

This is the framework's `stage2_start` sequence without the MCP stdio layer:
machine admission, immutable source snapshot, then the only launch path
(``launcher.launch``).  It never retrains a baseline and never bypasses a check.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = next(p for p in Path(__file__).resolve().parents if (p / "tools/research/stage2/contract.py").is_file())
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.issue252 import run_workspace  # noqa: E402
from tools.research.stage2 import contract, launcher  # noqa: E402
from tools.research.verification.admission import source_digest  # noqa: E402

TREE = ROOT / "stage2_RQ-VAE" / "TIGER_2018_graphsq_rq"
ARM = TREE.name


def _server():
    import importlib.util
    path = ROOT / "tools/genrec-mcp/server.py"
    spec = importlib.util.spec_from_file_location("genrec_mcp_server", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules["genrec_mcp_server"] = module
    spec.loader.exec_module(module)
    return module


def main() -> int:
    admitted = _server().machine_admission(TREE)
    if not admitted.get("passed"):
        raise SystemExit("machine admission refused: " + str(admitted))
    run_id = "stage2_issue485"
    suffix = 0
    while (ROOT / "results/stage2_RQ-VAE/_runs" / run_id).exists():
        suffix += 1
        run_id = "stage2_issue485_r%d" % suffix
    run = run_workspace.freeze_run(
        ROOT, TREE, run_id, ARM,
        source_digest=source_digest(TREE),
        checks_fingerprint=admitted.get("checks_fingerprint"),
        graph_identity=admitted.get("graph_identity"),
    )
    print("RUN " + json.dumps(run, sort_keys=True), flush=True)
    code = launcher.launch(Path(run["entry"]), Path(run["result"]),
                           python=contract.STAGE2_PYTHON)
    print("LAUNCH_EXIT %d" % code, flush=True)
    return code


if __name__ == "__main__":
    raise SystemExit(main())
