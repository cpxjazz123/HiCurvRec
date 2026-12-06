"""Issue #719: point the Stage2 MCP state at one calibration run before Stage3."""
from __future__ import annotations

import json
import sys
from pathlib import Path

REPO = next(p for p in Path(__file__).resolve().parents
            if (p / "tools/research/stage2/contract.py").is_file())
ARM = "TIGER_2018_graphrecip_rq"
STATE = Path.home() / ".cache/genrec-mcp" / ("stage2__" + ARM + ".json")


def main() -> None:
    if len(sys.argv) != 2 or sys.argv[1] not in {"r1", "r2", "r3"}:
        raise SystemExit("usage: select_run.py r1|r2|r3")
    label = sys.argv[1]
    base = REPO / "results/stage2_RQ-VAE/_runs" / ("issue719_baseline_" + label) / ARM
    run = json.loads((base / "workspace.json").read_text())
    state = json.loads(STATE.read_text()) if STATE.is_file() else {}
    state.update({
        "status": "completed",
        "arm": ARM,
        "run_id": run["run_id"],
        "tree": run["admitted_tree"],
        "source_tree": run["source"],
        "entrypoint": run["entry"],
        "result_dir": run["result"],
        "logs": run["logs"],
        "dispatch_id": run["run_id"],
        "metrics": run["logs"]["metrics"],
        "native_log": run["logs"]["native_log"],
        "run_log": run["logs"]["run_log"],
    })
    STATE.parent.mkdir(parents=True, exist_ok=True)
    temporary = STATE.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(state, indent=2) + "\n", encoding="utf-8")
    temporary.replace(STATE)
    print(json.dumps({"state": str(STATE), "run_id": state["run_id"],
                      "source_tree": state["source_tree"],
                      "result_dir": state["result_dir"]}, indent=2))


if __name__ == "__main__":
    main()
