#!/usr/bin/env python3
"""The Stage 3 MCP server: start, stop and inspect one SID training run."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.mcp_shared import transport  # noqa: E402
from tools.stage2_runtime.service import TOOLS  # noqa: E402

TOOL_NAMES = (
    "stage3_start",
    "stage3_status",
    "stage3_stop",
    "stage3_determinism_phase_a",
)
SELECTED = {name: TOOLS[name] for name in TOOL_NAMES}


def main() -> None:
    transport.serve(SELECTED, "genrec-stage3")


if __name__ == "__main__":
    main()
