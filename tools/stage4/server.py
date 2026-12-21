#!/usr/bin/env python3
"""The Stage 4 MCP server: start and inspect one T5 training run."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.mcp_shared import transport  # noqa: E402
from tools.stage3_runtime.service import TOOLS  # noqa: E402

TOOL_NAMES = ("stage4_start", "stage4_status")
SELECTED = {name: TOOLS[name] for name in TOOL_NAMES}


def main() -> None:
    transport.serve(SELECTED, "genrec-stage4")


if __name__ == "__main__":
    main()
