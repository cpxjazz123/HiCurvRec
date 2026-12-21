#!/usr/bin/env python3
"""The Stage 5 MCP server: deterministic MotifGraphSID target generation."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.mcp_shared import transport  # noqa: E402
from tools.stage5_runtime.service import TOOLS  # noqa: E402

TOOL_NAMES = (
    "stage5_generate_target",
    "stage5_verify_target",
    "stage5_compare_targets",
    "stage5_canonical_views",
    "stage5_target_status",
)
SELECTED = {name: TOOLS[name] for name in TOOL_NAMES}


def main() -> None:
    transport.serve(SELECTED, "genrec-stage5")


if __name__ == "__main__":
    main()
