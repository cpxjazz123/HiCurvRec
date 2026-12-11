#!/usr/bin/env python3
"""The generic genrec MCP: verification and Stage2 determinism probes."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.mcp_shared import transport  # noqa: E402
from tools.stage2_runtime import service as _stage2  # noqa: E402
from tools.stage3_runtime import service as _stage3  # noqa: E402
from tools.stage2_runtime.service import *  # noqa: E402,F401,F403
from tools.stage3_runtime.service import *  # noqa: E402,F401,F403
from tools.mcp_shared.core import _stage2_finished  # noqa: E402,F401
from tools.stage2_runtime.service import (  # noqa: E402,F401
    _checks_fingerprint, _first_record, _gpu_processes, _last_record,
    _tail_text, _wait_for_the_ranks,
)
from tools.stage3_runtime.service import HARNESS_TEMPLATE  # noqa: E402,F401

# Compatibility for tests and callers that patch the former monolith's globals:
# a patched constant/function on this facade is mirrored into the runtime module
# that owns the implementation.
import subprocess  # noqa: E402,F401
import types  # noqa: E402
from tools.mcp_shared import core as _core  # noqa: E402
from tools import stage2_identity as _identity  # noqa: E402

_PROXIED = (_core, _identity, _stage2, _stage3, subprocess)


class _FacadeModule(types.ModuleType):
    def __setattr__(self, name, value):
        super().__setattr__(name, value)
        for module in _PROXIED:
            if module is self:
                continue
            if hasattr(module, name):
                setattr(module, name, value)


if sys.modules.get(__name__) is not None:
    sys.modules[__name__].__class__ = _FacadeModule

TOOLS = {
    "verification_check": _stage2.TOOLS["verification_check"],
    "stage2_determinism_phase_a": _stage2.TOOLS["stage2_determinism_phase_a"],
}
ALL_TOOLS = {**_stage2.TOOLS, **_stage3.TOOLS}
transport.TOOLS = TOOLS
transport.SERVER_NAME = "genrec-mcp"

tool_schema = transport.tool_schema
deterministic_metadata = transport.deterministic_metadata
dispatch_tool = transport.dispatch_tool
respond = transport.respond
handle = transport.handle


def main() -> None:
    transport.serve(TOOLS, "genrec-mcp")


if __name__ == "__main__":
    main()
