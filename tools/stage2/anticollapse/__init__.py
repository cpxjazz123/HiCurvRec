"""Compatibility import path for the shared Stage2 anti-collapse floor.

The implementation lives in ``tools.stage2_runtime.anticollapse``; this thin
package keeps the historical ``tools.stage2.anticollapse`` import path used by
the baseline helper resolvable.
"""
from tools.stage2_runtime.anticollapse import (  # noqa: F401
    FAMILIES,
    CodebookCollapse,
    InfeasibleFloor,
    MIN_CODES_PER_LEVEL,
    ReadOnlyBaseline,
    UnknownTree,
    apply_floor,
    audit_sid,
    constrained_assignment,
    verify_assignment,
    verify_codebook,
    verify_tree,
)

__all__ = [
    "FAMILIES", "CodebookCollapse", "InfeasibleFloor", "MIN_CODES_PER_LEVEL",
    "ReadOnlyBaseline", "UnknownTree", "apply_floor", "audit_sid",
    "constrained_assignment", "verify_assignment", "verify_codebook", "verify_tree",
]
