"""Issue #923: L1 collapse guard for Stage2 SID reports (no training logic).

The guard is a post-training report/admission check.  A run whose L1 codebook
collision exceeds ``0.5`` is marked ``collapse`` and must not be counted as
evidence for or against a mechanism, regardless of the L3 collision.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

L1_COLLAPSE_THRESHOLD = 0.5


def _collision(payload: dict, key: str, required: bool) -> float | None:
    if key not in payload or payload[key] is None:
        if required:
            raise ValueError("missing " + key)
        return None
    value = float(payload[key])
    if not 0.0 <= value <= 1.0:
        raise ValueError(key + " outside [0,1]")
    return value


def l1_collapse(l1_collision: float) -> bool:
    value = float(l1_collision)
    if not 0.0 <= value <= 1.0:
        raise ValueError("L1 collision outside [0,1]")
    return value > L1_COLLAPSE_THRESHOLD


def classify(payload: dict) -> dict:
    l1 = _collision(payload, "l1_collision", required=True)
    l2 = _collision(payload, "l2_collision", required=False)
    l3 = _collision(payload, "l3_collision", required=False)
    collapse = l1_collapse(l1)
    return {
        "schema": "genrec.issue923.l1_guard/1",
        "l1_collapse_threshold": L1_COLLAPSE_THRESHOLD,
        "collisions": {"l1": l1, "l2": l2, "l3": l3},
        "l1_collapse": collapse,
        "counts_for_mechanism": not collapse,
        "verdict": "COLLAPSE" if collapse else "OK",
    }


def classify_file(path) -> dict:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("metrics payload is not an object")
    return classify(payload)


def main() -> int:
    if len(sys.argv) != 2:
        raise SystemExit("usage: l1_guard.py <stage2_metrics.json>")
    print(json.dumps(classify_file(sys.argv[1]), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
