"""Issue #927: capacity-aware L1 collapse guard for Stage2 SID reports.

The L1 codebook has ``K`` codes for ``N`` items, so even a perfectly healthy run
has collision at least ``1 - K/N`` (every item cannot have its own code).  The
old absolute threshold (``L1_collision > 0.5``) therefore flags every run with
K << N, including the healthy v28/wedge baseline.  This guard normalises the
collision by the capacity:

    floor   = 1 - K/N
    L1_norm = (L1_collision - floor) / (K/N)

``L1_norm > 0.5`` or ``L1_unique < 0.5*K`` means collapse.  It is a post-training
report/admission check; it does not touch training code.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

K_DEFAULT = 256
N_DEFAULT = 9922
L1_NORM_THRESHOLD = 0.5
UNIQUE_FRACTION = 0.5


def capacity_floor(k: int, n: int) -> float:
    k, n = int(k), int(n)
    if k <= 0 or n <= 0:
        raise ValueError("k and n must be positive")
    return max(0.0, 1.0 - k / n)


def l1_normalized(l1_collision: float, k: int = K_DEFAULT, n: int = N_DEFAULT) -> float:
    collision = float(l1_collision)
    if not 0.0 <= collision <= 1.0:
        raise ValueError("L1 collision outside [0,1]")
    k, n = int(k), int(n)
    floor = capacity_floor(k, n)
    capacity = k / n
    if capacity <= 0.0:
        return 0.0
    return (collision - floor) / capacity


def classify(payload: dict, *, k: int | None = None,
             n: int | None = None) -> dict:
    if not isinstance(payload, dict):
        raise ValueError("metrics payload is not an object")
    if "l1_collision" not in payload or "l1_unique" not in payload:
        raise ValueError("payload lacks l1_collision/l1_unique")
    kk = int(k if k is not None else payload.get("l1_codebook_size", K_DEFAULT))
    nn = int(n if n is not None else payload.get("items", N_DEFAULT))
    collision = float(payload["l1_collision"])
    unique = int(payload["l1_unique"])
    if not 0 <= unique <= kk:
        raise ValueError("l1_unique outside [0, k]")
    norm = l1_normalized(collision, kk, nn)
    collapse = bool(norm > L1_NORM_THRESHOLD or unique < UNIQUE_FRACTION * kk)
    return {
        "schema": "genrec.issue927.l1_guard_capacity/1",
        "k": kk, "n": nn,
        "capacity_floor": capacity_floor(kk, nn),
        "capacity": kk / nn,
        "l1_collision": collision,
        "l1_unique": unique,
        "l1_norm": norm,
        "l1_norm_threshold": L1_NORM_THRESHOLD,
        "unique_fraction_threshold": UNIQUE_FRACTION,
        "l1_collapse": collapse,
        "counts_for_mechanism": not collapse,
        "verdict": "COLLAPSE" if collapse else "OK",
    }


def classify_file(path) -> dict:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    return classify(payload)


def main() -> int:
    if len(sys.argv) != 2:
        raise SystemExit("usage: l1_guard_capacity.py <stage2_metrics.json>")
    print(json.dumps(classify_file(sys.argv[1]), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
