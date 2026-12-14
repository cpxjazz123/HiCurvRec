"""Build issue #1196 groups through the candidate train-only builder.

This is a thin, path-stable entry point for the evidence directory.  The
candidate builder is the single implementation of the split and construction;
it never loads the full behaviour graph for composition.
"""
from __future__ import annotations
import sys
from pathlib import Path

def main() -> int:
    root = Path(__file__).resolve().parents[3]
    tree = root / "stage2_RQ-VAE" / "TIGER_2018_graphm4_bffallback_rq"
    if str(tree) not in sys.path:
        sys.path.insert(0, str(tree))
    import build_issue1196
    return int(build_issue1196.main())

if __name__ == "__main__":
    raise SystemExit(main())
