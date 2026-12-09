"""Declared MCP entrypoint for the PRQ-KMeans post-hoc fitter (Issue #997).

The tree's ``train_rqvae.py`` is a post-hoc fitter: it has ``main()`` but no
``_launch_via_torchrun`` (there is no gradient step, optimizer, or DDP), so the
generic entrypoint resolver rejects the trainer itself.  This script is the
single declared entry: it imports the tree trainer and calls ``main()`` and
never forks torchrun.  ``POST_HOC_ENTRYPOINT`` is the explicit opt-in the MCP
determinism gate reads; without it the gate stays fail-closed.
"""
from __future__ import annotations

import sys
from pathlib import Path

SINGLE_GPU_ENV = "GENREC_SINGLE_GPU"
POST_HOC_ENTRYPOINT = True

TREE = Path(__file__).resolve().parents[1]
if str(TREE) not in sys.path:
    sys.path.insert(0, str(TREE))

import train_rqvae  # noqa: E402


def main() -> None:
    train_rqvae.main()


if __name__ == "__main__":
    main()
