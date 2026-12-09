"""Declared MCP entrypoint for the FlexCode formal Stage2 run (Issue #998).

The tree's ``train_rqvae.py`` has ``main()`` but no ``_launch_via_torchrun``;
this script is the accepted entry the framework resolves.  It only imports the
trainer and calls ``main()``.  ``SINGLE_GPU_ENV`` declares the one-process
contract (the trainer has no DDP); the formal 1000-epoch budget comes from the
separate ``config/formal_epochs.json`` declaration and is applied by the frozen
execution entry at run time, so the locked ``train_config.json`` stays at its
80-epoch diagnostic value.
"""
from __future__ import annotations

import sys
from pathlib import Path

SINGLE_GPU_ENV = "GENREC_SINGLE_GPU"
DETERMINISM_NO_BATCH_CAPTURE = True

TREE = Path(__file__).resolve().parents[1]
if str(TREE) not in sys.path:
    sys.path.insert(0, str(TREE))

import train_rqvae  # noqa: E402


def main() -> None:
    train_rqvae.main()


if __name__ == "__main__":
    main()
