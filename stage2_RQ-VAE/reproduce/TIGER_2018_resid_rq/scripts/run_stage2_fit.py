"""Declared MCP entrypoint for the ReSID GAOQ tokenizer (Issue #1028).

The tree is an offline tokenizer: one deterministic GAOQ fit produces the SID and
the epoch loop only re-records that fitted state.  There is no batch training and
no model initialisation, so the determinism gate's ``first_batch_sha`` and
``init_sha`` captures are not applicable; its ``epoch_loss_sha`` and ``sid_sha``
stay required and were already identical across probes (#1026).

``POST_HOC_ENTRYPOINT`` and ``DETERMINISM_NO_BATCH_CAPTURE`` are the explicit
opt-ins the MCP gate reads.  Without them the gate stays fail-closed.  This script
only calls the tree's own ``main()``; it never forks torchrun and does not change
any mechanism math, config byte, or seed.
"""
from __future__ import annotations

import sys
from pathlib import Path

SINGLE_GPU_ENV = "GENREC_SINGLE_GPU"
POST_HOC_ENTRYPOINT = True
DETERMINISM_NO_BATCH_CAPTURE = True

TREE = Path(__file__).resolve().parents[1]
if str(TREE) not in sys.path:
    sys.path.insert(0, str(TREE))

import train_rqvae  # noqa: E402


def main() -> None:
    train_rqvae.main()


if __name__ == "__main__":
    main()
