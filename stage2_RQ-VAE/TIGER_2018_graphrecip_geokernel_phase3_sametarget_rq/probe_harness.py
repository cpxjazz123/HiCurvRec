"""Issue #1054: graph-regime determinism probe harness.

The existing 2x10 Stage2 probe stops before ``RAMP_START_EPOCH=500``, where the
graph loss is still exactly zero.  This harness runs a caller-supplied epoch
function twice and compares the ordered epoch losses, the graph-loss trace, the
SID hash and the checkpoint hash.

A *formal* receipt requires ``epochs >= 520`` and ``ramp_start_epoch == 500``.
The micro self-test (2 epochs, ramp 0) can prove the harness reaches the graph
regime, but its receipt is deliberately not accepted by
``gated_target.load_probe_passed`` for a production run.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

RAMP_START_EPOCH = 500
REQUIRED_PROBE_EPOCHS = 520
PROBE_RECEIPT_SCHEMA = "genrec.issue1054.graph_regime_probe/1"

COMPARE_KEYS = ("losses", "graph_losses", "sid_sha256", "checkpoint_sha256")


def _sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _hash_sequence(values) -> str:
    return _sha256_bytes(json.dumps(list(values), sort_keys=True).encode())


def hash_checkpoint_tree(root) -> str:
    """Deterministic hash of a checkpoint directory tree (relative paths + bytes)."""
    root = Path(root)
    if not root.exists():
        return ""
    digest = hashlib.sha256()
    for path in sorted(item for item in root.rglob("*") if item.is_file()):
        digest.update(str(path.relative_to(root)).encode())
        digest.update(b"\0")
        digest.update(hashlib.sha256(path.read_bytes()).digest())
    return digest.hexdigest()


def run_probe(
    run_once,
    *,
    arm: str,
    epochs: int,
    ramp_start_epoch: int,
    out_dir,
    required_epochs: int = REQUIRED_PROBE_EPOCHS,
) -> dict:
    """Run ``run_once(run_dir)`` twice and write ``receipt.json``.

    ``run_once`` must return a mapping with ``losses`` (ordered epoch losses),
    ``graph_losses`` (ordered graph-loss values), and optional ``sid_sha256`` /
    ``checkpoint_sha256`` strings.
    """
    out_dir = Path(out_dir)
    run_dirs = [out_dir / "run1", out_dir / "run2"]
    results = []
    for run_dir in run_dirs:
        run_dir.mkdir(parents=True, exist_ok=True)
        result = dict(run_once(run_dir))
        for key in COMPARE_KEYS:
            result.setdefault(key, None)
        if len(result["losses"]) != int(epochs):
            raise ValueError(
                f"run_once returned {len(result['losses'])} losses, expected {epochs}"
            )
        if len(result["graph_losses"]) != int(epochs):
            raise ValueError(
                f"run_once returned {len(result['graph_losses'])} graph losses, expected {epochs}"
            )
        results.append(result)

    run_hashes = [
        {
            "losses": _hash_sequence(result["losses"]),
            "graph_losses": _hash_sequence(result["graph_losses"]),
            "sid_sha256": result["sid_sha256"],
            "checkpoint_sha256": result["checkpoint_sha256"],
        }
        for result in results
    ]
    runs_equal = all(
        results[0][key] == results[1][key] for key in COMPARE_KEYS
    )
    graph_loss_seen = any(float(value) > 0.0 for value in results[0]["graph_losses"])
    formal = int(epochs) >= int(required_epochs) and int(ramp_start_epoch) == RAMP_START_EPOCH
    passed = bool(runs_equal and graph_loss_seen and len(results[0]["losses"]) == int(epochs))

    receipt = {
        "schema": PROBE_RECEIPT_SCHEMA,
        "arm": str(arm),
        "epochs": int(epochs),
        "ramp_start_epoch": int(ramp_start_epoch),
        "required_epochs": int(required_epochs),
        "formal": bool(formal),
        "passed": passed,
        "runs_equal": bool(runs_equal),
        "graph_loss_seen": bool(graph_loss_seen),
        "graph_loss_max": float(max(results[0]["graph_losses"])) if results[0]["graph_losses"] else 0.0,
        "run_hashes": run_hashes,
        "run_dirs": [str(path) for path in run_dirs],
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    return receipt


def micro_run_once(run_dir) -> dict:
    """Deterministic 2-epoch fixture used by the harness self-test.

    ``ramp_start_epoch=0`` means the synthetic graph loss is positive from the
    first epoch, proving the harness observes the graph regime.
    """
    return {
        "losses": [1.0, 0.5],
        "graph_losses": [0.25, 0.125],
        "sid_sha256": "a" * 64,
        "checkpoint_sha256": "b" * 64,
    }
