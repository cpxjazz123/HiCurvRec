"""Issue #1054: gate the v23 kernel target build.

The gate is fail-closed.  OFF returns the frozen Phase 1 target file (no
arithmetic); ON calls the tree's kernel ``build_target`` on the same graph and
calibration, writes the built arrays to ``on_target_path``, and returns a target
object loaded from that file.

``load_probe_passed`` only accepts a *formal* graph-regime probe receipt
(``epochs >= 520``, ``ramp_start_epoch == 500``, ``graph_loss_seen == true``).
A micro self-test receipt (2 epochs, ramp 0) is deliberately rejected.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

import gate

RAMP_START_EPOCH = 500
REQUIRED_PROBE_EPOCHS = 520
PROBE_RECEIPT_SCHEMA = "genrec.issue1054.graph_regime_probe/1"
GATED_TARGET_SCHEMA = "genrec.issue1054.gated_target/1"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def load_probe_passed(path, arm: str, *, required_epochs: int = REQUIRED_PROBE_EPOCHS) -> bool:
    """True only for a formal, matching, passing graph-regime probe receipt."""
    if path is None:
        return False
    receipt_path = Path(path)
    if not receipt_path.is_file():
        return False
    try:
        payload = json.loads(receipt_path.read_text())
    except (OSError, json.JSONDecodeError):
        return False
    return bool(
        payload.get("passed") is True
        and payload.get("formal") is True
        and payload.get("arm") == arm
        and int(payload.get("epochs", 0)) >= int(required_epochs)
        and int(payload.get("ramp_start_epoch", -1)) == RAMP_START_EPOCH
        and payload.get("graph_loss_seen") is True
        and payload.get("fixture") is not True
    )


def build_gated_target(
    *,
    frozen_path,
    graph,
    calibration,
    build_target,
    target_cls,
    on_target_path,
    gain: float,
    mechanism_wired: bool,
    graph_regime_probe_passed: bool,
    research_always_on: bool = False,
):
    """Return ``(target_object, identity)`` for the OFF or ON branch."""
    frozen_arrays = gate.off_target(frozen_path)
    signals = gate.signals(frozen_arrays, calibration, gain=gain)
    decision = gate.should_activate(
        signals,
        mechanism_wired=mechanism_wired,
        graph_regime_probe_passed=graph_regime_probe_passed,
    )
    if research_always_on:
        decision = {
            "schema": decision.get("schema", gate.SCHEMA),
            "activate": True,
            "reason": "research_always_on",
            "checks": decision.get("checks", {}),
        }
    frozen_digest = str(np.asarray(frozen_arrays["content_digest"]).item())

    if not decision["activate"]:
        identity = gate.identity(frozen_path)
        identity.update({
            "schema": GATED_TARGET_SCHEMA,
            "branch": "OFF",
            "gate": decision,
            "signals": signals,
            "frozen_target_digest": frozen_digest,
        })
        return target_cls(frozen_path), identity

    item_ids = np.asarray(frozen_arrays["item_ids"], dtype=np.int64)
    arrays, kernel_identity = build_target(
        graph, item_ids, calibration=calibration, gain=float(gain)
    )
    if float(kernel_identity.get("gain", 0.0)) <= 0.0:
        raise ValueError("ON build did not record gain > 0")
    if not kernel_identity.get("kernel_active"):
        raise ValueError("ON build did not record kernel_active")
    if kernel_identity.get("kernel_weight_all_one"):
        raise ValueError("ON build recorded an all-one kernel")
    kernel_digest = str(np.asarray(arrays["content_digest"]).item())
    if kernel_digest == frozen_digest:
        raise ValueError("ON build digest equals the frozen Phase 1 digest")

    on_target_path = Path(on_target_path)
    on_target_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(on_target_path, **arrays)
    identity = dict(kernel_identity)
    identity.update({
        "schema": GATED_TARGET_SCHEMA,
        "branch": "ON",
        "gate": decision,
        "signals": signals,
        "frozen_target_digest": frozen_digest,
        "on_target_path": str(on_target_path),
        "on_target_sha256": _sha256(on_target_path),
    })
    return target_cls(on_target_path), identity
