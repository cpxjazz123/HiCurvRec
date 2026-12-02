"""Explicit raw/token SID namespace contract for Stage3 artifacts.

The model and every prediction/trace row use TIGER's token namespace:
``token = raw + 1``.  ``item_sids.json`` is the raw, zero-based archive table.
Consumers must convert at the boundary; they must never compare the two
namespaces directly or apply an unverified global offset.
"""
from __future__ import annotations

SCHEMA = "genrec.sid_namespace/1"
NAMESPACE = "token(raw+1)"
TARGET_FIELD = "target_sid"


def raw_to_token(raw) -> tuple[int, ...]:
    """Convert one raw SID tuple (archive JSON) to model token space."""
    values = tuple(int(value) for value in raw)
    if any(value < 0 for value in values):
        raise ValueError("raw SID components must be non-negative")
    return tuple(value + 1 for value in values)


def token_to_raw(token) -> tuple[int, ...]:
    """Convert one model token tuple back to the archive's raw space."""
    values = tuple(int(value) for value in token)
    if any(value < 1 for value in values):
        raise ValueError("token SID components must be >= 1")
    return tuple(value - 1 for value in values)


def token_for_raw(raw, token) -> bool:
    """True only when ``token`` is exactly ``raw + 1`` component-wise."""
    return raw_to_token(raw) == tuple(int(value) for value in token)


def require_token_for_raw(raw, token, *, label: str = TARGET_FIELD) -> None:
    """Raise ValueError unless ``token`` is the unique raw+1 image of ``raw``."""
    raw_values = tuple(int(value) for value in raw)
    token_values = tuple(int(value) for value in token)
    expected = raw_to_token(raw_values)
    if token_values != expected:
        raise ValueError(
            f"{label} is not {NAMESPACE}: got {list(token_values)}, "
            f"expected {list(expected)} for raw {list(raw_values)}"
        )


def receipt() -> dict:
    return {
        "schema": SCHEMA,
        "namespace": NAMESPACE,
        "target_sid": NAMESPACE,
        "raw_mapping": "item_sids.json",
        "conversion": "raw + 1 component-wise",
    }
