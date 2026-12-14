"""Shared fail-closed export contract for versioned Stage2 candidates.

The contract is deliberately source/signature based: a candidate can be checked
before it owns a checkpoint, and a new wrapper cannot quietly reintroduce the
plain-model path or a zero-L4 fallback.
"""
from __future__ import annotations

import inspect
import re


class ExportContractError(RuntimeError):
    pass


def _source(fn) -> str:
    try:
        return inspect.getsource(fn)
    except (OSError, TypeError):
        return ""


def check_export_module(module, *, plain_model=None) -> dict:
    """Validate the shared anti-bypass surface of a versioned export adapter."""
    names = ("ExportRQVAE", "build_item_sids", "reject_plain_get_indices")
    missing = [name for name in names if not hasattr(module, name)]
    if missing:
        raise ExportContractError("export adapter lacks " + ", ".join(missing))
    cls = module.ExportRQVAE
    init = _source(cls.__init__)
    if "model is not None" in init and "raise" not in init:
        raise ExportContractError("ExportRQVAE model= plain fallback is not rejected")
    export = _source(getattr(cls, "export_sid", None))
    if re.search(r"zeros\s*\(", export) and "extend_collisions" not in export:
        raise ExportContractError("ExportRQVAE.export_sid must not zero-pad L4")
    if plain_model is not None:
        try:
            module.reject_plain_get_indices(plain_model)
        except (ValueError, RuntimeError, TypeError):
            pass
        else:
            raise ExportContractError("plain get_indices model was accepted")
    target = getattr(module, "build_target", None)
    if target is not None:
        params = inspect.signature(target).parameters
        if "curvature" in params:
            raise ExportContractError("build_target must not accept curvature override")
    return {"passed": True, "zero_l4_padding": False,
            "plain_model_rejected": plain_model is not None,
            "module": getattr(module, "__name__", str(module))}


def check_tree(tree) -> dict:
    """Static startup guard for a candidate's versioned export adapter."""
    from pathlib import Path
    root = Path(tree)
    adapters = sorted(root.glob("v*_export.py"))
    for path in adapters:
        text = path.read_text(encoding="utf-8", errors="replace")
        if "if model is not None" in text or "np.zeros" in text and "raw.shape[1] == 3" in text:
            raise ExportContractError(f"export bypass in {path.name}: model= or zero-L4 fallback")
        if "ExportRQVAE" not in text:
            raise ExportContractError(f"export adapter lacks ExportRQVAE: {path.name}")
    return {"adapters": [p.name for p in adapters]}
