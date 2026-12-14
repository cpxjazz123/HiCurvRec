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
    export_sid = getattr(cls, "export_sid", None)
    if not callable(export_sid):
        raise ExportContractError("ExportRQVAE lacks export_sid")
    init = _source(cls.__init__)
    if "model is not None" in init and "raise" not in init:
        raise ExportContractError("ExportRQVAE model= plain fallback is not rejected")
    export = _source(export_sid)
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


def _static_contract(path) -> None:
    text = path.read_text(encoding="utf-8", errors="replace")
    for name in ("ExportRQVAE", "reject_plain_get_indices", "build_item_sids"):
        if name not in text:
            raise ExportContractError(f"export adapter lacks {name}: {path.name}")
    lines = text.splitlines()
    for index, line in enumerate(lines):
        if "if model is not None" in line:
            tail = "\n".join(lines[index:index + 4])
            if "raise" not in tail:
                raise ExportContractError(
                    f"export adapter model= fallback is not rejected: {path.name}"
                )
    if "np.zeros" in text and "raw.shape[1] == 3" in text:
        raise ExportContractError(f"export adapter zero-pads L4: {path.name}")


def check_tree(tree) -> dict:
    """Import and validate every versioned export adapter in a candidate tree."""
    import importlib.util
    import sys
    from pathlib import Path

    root = Path(tree).resolve()
    adapters = sorted(root.glob("v*_export.py"))
    if not adapters:
        return {"adapters": []}
    for path in adapters:
        _static_contract(path)
    previous = list(sys.path)
    sys.path.insert(0, str(root))
    try:
        for path in adapters:
            name = f"_genrec_export_{path.stem}_{abs(hash(str(path)))}"
            spec = importlib.util.spec_from_file_location(name, path)
            if spec is None or spec.loader is None:
                raise ExportContractError(f"cannot load export adapter: {path.name}")
            module = importlib.util.module_from_spec(spec)
            try:
                spec.loader.exec_module(module)
            except ModuleNotFoundError as exc:
                # A clean host may lack optional numerical runtimes (torch);
                # the static contract above still rejects the bypass surface.
                if exc.name not in {"torch", "numpy", "scipy"}:
                    raise ExportContractError(
                        f"cannot import export adapter {path.name}: {exc}"
                    ) from exc
                continue
            except Exception as exc:
                raise ExportContractError(
                    f"cannot import export adapter {path.name}: {exc}"
                ) from exc
            check_export_module(module, plain_model=object())
    finally:
        sys.path[:] = previous
    return {"adapters": [p.name for p in adapters]}
