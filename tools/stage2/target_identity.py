"""Shared Stage2 graph-target identity contract for archive and metrics.

The candidate declares its target in ``stage2_RQ-VAE/<arm>/graphcoord.py``.
Consumers must compare that declaration with the persisted Stage2 metrics, not
with a freshly constructed identity object.
"""
from __future__ import annotations

import ast
import json
from pathlib import Path

FIELDS = ("sha256", "content_digest", "rule_id")


class TargetIdentityError(ValueError):
    """A missing or disagreeing Stage2 target identity, with both sides."""

    def __init__(self, message: str, expected: dict | None = None,
                 actual: dict | None = None) -> None:
        super().__init__("%s (expected=%r, actual=%r)" % (message, expected, actual))
        self.expected = expected
        self.actual = actual


def _literal(node: ast.AST):
    try:
        return ast.literal_eval(node)
    except (ValueError, TypeError, SyntaxError):
        return None


def declared_target(arm: str, repo: Path) -> dict | None:
    """Read the candidate's declared target identity without importing it.

    A mechanism that coordinates no graph structure declares no target: the
    absence of both the sidecar and graphcoord.py is the explicit none.  A
    mechanism whose target is built by a new module (issue #545) declares the
    already-persisted identity in ``stage2_RQ-VAE/<arm>/target_identity.json``;
    the legacy literal ``graphcoord.py`` declaration remains the fallback.
    """
    base = Path(repo) / "stage2_RQ-VAE" / arm
    sidecar = base / "target_identity.json"
    if sidecar.is_file():
        try:
            payload = json.loads(sidecar.read_text(encoding="utf-8"))
        except Exception as exc:  # noqa: BLE001 - malformed sidecar fails closed
            raise TargetIdentityError("cannot read " + str(sidecar) + ": " + str(exc)) from exc
        missing = [key for key in ("path", "sha256", "content_digest", "rule_id")
                   if not payload.get(key)]
        if missing:
            raise TargetIdentityError(
                "Stage2 target identity sidecar lacks " + ", ".join(missing))
        return {
            "schema": str(payload.get("schema") or "genrec.curvature_gain.target_identity/1"),
            "path": str(payload["path"]),
            "sha256": str(payload["sha256"]),
            "content_digest": str(payload["content_digest"]),
            "rule_id": str(payload["rule_id"]),
        }
    source = base / "graphcoord.py"
    if not source.is_file():
        return None
    try:
        tree = ast.parse(source.read_text(encoding="utf-8"), filename=str(source))
    except OSError as exc:
        raise TargetIdentityError("cannot read " + str(source) + ": " + str(exc)) from exc
    values: dict[str, object] = {}
    for node in tree.body:
        if not isinstance(node, ast.Assign) or len(node.targets) != 1:
            continue
        target = node.targets[0]
        if isinstance(target, ast.Name):
            value = _literal(node.value)
            if value is not None:
                values[target.id] = value
    rel = values.get("TARGET_REL")
    missing = [key for key in ("TARGET_SHA256", "TARGET_DIGEST", "TARGET_RULE_ID")
               if not values.get(key)]
    if not isinstance(rel, (tuple, list)) or not rel or not all(isinstance(part, str) for part in rel):
        missing.insert(0, "TARGET_REL")
    if missing:
        raise TargetIdentityError(
            "Stage2 target identity is undeclared: %s lacks %s"
            % (source, ", ".join(missing)))
    return {
        "schema": str(values.get("TARGET_IDENTITY_SCHEMA") or "genrec.curvature_gain.target_identity/1"),
        "path": "/".join(rel),
        "sha256": str(values["TARGET_SHA256"]),
        "content_digest": str(values["TARGET_DIGEST"]),
        "rule_id": str(values["TARGET_RULE_ID"]),
    }


def _resolve(value, repo: Path) -> Path:
    path = Path(str(value))
    return path.resolve() if path.is_absolute() else (Path(repo) / path).resolve()


def check_metrics_payload(payload: dict, expected: dict | None, repo: Path) -> None:
    """Reject a metrics record whose persisted target differs from the declaration.

    A mechanism that declares no target must persist the explicit null.
    """
    actual = payload.get("graph_target")
    if expected is None:
        if actual is not None:
            raise TargetIdentityError("Stage2 metrics declares a target the tree does not",
                                      expected, actual)
        return
    if not isinstance(actual, dict):
        raise TargetIdentityError("Stage2 metrics lacks graph_target", expected, actual)
    for field in ("path", "sha256", "content_digest", "rule_id"):
        if not actual.get(field):
            raise TargetIdentityError("Stage2 metrics graph_target lacks " + field,
                                      expected, actual)
    if _resolve(actual["path"], repo) != _resolve(expected["path"], repo):
        raise TargetIdentityError("Stage2 metrics target path disagrees", expected, actual)
    for field in FIELDS:
        if actual[field] != expected[field]:
            raise TargetIdentityError("Stage2 metrics target " + field + " disagrees",
                                      expected, actual)


def check_metrics_file(path: Path, expected: dict, repo: Path) -> dict:
    try:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
    except Exception as exc:  # noqa: BLE001 - malformed records fail closed
        raise TargetIdentityError("cannot read Stage2 metrics " + str(path) + ": " + str(exc),
                                  expected, None) from exc
    check_metrics_payload(payload, expected, repo)
    return payload
