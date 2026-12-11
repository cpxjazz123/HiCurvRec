"""Read-only Stage2 source identity for run and export admission."""
from __future__ import annotations

import hashlib
from pathlib import Path


REPO = Path(__file__).resolve().parents[2]


class AdmissionError(ValueError):
    pass


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def source_digest(tree: Path) -> str:
    """Bind the complete active trainer Python/config source, not just its launcher."""
    return source_digest_recipe(tree)[0]


def source_digest_recipe(tree: Path) -> tuple[str, list]:
    """The tree digest together with the per-file hashes it was computed from."""
    tree = Path(tree)
    if not tree.is_dir() or not (tree / "train_rqvae.py").is_file():
        raise AdmissionError("Stage2 tree has no real trainer")
    digest = hashlib.sha256()
    entries: list = []
    count = 0
    for path in sorted(tree.rglob("*")):
        if not path.is_file() or path.is_symlink():
            continue
        if set(path.relative_to(tree).parts) & {"logs", "results", "__pycache__", ".git"}:
            continue
        if path.suffix not in {".py", ".json", ".yaml", ".yml", ".toml"}:
            continue
        relative = str(path.relative_to(tree))
        file_sha = sha256(path)
        digest.update(relative.encode("utf-8"))
        digest.update(b"\0")
        digest.update(file_sha.encode("ascii"))
        entries.append({"path": relative, "sha256": file_sha})
        count += 1
    if not count:
        raise AdmissionError("no source files available for digest")
    return digest.hexdigest(), entries
