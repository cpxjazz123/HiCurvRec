"""A never-forking launcher is single-card by construction (Issue #845)."""
from __future__ import annotations

import importlib.util
from pathlib import Path

REPO = Path(__file__).resolve().parents[4]
SPEC = importlib.util.spec_from_file_location("genrec_mcp_server", REPO / "tools/stage2_runtime/service.py")
server = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(server)


def _tree(root: Path, body: str) -> Path:
    tree = root / "arm"
    tree.mkdir()
    (tree / "train_rqvae.py").write_text(body, encoding="utf-8")
    return tree


def test_declared_marker_is_accepted(tmp_path):
    tree = _tree(tmp_path, 'SINGLE_GPU_ENV = "GENREC_SINGLE_GPU"\n')
    assert server.tree_supports_single_gpu(tree)
    assert server.stage2_supports_single_gpu(tree / "train_rqvae.py")


def test_never_forking_launcher_is_accepted(tmp_path):
    tree = _tree(tmp_path, '''def _launch_via_torchrun() -> None:
    """The framework owns the process group."""
    if __import__("os").environ.get("RANK"):
        return

if __name__ == "__main__":
    _launch_via_torchrun()
''')
    assert server.tree_supports_single_gpu(tree)
    assert server.stage2_supports_single_gpu(tree / "train_rqvae.py")


def test_forking_launcher_without_marker_is_refused(tmp_path):
    tree = _tree(tmp_path, '''def _launch_via_torchrun() -> None:
    subprocess.call(["torchrun", "--nproc_per_node=4", "train_rqvae.py"])

if __name__ == "__main__":
    _launch_via_torchrun()
''')
    assert not server.tree_supports_single_gpu(tree)
    assert not server.stage2_supports_single_gpu(tree / "train_rqvae.py")
