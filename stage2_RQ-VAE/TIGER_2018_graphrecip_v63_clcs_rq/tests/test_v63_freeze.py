"""Issue #1178: the v63 trainer must freeze L1/L2 and feed only q3 to the head."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest
import torch

HERE = Path(__file__).resolve().parents[1]
TREE = HERE
sys.path.insert(0, str(HERE))
import v63_wiring as W  # noqa: E402
import train_rqvae as T  # noqa: E402

pytestmark = pytest.mark.skipif(
    not W.PHASE1_CKPT.is_file(),
    reason="host Phase-1 checkpoint is not available",
)


def _models():
    config = T._tokenizer_config()
    phase1 = W.load_phase1(config, 768, torch.device("cpu"))
    trainable = W.load_trainable(config, 768, torch.device("cpu"))
    return phase1, trainable


def test_l1_l2_parameters_are_frozen():
    phase1, trainable = _models()
    assert all(not p.requires_grad for p in phase1.parameters())
    for layer in trainable.rq.vq_layers[:2]:
        assert all(not p.requires_grad for p in layer.parameters())
    assert any(p.requires_grad for p in trainable.rq.vq_layers[2].parameters())


def test_l3_features_is_only_q3_and_a_step_does_not_change_prefix():
    phase1, trainable = _models()
    opt = torch.optim.AdamW([p for p in trainable.parameters() if p.requires_grad], lr=1e-3)
    before = [p.detach().clone() for layer in trainable.rq.vq_layers[:2] for p in layer.parameters()]
    x = torch.randn(8, 768)
    out = W.forward_v63(trainable, phase1, x)
    assert W.l3_features(out) is out["q3"]
    loss = out["q3"].square().mean()
    opt.zero_grad(set_to_none=True)
    loss.backward()
    opt.step()
    after = [p.detach().clone() for layer in trainable.rq.vq_layers[:2] for p in layer.parameters()]
    assert all(torch.equal(a, b) for a, b in zip(before, after))


def test_trainer_source_calls_frozen_forward_and_export_gates():
    src = (HERE / "train_rqvae.py").read_text()
    assert ("VW.forward_v63" in src or "W63.forward_v63" in src)
    assert ("VW.l3_features(out)" in src or "W63.l3_features(out)" in src)
    assert ("VX.run_g1_check" in src or "run_g1_check" in src)
    assert "VX.write_manifest" in src
    assert "VX.assert_frozen_l12" in src


def test_git_head_is_fail_closed():
    head = T._git_head()
    assert len(head) == 40
    int(head, 16)


def test_source_snapshot_matches_git_head():
    import subprocess
    head = T._git_head()
    repo = T.REPO_ROOT
    for name in ("train_rqvae.py", "v63_operator.py", "v63_target.py",
                 "v63_export.py", "v63_wiring.py"):
        path = TREE / name
        rel = path.relative_to(repo)
        committed = subprocess.check_output(
            ["git", "-C", str(repo), "show", f"{head}:{rel}"]
        )
        assert committed == path.read_bytes(), name
    assert len(T._source_snapshot_sha256()) == 64



def test_source_identity_rejects_workspace_commit_mismatch(monkeypatch, tmp_path):
    source = tmp_path / "src" / "train_rqvae.py"
    source.parent.mkdir(parents=True)
    source.write_text("", encoding="utf-8")
    workspace = tmp_path / "workspace.json"
    workspace.write_text(json.dumps({
        "source_digest": "digest",
        "git_commit": "b" * 40,
        "run_id": "run-1",
    }), encoding="utf-8")
    monkeypatch.setattr(T, "__file__", str(source))
    monkeypatch.setenv("GENREC_SOURCE_DIGEST", "digest")
    monkeypatch.setenv("GENREC_GIT_COMMIT", "a" * 40)
    monkeypatch.setenv("GENREC_RUN_ID", "run-1")
    with pytest.raises(RuntimeError, match="GENREC_GIT_COMMIT"):
        T._require_source_identity()


def test_git_head_missing_metadata_fails_closed(monkeypatch):
    import subprocess
    import pytest
    def boom(*args, **kwargs):
        raise subprocess.CalledProcessError(1, args)
    monkeypatch.setattr("subprocess.check_output", boom)
    with pytest.raises(RuntimeError):
        T._git_head()


def test_source_snapshot_mismatch_fails_closed(monkeypatch):
    import subprocess
    import pytest
    head = T._git_head()
    def wrong(*args, **kwargs):
        return b"not-the-source"
    monkeypatch.setattr("subprocess.check_output", wrong)
    with pytest.raises(RuntimeError):
        T._assert_source_matches_head(head)

def test_source_identity_rejects_snapshot_mismatch(monkeypatch, tmp_path):
    source = tmp_path / "src" / "train_rqvae.py"
    source.parent.mkdir(parents=True)
    source.write_text("", encoding="utf-8")
    workspace = tmp_path / "workspace.json"
    workspace.write_text(json.dumps({
        "source_digest": "digest",
        "git_commit": "a" * 40,
        "run_id": "run-1",
        "admitted_tree": str(TREE),
    }), encoding="utf-8")
    monkeypatch.setattr(T, "__file__", str(source))
    monkeypatch.setenv("GENREC_SOURCE_DIGEST", "digest")
    monkeypatch.setenv("GENREC_GIT_COMMIT", "a" * 40)
    monkeypatch.setenv("GENREC_RUN_ID", "run-1")
    monkeypatch.setattr(T, "_assert_source_matches_head",
                        lambda head: (_ for _ in ()).throw(RuntimeError("source snapshot mismatch")))
    with pytest.raises(RuntimeError, match="source snapshot mismatch"):
        T._require_source_identity()
