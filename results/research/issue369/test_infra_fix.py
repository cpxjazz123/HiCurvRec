"""Regression tests for the issue #369 infra fix (owner option A)."""
from __future__ import annotations

import importlib.util
from pathlib import Path
import sys

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "stage3_T5Train"))


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_every_rank_resolves_the_same_test_checkpoint(tmp_path):
    trainer = _load("hgrec_infra_fix", REPO / "stage3_T5Train/train_HG-Rec.py")
    checkpoint = tmp_path / "HG_Rec_best.pth"
    checkpoint.write_bytes(b"weights")
    assert trainer.resolve_test_checkpoint(None, str(tmp_path)) == str(checkpoint)
    assert trainer.resolve_test_checkpoint(str(checkpoint), str(tmp_path)) == str(checkpoint)


def test_missing_checkpoint_is_not_invented(tmp_path):
    trainer = _load("hgrec_infra_fix2", REPO / "stage3_T5Train/train_HG-Rec.py")
    assert trainer.resolve_test_checkpoint(None, str(tmp_path)) is None


def test_trace_uses_the_generation_infer_batch():
    trace = _load("decode_trace_infra_fix", REPO / "results/research/issue139/decode_trace.py")
    assert trace.trace_batch_size({"infer_size": 1024}) == 1024
    assert trace.trace_batch_size({}) == trace.BATCH


def test_prediction_lines_bind_the_checkpoint_identity():
    trainer = _load("hgrec_infra_fix3", REPO / "stage3_T5Train/train_HG-Rec.py")
    line = trainer.sid_prediction_line(
        0, 1, [1, 2, 3, 4], 0, [1], [[1, 2, 3, 4]], {1: [1, 2, 3, 4]}, "abc123")
    assert line["checkpoint_sha256"] == "abc123"


def test_every_rank_loads_the_best_not_the_final_weights(tmp_path):
    import torch
    trainer = _load("hgrec_infra_fix4", REPO / "stage3_T5Train/train_HG-Rec.py")
    best = {"w": torch.tensor([1.0])}
    final = {"w": torch.tensor([2.0])}
    torch.save(best, tmp_path / "HG_Rec_best.pth")
    loaded = []
    for _rank in range(4):
        state = dict(final)
        checkpoint = trainer.resolve_test_checkpoint(None, str(tmp_path))
        assert checkpoint == str(tmp_path / "HG_Rec_best.pth")
        state.update(torch.load(checkpoint, map_location="cpu"))
        loaded.append(float(state["w"]))
    assert loaded == [1.0, 1.0, 1.0, 1.0]


def test_stage3_layout_probe(monkeypatch):
    import torch
    trainer = _load("hgrec_layout_probe", REPO / "stage3_T5Train/train_HG-Rec.py")
    monkeypatch.delenv("GENREC_SINGLE_GPU", raising=False)
    monkeypatch.delenv("GENREC_STAGE3_MODE", raising=False)
    monkeypatch.delenv("RANK", raising=False)
    for count, single in ((4, False), (2, True), (1, True)):
        monkeypatch.setattr(torch.cuda, "device_count", lambda count=count: count)
        assert trainer.resolve_single_gpu() is single
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 0)
    try:
        trainer.resolve_single_gpu()
    except RuntimeError:
        return
    raise AssertionError("zero visible cards must fail closed")
