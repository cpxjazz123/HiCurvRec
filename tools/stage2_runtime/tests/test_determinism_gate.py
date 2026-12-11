"""Issue #988: the deterministic smoke is a fail-closed PRE-run gate."""
from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
PY3 = sys.executable


def _server():
    before = dict(os.environ)
    spec = importlib.util.spec_from_file_location(
        "mcp_server_issue988", REPO / "tools" / "stage2_runtime" / "service.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules['mcp_server_issue988'] = module
    spec.loader.exec_module(module)
    from tools.mcp_shared.core import _stage2_finished
    module._stage2_finished = _stage2_finished
    os.environ.clear()
    os.environ.update(before)
    return module


def _stage3_server():
    from tools.stage3_runtime import service
    return service


def test_stage2_gate_passes_and_fails_closed(tmp_path, monkeypatch):
    server = _server()
    seen = {}

    def probe(source, out_root, seed, epochs):
        seen.update(source=source, out=out_root, seed=seed, epochs=epochs)
        return {"status": "passed", "seed": seed, "epochs": epochs,
                "compare": {"sid_sha": True}, "runs": []}

    monkeypatch.setattr(server, "run_stage2_determinism_probe", probe)
    gate = server.stage2_determinism_gate(tmp_path / "src", "run123")
    assert gate["status"] == "passed" and gate["gate"] == "pre_run"
    assert seen["out"].parts[-3:] == ("issue988", "gate", "run123")
    assert (seen["seed"], seen["epochs"]) == (42, 10)

    def broken(*args, **kwargs):
        raise RuntimeError("probe broke")

    monkeypatch.setattr(server, "run_stage2_determinism_probe", broken)
    failed = server.stage2_determinism_gate(tmp_path / "src", "run123")
    assert failed["status"] == "failed" and "probe broke" in failed["error"]


def test_stage2_worker_refuses_before_creating_the_trainer():
    source = (REPO / "tools" / "stage2_runtime" / "service.py").read_text()
    worker = source[source.index("def stage2_worker_main"):]
    gate_at = worker.index("gate = stage2_determinism_gate")
    popen_at = worker.index("child = subprocess.Popen")
    assert gate_at < popen_at
    refusal = worker[gate_at:popen_at]
    assert '"status": "refused"' in refusal
    assert '"determinism_gate": gate' in refusal
    assert "postrun_determinism" not in source
    assert '"determinism_gate": gate' in source


def test_stage3_probe_harness_is_two_epoch_scratch(tmp_path, monkeypatch):
    server = _stage3_server()
    monkeypatch.setattr(server, "HARNESS_DIR", tmp_path / "harness")
    out = tmp_path / "probe_out"
    harness = server.write_stage3_determinism_harness(
        Path("/data/item_sids.json"), "ARM_V", out)
    text = harness.read_text()
    assert harness.name == "run_stage3_det_probe_ARM_V.py"
    assert "trainer.NUM_EPOCHS = 2" in text
    assert "trainer.NO_EVAL = True" in text
    assert "trainer.SKIP_TEST = True" in text
    assert "GENREC_DETERMINISTIC" in text and "GENREC_SINGLE_GPU" in text
    assert "trainer.LOG_PATH = os.path.join(OUT" in text
    assert "trainer.SAVE_PATH = os.path.join(OUT" in text


def _fake_harness(path: Path, varying: bool) -> None:
    path.write_text(
        "import os, pathlib\n"
        "root = pathlib.Path(os.environ['GENREC_DET_PROBE_OUT'])\n"
        "(root / 'logs').mkdir(parents=True, exist_ok=True)\n"
        "(root / 'ckpt').mkdir(parents=True, exist_ok=True)\n"
        "loss = 2.0 if " + repr(varying) + " and root.name.endswith('2') else 1.0\n"
        "(root / 'logs' / 'training_metrics.jsonl').write_text("
        "f'{{\"event\": \"train\", \"epoch\": 1, \"loss\": {loss}}}\\n')\n"
        "(root / 'ckpt' / 'rqvae_best.pth').write_bytes(b'weights')\n")


def test_stage3_gate_passes_on_identical_and_fails_on_diverged(tmp_path):
    server = _stage3_server()
    for varying, expected in ((False, "passed"), (True, "failed")):
        harness = tmp_path / f"harness_{varying}.py"
        _fake_harness(harness, varying)
        gate = server.run_stage3_determinism_gate(
            harness, tmp_path / f"probes_{varying}", timeout=60)
        assert gate["status"] == expected, gate
        assert gate["gate"] == "pre_run"
        if varying:
            assert gate["compare"]["epoch_loss_sha"] is False
            assert gate["compare"]["checkpoint_sha"] is True


def test_stage2_status_does_not_touch_the_stage3_gate_reader():
    source = (REPO / "tools" / "stage2_runtime" / "service.py").read_text()
    stage2 = source[source.index("def tool_stage2_status"):]
    assert "read_stage3_determinism_gate" not in stage2
    assert '"determinism_gate": state.get("determinism_gate")' in stage2


def test_stage3_gate_file_is_visible_to_status(tmp_path, monkeypatch):
    server = _stage3_server()
    monkeypatch.setattr(server, "RESULT3_ROOT", tmp_path)
    gate = {"status": "failed", "compare": {"epoch_loss_sha": False}}
    path = server.write_stage3_determinism_gate("ARM_V", gate, "/data/item_sids.json")
    assert path == tmp_path / "ARM_V" / "determinism_gate.json"
    stored = server.read_stage3_determinism_gate("ARM_V")
    assert stored["status"] == "failed" and stored["variant"] == "ARM_V"
    assert server.read_stage3_determinism_gate("MISSING") is None


def test_stage3_start_does_not_reference_the_gate_before_it_runs():
    source = (REPO / "tools" / "stage3_runtime" / "service.py").read_text()
    start = source[source.index("def tool_stage3_start"):]
    gate_at = start.index("gate = run_stage3_determinism_gate")
    first_use = start.index('"determinism_gate": gate')
    assert first_use > gate_at


def test_stage3_start_gates_before_popen_and_status_exposes_it():
    source = (REPO / "tools" / "stage3_runtime" / "service.py").read_text()
    start = source[source.index("def tool_stage3_start"):]
    gate_at = start.index("gate = run_stage3_determinism_gate")
    popen_at = start.index("child = subprocess.Popen")
    assert gate_at < popen_at
    assert 'refused": "determinism gate failed"' in start[gate_at:popen_at]
    assert '"determinism_gate": gate' in start
    status = source[source.index("def tool_stage3_status"):]
    assert '"determinism_gate": state.get("determinism_gate")' in status
    assert "postrun_determinism" not in source
    assert "spawn_stage3_postrun_checker" not in source


def _post_hoc_tree(root: Path, declared: bool = True) -> Path:
    tree = root / "src"
    (tree / "scripts").mkdir(parents=True)
    (tree / "train_rqvae.py").write_text("def main():\n    pass\n", encoding="utf-8")
    marker = "POST_HOC_ENTRYPOINT = True\n" if declared else ""
    (tree / "scripts" / "run_stage2_fit.py").write_text(
        marker + "import train_rqvae\n\ntrain_rqvae.main()\n", encoding="utf-8")
    return tree


def test_declared_post_hoc_entrypoint_is_accepted(tmp_path):
    server = _server()
    tree = _post_hoc_tree(tmp_path, declared=True)
    entry, verdicts = server.tree_entrypoint(tree)
    assert entry == tree / "scripts" / "run_stage2_fit.py", verdicts
    assert server.declared_post_hoc_entry(tree) is True


def test_post_hoc_comparison_requires_applicable_hashes(tmp_path):
    server = _server()
    first = {"first_batch_sha": None, "init_sha": None,
             "epoch_loss_sha": "loss", "sid_sha": "sid"}
    second = dict(first)
    compare = server.determinism_compare(first, second, post_hoc=True)
    assert compare == {"first_batch_sha": None, "init_sha": None,
                       "epoch_loss_sha": True, "sid_sha": True}
    assert server.determinism_gate_passed(compare, [0, 0]) is True
    assert server.determinism_gate_passed(compare, [0, 1]) is False
    assert server.determinism_compare(first, dict(first, sid_sha="other"),
                                      post_hoc=True)["sid_sha"] is False
    # Without the explicit post-hoc declaration a missing capture stays a failure.
    plain = server.determinism_compare(first, second, post_hoc=False)
    assert plain["first_batch_sha"] is False and plain["init_sha"] is False
    assert server.determinism_gate_passed(plain, [0, 0]) is False


def test_undeclared_script_keeps_the_gate_fail_closed(tmp_path):
    server = _server()
    tree = _post_hoc_tree(tmp_path, declared=False)
    entry, _ = server.tree_entrypoint(tree)
    assert entry == tree / "scripts" / "run_stage2_fit.py"
    assert server.declared_post_hoc_entry(tree) is False


def test_post_hoc_completion_uses_train_end_not_1000_epochs(tmp_path):
    server = _server()
    tree = _post_hoc_tree(tmp_path / "tree", declared=True)
    result = tmp_path / "result"
    (result / "logs").mkdir(parents=True)
    (result / "logs" / "training_metrics.jsonl").write_text(
        '{"event": "train", "epoch": 1, "loss": 0.0}\n'
        '{"event": "train_end", "total_wall_time_s": 1.0}\n', encoding="utf-8")
    for name in server.STAGE2_REQUIRED_ARTIFACTS:
        (result / name).write_bytes(b"x")
    assert server._stage2_finished(result, tree) is True
    # Without a post-hoc tree the 1000-epoch proof still governs.
    assert server._stage2_finished(result, None) is False


def test_declared_formal_epochs_requires_the_explicit_file(tmp_path):
    server = _server()
    tree = tmp_path / "tree"
    (tree / "config").mkdir(parents=True)
    assert server.declared_epochs(tree) is None
    (tree / "config" / "formal_epochs.json").write_text('{"epochs": 80}', encoding="utf-8")
    assert server.declared_epochs(tree) is None
    (tree / "config" / "formal_epochs.json").write_text('{"epochs": 1000}', encoding="utf-8")
    assert server.declared_epochs(tree) == 1000


def test_finished_predicate_uses_the_declared_budget(tmp_path):
    server = _server()
    tree = tmp_path / "tree"
    (tree / "config").mkdir(parents=True)
    (tree / "config" / "formal_epochs.json").write_text('{"epochs": 1000}', encoding="utf-8")
    result = tmp_path / "result"
    (result / "logs").mkdir(parents=True)
    for name in server.STAGE2_REQUIRED_ARTIFACTS:
        (result / name).write_bytes(b"x")
    metrics = result / "logs" / "training_metrics.jsonl"
    metrics.write_text("\n".join('{"event": "train", "epoch": %d}' % i
                                 for i in range(1, 81)), encoding="utf-8")
    assert server._stage2_finished(result, tree) is False
    metrics.write_text("\n".join('{"event": "train", "epoch": %d}' % i
                                 for i in range(1, 1001)), encoding="utf-8")
    assert server._stage2_finished(result, tree) is True


def test_runtime_epoch_override_is_wired_through_the_snapshot_entry():
    source = (REPO / "tools" / "stage2_runtime" / "service.py").read_text()
    worker = source[source.index("def stage2_worker_main"):]
    assert 'env["GENREC_STAGE2_EPOCHS"] = str(formal)' in worker
    entry = (REPO / "tools" / "stage2_runtime" / "run_workspace.py").read_text()
    assert "GENREC_STAGE2_EPOCHS" in entry
    assert "t.EPOCHS = int(_budget)" in entry


def test_worker_reads_the_single_card_contract_from_the_accepted_entry(tmp_path):
    server = _server()
    tree = tmp_path / "tree"
    (tree / "scripts").mkdir(parents=True)
    (tree / "train_rqvae.py").write_text("def main():\n    pass\n", encoding="utf-8")
    (tree / "scripts" / "run_stage2_formal.py").write_text(
        'SINGLE_GPU_ENV = "GENREC_SINGLE_GPU"\nimport train_rqvae\n', encoding="utf-8")
    entry, _ = server.tree_entrypoint(tree)
    assert entry == tree / "scripts" / "run_stage2_formal.py"
    assert server.stage2_supports_single_gpu(entry) is True
    source = (REPO / "tools" / "stage2_runtime" / "service.py").read_text()
    worker = source[source.index("def stage2_worker_main"):]
    assert "entry_check" in worker and "stage2_supports_single_gpu(entry_check" in worker


def test_declared_no_batch_entry_skips_only_the_batch_capture(tmp_path):
    server = _server()
    tree = tmp_path / "tree"
    (tree / "scripts").mkdir(parents=True)
    (tree / "train_rqvae.py").write_text("def main():\n    pass\n", encoding="utf-8")
    script = tree / "scripts" / "run_stage2_formal.py"
    script.write_text("import train_rqvae\n", encoding="utf-8")
    assert server.declared_no_batch_entry(tree) is False
    script.write_text("DETERMINISM_NO_BATCH_CAPTURE = True\nimport train_rqvae\n",
                      encoding="utf-8")
    assert server.declared_no_batch_entry(tree) is True
    first = {"first_batch_sha": None, "init_sha": "i",
             "epoch_loss_sha": "l", "sid_sha": "s"}
    compare = server.determinism_compare(first, dict(first), post_hoc=False, no_batch=True)
    assert compare == {"first_batch_sha": None, "init_sha": True,
                       "epoch_loss_sha": True, "sid_sha": True}
    assert server.determinism_gate_passed(compare, [0, 0]) is True
    plain = server.determinism_compare(first, dict(first), post_hoc=False, no_batch=False)
    assert plain["first_batch_sha"] is False
    assert server.determinism_gate_passed(plain, [0, 0]) is False
    # A missing optimizer capture is still a failure when only the batch is waived.
    lost = dict(first, init_sha=None)
    assert server.determinism_compare(lost, dict(lost), no_batch=True)["init_sha"] is False


def test_declared_scripts_entry_wins_over_a_runnable_trainer(tmp_path):
    """Issue #1028: a runnable trainer must not hide the tree's own N/A declaration."""
    server = _server()
    tree = tmp_path / "tree"
    (tree / "scripts").mkdir(parents=True)
    (tree / "train_rqvae.py").write_text(
        'def _launch_via_torchrun():\n    pass\n\nif __name__ == "__main__":\n'
        "    _launch_via_torchrun()\n    main()\n", encoding="utf-8")
    script = tree / "scripts" / "run_stage2_fit.py"
    script.write_text("import train_rqvae\n\nPOST_HOC_ENTRYPOINT = True\n"
                      "DETERMINISM_NO_BATCH_CAPTURE = True\n", encoding="utf-8")
    entry, _ = server.tree_entrypoint(tree)
    assert entry == script
    assert server.declared_post_hoc_entry(tree) is True
    assert server.declared_no_batch_entry(tree) is True
    first = {"first_batch_sha": None, "init_sha": None,
             "epoch_loss_sha": "l", "sid_sha": "s"}
    compare = server.determinism_compare(first, dict(first), post_hoc=True, no_batch=True)
    assert compare == {"first_batch_sha": None, "init_sha": None,
                       "epoch_loss_sha": True, "sid_sha": True}
    assert server.determinism_gate_passed(compare, [0, 0]) is True
    assert server.determinism_gate_passed(
        server.determinism_compare(first, dict(first, sid_sha="x"), post_hoc=True, no_batch=True),
        [0, 0]) is False


def test_undeclared_scripts_leave_a_runnable_trainer_as_the_entry(tmp_path):
    server = _server()
    tree = tmp_path / "tree"
    (tree / "scripts").mkdir(parents=True)
    (tree / "train_rqvae.py").write_text(
        'def _launch_via_torchrun():\n    pass\n\nif __name__ == "__main__":\n'
        "    _launch_via_torchrun()\n    main()\n", encoding="utf-8")
    (tree / "scripts" / "run_stage2_formal.py").write_text(
        "import train_rqvae\n", encoding="utf-8")
    entry, _ = server.tree_entrypoint(tree)
    assert entry == tree / "train_rqvae.py"
    assert server.declared_post_hoc_entry(tree) is False
    assert server.declared_no_batch_entry(tree) is False
