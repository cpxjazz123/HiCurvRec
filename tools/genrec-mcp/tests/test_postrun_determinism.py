"""Issue #988: post-run determinism smoke for Stage2 and Stage3."""
from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
PY3 = sys.executable


def _server():
    before = dict(os.environ)
    spec = importlib.util.spec_from_file_location(
        "mcp_server_issue988", REPO / "tools" / "genrec-mcp" / "server.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    # Importing the server installs the deterministic env; tests must not leak it
    # into our own subprocesses (sitecustomize would import torch in every child).
    os.environ.clear()
    os.environ.update(before)
    return module


def test_stage2_postrun_probe_is_attached_without_changing_completion(tmp_path, monkeypatch):
    server = _server()
    seen = {}

    def fake_probe(source, out_root, seed, epochs):
        seen.update(source=source, out_root=out_root, seed=seed, epochs=epochs)
        return {"status": "passed", "seed": seed, "epochs": epochs,
                "compare": {"sid_sha": True}, "runs": []}

    monkeypatch.setattr(server, "run_stage2_determinism_probe", fake_probe)
    result = server.stage2_postrun_determinism(tmp_path / "src", "run123", True)
    assert result["status"] == "passed"
    assert seen["source"] == tmp_path / "src"
    assert seen["out_root"].parts[-2:] == ("postrun", "run123")
    assert (seen["seed"], seen["epochs"]) == (42, 10)
    assert server.stage2_postrun_determinism(tmp_path / "src", "run123", False) is None

    def broken(*args, **kwargs):
        raise RuntimeError("probe broke")

    monkeypatch.setattr(server, "run_stage2_determinism_probe", broken)
    failed = server.stage2_postrun_determinism(tmp_path / "src", "run123", True)
    assert failed["status"] == "failed" and "probe broke" in failed["error"]

    source = (REPO / "tools" / "genrec-mcp" / "server.py").read_text()
    assert '"postrun_determinism": postrun' in source
    assert "postrun_determinism=postrun" in source


def test_stage3_probe_harness_is_two_epoch_scratch(tmp_path, monkeypatch):
    server = _server()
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


def test_stage3_status_reads_postrun_file(tmp_path, monkeypatch):
    server = _server()
    monkeypatch.setattr(server, "RESULT3_ROOT", tmp_path)
    payload = {"status": "passed", "compare": {"checkpoint_sha": True}}
    target = tmp_path / "ARM_V" / "postrun_determinism.json"
    target.parent.mkdir(parents=True)
    target.write_text(json.dumps(payload))
    assert server.read_stage3_postrun("ARM_V") == payload
    assert server.read_stage3_postrun("MISSING") is None
    assert server.stage3_postrun_path("ARM_V") == target


def _fake_harness(path: Path) -> None:
    path.write_text(
        "import os, pathlib\n"
        "root = pathlib.Path(os.environ['GENREC_DET_PROBE_OUT'])\n"
        "(root / 'logs').mkdir(parents=True, exist_ok=True)\n"
        "(root / 'ckpt').mkdir(parents=True, exist_ok=True)\n"
        "(root / 'logs' / 'training_metrics.jsonl').write_text("
        "'{\"event\": \"train\", \"epoch\": 1, \"loss\": 1.0}\\n')\n"
        "(root / 'ckpt' / 'rqvae_best.pth').write_bytes(b'weights')\n")


def _run_checker(tmp_path: Path, with_final: bool) -> dict:
    variant = "ARM_V"
    result_root = tmp_path / "results"
    (result_root / variant).mkdir(parents=True)
    if with_final:
        final = result_root / variant / "test_final.json"
        final.write_text("{}")
        os.utime(final, (time.time(), time.time()))
    harness = tmp_path / "harness.py"
    _fake_harness(harness)
    out = tmp_path / "postrun_determinism.json"
    cmd = [PY3, str(REPO / "tools" / "genrec-mcp" / "stage3_postrun_checker.py"),
           "--pid", "999999", "--variant", variant, "--sid", "/data/item_sids.json",
           "--launched-at", repr(time.time() - 10), "--harness", str(harness),
           "--out", str(out), "--probe-root", str(tmp_path / "probes" / variant),
           "--result-root", str(result_root), "--wait-seconds", "1",
           "--probe-timeout", "60"]
    done = subprocess.run(cmd, text=True, stdout=subprocess.PIPE,
                          stderr=subprocess.STDOUT, timeout=120)
    assert done.returncode == 0, done.stdout
    return json.loads(out.read_text())


def test_stage3_checker_passes_on_identical_short_probes(tmp_path):
    payload = _run_checker(tmp_path, with_final=True)
    assert payload["status"] == "passed", payload
    assert payload["compare"] == {"epoch_loss_sha": True, "checkpoint_sha": True}
    assert [run["exit_code"] for run in payload["runs"]] == [0, 0]


def test_stage3_checker_skips_without_this_launch_test_final(tmp_path):
    payload = _run_checker(tmp_path, with_final=False)
    assert payload["status"] == "skipped"
    assert "test_final" in payload["reason"]
