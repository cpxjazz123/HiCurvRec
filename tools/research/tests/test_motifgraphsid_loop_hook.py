import json
import shutil
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
HOOK = ROOT / ".omp/extensions/motifgraphsid-iteration.ts"

RUNNER = r"""
const hook = (await import(process.env.HOOK_URI)).default;
const cwd = process.env.TARGET_CWD;
const handlers = {};
const pi = {
  setLabel() {},
  on(event, fn) { handlers[event] = fn; },
  registerCommand() {},
};
hook(pi);
const result = await handlers.session_stop({}, { cwd });
process.stdout.write(JSON.stringify(result ?? null));
"""


def run_session_stop(root: Path) -> object:
    env = dict(**__import__("os").environ)
    env["HOOK_URI"] = HOOK.as_uri()
    env["TARGET_CWD"] = str(root)
    proc = subprocess.run(
        ["bun", "-e", RUNNER],
        check=True,
        capture_output=True,
        text=True,
        timeout=30,
        env=env,
    )
    return json.loads(proc.stdout)


def make_root(tmp: Path, state: dict) -> Path:
    root = tmp / "repo"
    omp = root / ".omp"
    omp.mkdir(parents=True)
    (omp / "motifgraphsid-iteration-prompt.md").write_text(
        "iter {{iteration}}/{{cap}}\n{{previous_context}}", encoding="utf-8"
    )
    (omp / "motifgraphsid-loop-state.json").write_text(
        json.dumps(state), encoding="utf-8"
    )
    return root


def base_state(**overrides):
    state = {
        "schema": "motifgraphsid.loop_state/2",
        "enabled": True,
        "iteration": 161,
        "maxIterations": 200,
        "status": "continue",
        "pendingContinuation": False,
        "lastPromptAt": None,
        "lastCommit": None,
        "lastResult": None,
        "nextHypothesis": None,
        "decision": None,
        "history": [],
    }
    state.update(overrides)
    return state


def test_agent_written_done_cannot_stop_before_cap():
    tmp = Path(tempfile.mkdtemp(prefix="_hook_test_", dir=ROOT / "results/research/motifgraphsid"))
    try:
        root = make_root(tmp, base_state(status="done", iteration=161, maxIterations=200))
        result = run_session_stop(root)
        state = json.loads((root / ".omp/motifgraphsid-loop-state.json").read_text())
        assert result["decision"] == "block"
        assert "iter 162/200" in result["reason"]
        assert state["iteration"] == 162
        assert state["status"] == "continue"
        assert state["pendingContinuation"] is True
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_cap_and_explicit_off_stop_loop():
    tmp = Path(tempfile.mkdtemp(prefix="_hook_test_", dir=ROOT / "results/research/motifgraphsid"))
    try:
        capped = make_root(tmp / "capped", base_state(iteration=200, maxIterations=200))
        assert run_session_stop(capped) is None
        state = json.loads((capped / ".omp/motifgraphsid-loop-state.json").read_text())
        assert state["status"] == "done"
        assert state["pendingContinuation"] is False

        off = make_root(tmp / "off", base_state(enabled=False, status="continue"))
        assert run_session_stop(off) is None
        state = json.loads((off / ".omp/motifgraphsid-loop-state.json").read_text())
        assert state["status"] == "continue"
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
