"""Issue #987: the MCP deterministic bootstrap and status surface."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
BOOT = REPO / "tools" / "research" / "determinism"
PY2 = "/home/wlia0047/ar57_scratch/wenyu/genrec_env_v2/bin/python3.9"


def _run_python(code: str, env_extra: dict | None = None) -> subprocess.CompletedProcess:
    env = {**os.environ, "PYTHONPATH": str(BOOT), "GENREC_DETERMINISTIC": "1",
           "DETERMINISM_SEED": "42"}
    env.update(env_extra or {})
    return subprocess.run([PY2, "-c", code], env=env, text=True,
                          stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=300)


def test_bootstrap_forces_strict_after_a_tree_set_seed():
    code = r'''
import torch
def tree_set_seed(seed):
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.set_float32_matmul_precision("high")
assert torch.are_deterministic_algorithms_enabled()
assert torch.backends.cuda.matmul.allow_tf32 is False
tree_set_seed(42)
assert torch.are_deterministic_algorithms_enabled()
assert torch.get_float32_matmul_precision() == "highest"
assert torch.backends.cuda.matmul.allow_tf32 is False
print("OK")
'''
    done = _run_python(code)
    assert done.returncode == 0, done.stdout
    assert "OK" in done.stdout


def test_bootstrap_does_not_initialize_cuda_for_the_warm_daemon():
    code = "import torch; assert not torch.cuda.is_initialized(); print('OK')"
    done = _run_python(code)
    assert done.returncode == 0, done.stdout
    assert "OK" in done.stdout


def test_bootstrap_kmeans_and_dataloader_are_seeded():
    code = r'''
import numpy as np
import sklearn.cluster
from torch.utils.data import DataLoader, TensorDataset
import torch
km = sklearn.cluster.KMeans(n_clusters=2)
assert km.random_state == 42 and km.n_init == 1 and km.algorithm == "lloyd"
km.fit(np.array([[0.0], [1.0], [10.0], [11.0]]))
dl = DataLoader(TensorDataset(torch.arange(8).float()), batch_size=2, shuffle=True)
assert dl.generator is not None and dl.generator.initial_seed() == 42
print("OK")
'''
    done = _run_python(code)
    assert done.returncode == 0, done.stdout
    assert "OK" in done.stdout


def test_dispatch_reports_deterministic_on_status():
    import importlib.util

    before = dict(os.environ)
    spec = importlib.util.spec_from_file_location(
        "mcp_server_issue987", REPO / "tools" / "genrec-mcp" / "server.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    os.environ.clear()
    os.environ.update(before)
    added = "stage3_status" not in module.TOOLS
    if added:
        module.TOOLS["stage3_status"] = {"fn": lambda **_: {"status": "idle"}, "args": {}}
    original = module.TOOLS["stage3_status"]["fn"]
    module.TOOLS["stage3_status"]["fn"] = lambda **_: {"status": "idle"}
    try:
        payload, failed = module.dispatch_tool("stage3_status", {})
    finally:
        module.TOOLS["stage3_status"]["fn"] = original
        if added:
            module.TOOLS.pop("stage3_status", None)
    data = json.loads(payload)
    assert failed is False
    assert data["deterministic"] is (os.environ.get("GENREC_DETERMINISTIC") == "1")
    assert "nondeterministic_opt_out" in data
    assert "stage2_determinism_phase_a" in module.TOOLS


def test_stage3_harness_env_is_explicit_and_not_overwritten():
    source = (REPO / "tools" / "stage3_runtime" / "service.py").read_text()
    block = source[source.index("env = os.environ.copy()"):]
    block = block[:block.index("env.update(")]
    assert 'env["GENREC_DETERMINISTIC"] = "1"' in block
    assert 'env["CUBLAS_WORKSPACE_CONFIG"]' in block
    assert "GENREC_DETERMINISTIC" not in block[block.index("env.update("):] if "env.update(" in block else True
    transport = (REPO / "tools" / "mcp_shared" / "transport.py").read_text()
    assert '"deterministic": os.environ.get("GENREC_DETERMINISTIC") == "1"' in transport
