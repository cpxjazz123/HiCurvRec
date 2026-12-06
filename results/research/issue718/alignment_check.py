"""Issue #718: R3 initialization residuals use Eq. (5), not hard argmax.

The checker instruments the actual sklearn KMeans.fit calls made by
RQVAE.init_codebook, records each layer input, and compares later inputs with
an independent Top-K original-weight mixture recursion.  It also replays the
#717 forward/gradient/SID path.
"""
from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import sklearn.cluster
import torch
import torch.nn as nn
import torch.nn.functional as F

REPO = Path(__file__).resolve().parents[3]
TREE = REPO / "stage2_RQ-VAE/reproduce/TIGER_2018_r3_rq"
TEST_DIR = TREE / "tests"
PY = "/home/wlia0047/ar57_scratch/wenyu/genrec_env_v2/bin/python3.9"
BASE = "407ede4782ac322dc1365dbf9d307ce7b9bf947f"
sys.path.insert(0, str(TREE))
import r3  # noqa: E402
from model import RQVAE  # noqa: E402


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def source_digest(tree: Path) -> str:
    digest = hashlib.sha256()
    for path in sorted(p for p in tree.rglob("*.py")
                       if "__pycache__" not in p.parts and "tests" not in p.parts):
        digest.update(str(path.relative_to(tree)).encode("utf-8"))
        digest.update(b"\0")
        digest.update(bytes.fromhex(sha256(path)))
    return digest.hexdigest()


def git(*args: str) -> str:
    return subprocess.check_output(["git", "-C", str(REPO), *args], text=True).strip()


def cfg(layers=3):
    return SimpleNamespace(hidden_sizes=(4,), codebook_num=layers,
                           codebook_size=tuple([5] * layers), codebook_dim=3,
                           dropout=0.0, beta=0.25, vq_type="vq", ema_decay=0.99,
                           fix_code_embs=False, sk_epsilon=0.003, sk_iters=50)


def codes():
    return torch.tensor([[1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [1.0, -1.0, 0.0],
                         [0.0, 1.0, 0.0], [-1.0, 1.0, 0.0]], dtype=torch.float32)


def mix(weights, centers, k=4):
    values, indices = torch.topk(weights, min(k, centers.shape[0]), dim=-1)
    return (values.unsqueeze(-1) * centers[indices]).sum(1)


def reviewed_residual(residual, centers):
    weights = torch.softmax(
        F.normalize(residual, dim=-1) @ F.normalize(centers, dim=-1).t(), -1)
    return residual - mix(weights, centers)


class Spy:
    records = []
    original = None

    def __init__(self, *args, **kwargs):
        self.inner = Spy.original(*args, **kwargs)
        Spy.records.append(self)

    def fit(self, values):
        Spy.records.append(np.array(values, copy=True))
        return self.inner.fit(values)

    @property
    def cluster_centers_(self):
        return self.inner.cluster_centers_


def run_init(model, x):
    original = sklearn.cluster.KMeans
    Spy.original = original
    Spy.records = []
    sklearn.cluster.KMeans = Spy
    try:
        final = model.rq.init_codebook(x, torch.device("cpu"))
    finally:
        sklearn.cluster.KMeans = original
    inputs = [record for record in Spy.records if isinstance(record, np.ndarray)]
    return final, inputs


def init_checks():
    model = RQVAE(cfg(3), in_dim=3).eval()
    model.encoder = nn.Identity()
    model.rq.ref.data.copy_(torch.tensor([0.0, 0.0, 1.0]))
    x = codes()
    final, inputs = run_init(model, x)
    assert len(inputs) == 3
    first_centers = model.rq.vq_layers[0].get_code_embs().detach()
    centered = torch.allclose(torch.sort(first_centers, dim=0).values,
                              torch.sort(x, dim=0).values, atol=1e-6)
    residual = x
    errors = []
    old_zero = True
    for level in range(3):
        centers = model.rq.vq_layers[level].get_code_embs().detach()
        expected = reviewed_residual(residual, centers)
        if level < 2:
            errors.append(float(np.abs(inputs[level + 1] - expected.numpy()).max()))
        weights = torch.softmax(
            F.normalize(residual, dim=-1) @ F.normalize(centers, dim=-1).t(), -1)
        old = residual - centers[weights.argmax(-1)]
        old_zero = old_zero and bool((old.abs().max() == 0))
        residual = expected
    final_err = float((final - residual).abs().max())
    return {
        "name": "actual_init_inputs_use_topk_residual",
        "input": "five 3-D points equal to the first KMeans centers, three levels",
        "reference": "KMeans.fit inputs: e0 first, then e - TopK original-weight mixture",
        "candidate": f"layer2/3 input errors={errors}; final residual error={final_err:.3e}; first centers match code set={centered}; hard residual all zero={old_zero}",
        "max_abs_error": max(errors + [final_err]),
        "threshold": 1e-6,
        "passed": centered and old_zero and max(errors + [final_err]) <= 1e-6,
    }


def forward_regression():
    torch.manual_seed(5)
    model = RQVAE(cfg(3), in_dim=3)
    model.encoder = nn.Identity()
    model.rq.ref.data.copy_(torch.tensor([0.0, 0.0, 1.0]))
    z = torch.tensor([[1.0, 0.0, 0.0], [0.2, 0.8, 0.0]], dtype=torch.float32)
    cumulative, _, _, tokens = model.rq(z)
    reference = z
    ref_tokens = []
    for layer in model.rq.vq_layers:
        centers = layer.get_code_embs()
        weights = torch.softmax(
            F.normalize(reference, dim=-1) @ F.normalize(centers, dim=-1).t(), -1)
        picked = mix(weights, centers)
        ref_tokens.append(weights.argmax(-1))
        reference = reference - picked
    ref_tokens = torch.stack(ref_tokens, -1)
    cumulative_ref = z - reference
    err = float((cumulative - cumulative_ref).abs().max())
    clone = RQVAE(cfg(3), in_dim=3).eval()
    clone.encoder = nn.Identity()
    clone.load_state_dict(model.state_dict())
    reload_ok = torch.equal(clone.get_indices(z), tokens)
    return {
        "name": "forward_and_reload_regression",
        "input": "two 3-D residuals, three levels, K=4",
        "reference": "independent Eq. (5) recursion and exact reload SID",
        "candidate": f"cumulative error={err:.3e}; tokens={tokens.tolist()}; reload_equal={reload_ok}",
        "max_abs_error": err,
        "threshold": 1e-7,
        "passed": err <= 1e-7 and torch.equal(tokens, ref_tokens) and reload_ok,
    }


def suite():
    proc = subprocess.run([PY, "-m", "pytest", str(TEST_DIR.relative_to(REPO)), "-q"],
                          cwd=REPO, text=True, capture_output=True)
    tail = (proc.stdout + proc.stderr).strip().splitlines()[-1]
    return {
        "name": "candidate_r3_suite",
        "input": "full candidate suite including #717 regression",
        "reference": "all tests pass",
        "candidate": tail,
        "max_abs_error": 0.0,
        "threshold": 0.0,
        "passed": proc.returncode == 0,
    }


def main() -> None:
    changed = sorted(git("diff", "--name-only", BASE, "HEAD", "--",
                         "stage2_RQ-VAE/reproduce/TIGER_2018_r3_rq").splitlines())
    behaviors = [init_checks(), forward_regression(), suite()]
    commit = git("log", "-1", "--format=%H", "--", "stage2_RQ-VAE/reproduce/TIGER_2018_r3_rq")
    payload = {
        "candidate": {
            "arm": "TIGER_2018_r3_rq",
            "tree": "stage2_RQ-VAE/reproduce/TIGER_2018_r3_rq",
            "commit": commit,
            "source_digest": source_digest(TREE),
            "config_sha256": None,
            "config": {},
            "config_path": "",
        },
        "reference": {
            "id": "arXiv:2604.11440v3",
            "artifacts": [
                {"path": "reprodce_data/md/07_R3-VAE.md",
                 "sha256": sha256(REPO / "reprodce_data/md/07_R3-VAE.md")},
                {"path": "reprodce_data/SOURCES.md",
                 "sha256": sha256(REPO / "reprodce_data/SOURCES.md")},
            ],
            "equations": "section 3.3.1-3.3.3 equations (3)-(7): later KMeans sees the Eq5 residual",
        },
        "verdict": "ALIGNED" if all(b["passed"] for b in behaviors) else "MISALIGNED",
        "alignment": {"path": "paper", "behaviors": behaviors},
        "deviation": {},
        "gap": "",
        "changed_files": changed,
        "checked_at": datetime.now(timezone.utc).isoformat(),
    }
    target = REPO / ("results/research/issue354/mechanism_evidence/TIGER_2018_r3_rq/"
                     f"alignment/{commit[:12]}__noconfig__issue718.json")
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(payload, indent=1) + "\n")
    print(f"commit={commit}")
    print(f"source_digest={payload['candidate']['source_digest']}")
    for b in behaviors:
        print(("PASS " if b["passed"] else "FAIL ") + b["name"] + ": " + str(b["candidate"]))
    print(f"verdict={payload['verdict']}")
    print(f"evidence={target.relative_to(REPO)}")


if __name__ == "__main__":
    main()
