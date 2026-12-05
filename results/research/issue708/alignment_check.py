"""Issue #708: DRQ Eq. (2) per-item squared L2 evidence.

Run from the repository root with the Stage2 interpreter.  Exercises the loss
helper used by the real continuous loop, its direct and parameter gradients,
equal-sized chunk accumulation, the full candidate suite, and the #707
endpoint save/reload regression.
"""
from __future__ import annotations

import copy
import hashlib
import importlib.util
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn.functional as F

REPO = Path(__file__).resolve().parents[3]
TREE = REPO / "stage2_RQ-VAE/reproduce/TIGER_2018_drqk_rq"
TEST = TREE / "tests/test_continuous_l2.py"
PY = "/home/wlia0047/ar57_scratch/wenyu/genrec_env_v2/bin/python3.9"
BASE = "c8bc2dd6adb9545d2e7a574ff2317dd17ead4017"
sys.path.insert(0, str(TREE))
import drqk  # noqa: E402
import train_rqvae  # noqa: E402
from model import RQVAE  # noqa: E402


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def source_digest(tree: Path) -> str:
    digest = hashlib.sha256()
    files = sorted(p for p in tree.rglob("*.py")
                   if "__pycache__" not in p.parts and "tests" not in p.parts)
    config = tree / "config/train_config.json"
    if config.is_file():
        files.append(config)
    for path in files:
        digest.update(str(path.relative_to(tree)).encode("utf-8"))
        digest.update(b"\0")
        digest.update(bytes.fromhex(sha256(path)))
    return digest.hexdigest()


def git(*args: str) -> str:
    return subprocess.check_output(["git", "-C", str(REPO), *args], text=True).strip()


def reference(reconstructed, target):
    squared = (reconstructed - target).pow(2)
    if squared.dim() > 1:
        squared = squared.flatten(1).sum(dim=-1)
    return squared.mean()


def cfg():
    return SimpleNamespace(hidden_sizes=(8,), codebook_num=3, codebook_size=(4, 4, 4),
                           codebook_dim=4, dropout=0.0, beta=0.25, vq_type="vq",
                           ema_decay=0.99, fix_code_embs=False, sk_epsilon=0.003,
                           sk_iters=50)


def values_behavior():
    example = torch.tensor([[1.0, 2.0, 2.0], [0.0, 0.0, 0.0]], dtype=torch.float64)
    target = torch.zeros_like(example)
    got = float(train_rqvae.continuous_reconstruction_loss(example, target))
    old = float(F.mse_loss(example, target))
    ref = float(reference(example, target))
    torch.manual_seed(1)
    other_target = torch.randn(5, 7, dtype=torch.float64)
    other = torch.randn(5, 7, dtype=torch.float64)
    other_got = float(train_rqvae.continuous_reconstruction_loss(other, other_target))
    other_ref = float(reference(other, other_target))
    zero = float(train_rqvae.continuous_reconstruction_loss(other, other.clone()))
    max_err = max(abs(got - 4.5), abs(ref - 4.5), abs(got - old * 3),
                  abs(other_got - other_ref), zero)
    return {
        "name": "equation2_per_item_squared_l2",
        "input": "the 3-D counterexample (errors [1,2,2] and [0,0,0]), a 5x7 pair, and a zero-error control",
        "reference": "paper Eq. (2): mean over items of ||x-D(E(x))||_2^2 = 4.5 for the counterexample, 0 for identical",
        "candidate": f"new={got:.12g}; old_mse={old:.12g}; old*3={old * 3:.12g}; 5x7 error={abs(other_got - other_ref):.3e}; zero={zero:.3e}",
        "max_abs_error": max_err,
        "threshold": 1e-12,
        "passed": max_err <= 1e-12,
        "example_new": got,
        "example_old_mse": old,
        "dimension": 3,
    }


def gradient_behavior():
    torch.manual_seed(2)
    target = torch.randn(5, 7, dtype=torch.float64)
    leaf = torch.randn(5, 7, dtype=torch.float64, requires_grad=True)
    loss = train_rqvae.continuous_reconstruction_loss(leaf, target)
    loss.backward()
    got = leaf.grad.clone()
    ref_leaf = leaf.detach().clone().requires_grad_(True)
    ref_loss = reference(ref_leaf, target)
    ref_loss.backward()
    old_leaf = leaf.detach().clone().requires_grad_(True)
    F.mse_loss(old_leaf, target).backward()
    err = float((got - ref_leaf.grad).abs().max())
    scaled_old_err = float((old_leaf.grad * 7 - ref_leaf.grad).abs().max())
    old_gap = float((old_leaf.grad - ref_leaf.grad).abs().max())
    passed = err <= 1e-12 and scaled_old_err <= 1e-12 and old_gap > 1e-6
    return {
        "name": "equation2_direct_gradient_not_scaled_by_dimension",
        "input": "5x7 float64 reconstruction leaf and target, fixed seed 2",
        "reference": "d/dy mean_i sum_j (y_ij - x_ij)^2; the old MSE gradient is exactly 1/d of it",
        "candidate": f"gradient error={err:.3e}; old_gradient*7 error={scaled_old_err:.3e}; old_gradient gap={old_gap:.3e}",
        "max_abs_error": max(err, scaled_old_err),
        "threshold": 1e-12,
        "passed": passed,
        "dimension": 7,
    }


def real_path_behavior():
    torch.manual_seed(3)
    model = RQVAE(cfg(), in_dim=8).eval()
    batch = torch.randn(16, 8)
    reconstructed = drqk.continuous_reconstruction(model, batch)
    loss = train_rqvae.continuous_reconstruction_loss(reconstructed, batch)
    ref = reference(reconstructed, batch)
    err = abs(float(loss) - float(ref))
    loss.backward()
    rq_grads = [p.grad for layer in model.rq.vq_layers for p in layer.parameters()]
    leak = any(g is not None and float(g.abs().sum()) > 0 for g in rq_grads)
    enc = sum(float(p.grad.abs().sum()) for p in model.encoder.parameters()
              if p.grad is not None)
    dec = sum(float(p.grad.abs().sum()) for p in model.decoder.parameters()
              if p.grad is not None)
    passed = err <= 1e-6 and not leak and enc > 0 and dec > 0
    return {
        "name": "real_continuous_path_uses_equation2",
        "input": "16 random 8-D items through decoder(encoder(x)) from the candidate model",
        "reference": "per-item squared L2 mean; encoder/decoder gradients nonzero, RQ stack none",
        "candidate": f"loss error={err:.3e}; encoder grad={enc:.6f}; decoder grad={dec:.6f}; RQ leak={leak}",
        "max_abs_error": err,
        "threshold": 1e-6,
        "passed": passed,
        "encoder_grad": enc,
        "decoder_grad": dec,
        "rq_grad_leak": leak,
    }


def chunk_behavior():
    torch.manual_seed(4)
    base = RQVAE(cfg(), in_dim=8).eval()
    batch = torch.randn(4, 8)
    single = copy.deepcopy(base)
    full = train_rqvae.continuous_reconstruction_loss(
        drqk.continuous_reconstruction(single, batch), batch)
    full.backward()
    expected = {n: p.grad.clone() for n, p in single.named_parameters()
                if p.grad is not None}
    chunked = copy.deepcopy(base)
    chunks = 2
    for chunk in batch.split(2):
        loss = train_rqvae.continuous_reconstruction_loss(
            drqk.continuous_reconstruction(chunked, chunk), chunk)
        (loss / chunks).backward()
    got = {n: p.grad.clone() for n, p in chunked.named_parameters()
           if p.grad is not None}
    err = max(float((got[n] - expected[n]).abs().max()) for n in expected)
    return {
        "name": "equal_sized_chunks_match_single_batch",
        "input": "4 items split into two equal 2-item chunks",
        "reference": "the real loop's loss/n_chunks accumulation equals the single-batch gradient",
        "candidate": f"max parameter-gradient difference={err:.3e}",
        "max_abs_error": err,
        "threshold": 1e-6,
        "passed": err <= 1e-6 and set(got) == set(expected),
    }


def run_suite():
    proc = subprocess.run([PY, "-m", "pytest", str(TEST.parent.relative_to(REPO)), "-q"],
                          cwd=REPO, text=True, capture_output=True)
    tail = (proc.stdout + proc.stderr).strip().splitlines()[-1]
    return {
        "name": "candidate_drq_suite",
        "input": "full candidate test suite from the repository root",
        "reference": "all tests pass",
        "candidate": tail,
        "max_abs_error": 0.0,
        "threshold": 0.0,
        "passed": proc.returncode == 0,
        "command": f"{PY} -m pytest {TEST.parent.relative_to(REPO)} -q (cwd=repo root)",
    }


def endpoint_regression():
    test = TREE / "tests/test_drq_checkpoint_binding.py"
    proc = subprocess.run([PY, "-m", "pytest", str(test.relative_to(REPO)), "-q"],
                          cwd=REPO, text=True, capture_output=True)
    output = proc.stdout + proc.stderr
    tail = output.strip().splitlines()[-1]
    return {
        "name": "endpoint_checkpoint_export_regression",
        "input": "Issue #707 binding test: 32 random 8-D items, three 4-way residual KMeans levels, seed 42",
        "reference": "checkpoint equals the fitted memory codebooks and reload reproduces exported SID",
        "candidate": tail,
        "max_abs_error": 0.0 if proc.returncode == 0 else 1.0,
        "threshold": 0.0,
        "passed": proc.returncode == 0,
        "command": f"{PY} -m pytest {test.relative_to(REPO)} -q (cwd=repo root)",
    }


def main() -> None:
    behaviors = [values_behavior(), gradient_behavior(), real_path_behavior(),
                 chunk_behavior(), run_suite(), endpoint_regression()]
    commit = git("log", "-1", "--format=%H", "--",
                 "stage2_RQ-VAE/reproduce/TIGER_2018_drqk_rq")
    changed = [line for line in git("diff", "--name-only", BASE, "HEAD", "--",
                                    "stage2_RQ-VAE/reproduce/TIGER_2018_drqk_rq").splitlines()
               if line]
    payload = {
        "candidate": {
            "arm": "TIGER_2018_drqk_rq",
            "tree": "stage2_RQ-VAE/reproduce/TIGER_2018_drqk_rq",
            "commit": commit,
            "source_digest": source_digest(TREE),
            "config_sha256": None,
            "config": {},
            "config_path": "",
        },
        "reference": {
            "id": "arXiv:2606.01844v1",
            "artifacts": [
                {"path": "reprodce_data/md/06_DRQ.md",
                 "sha256": sha256(REPO / "reprodce_data/md/06_DRQ.md")},
                {"path": "reprodce_data/SOURCES.md",
                 "sha256": sha256(REPO / "reprodce_data/SOURCES.md")},
            ],
            "equations": "section 4 Eq. (2): E||x - D(E(x))||_2^2; base lambda=0",
        },
        "verdict": "ALIGNED" if all(b["passed"] for b in behaviors) else "MISALIGNED",
        "alignment": {"path": "paper", "behaviors": behaviors},
        "deviation": {},
        "gap": "",
        "changed_files": changed,
        "checked_at": datetime.now(timezone.utc).isoformat(),
    }
    target = REPO / ("results/research/issue354/mechanism_evidence/TIGER_2018_drqk_rq/"
                     f"alignment/{commit[:12]}__noconfig__issue708.json")
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(payload, indent=1) + "\n")
    print(f"commit={commit}")
    print(f"source_digest={payload['candidate']['source_digest']}")
    for b in behaviors:
        print(("PASS " if b["passed"] else "FAIL ") + b["name"] + ": " + b["candidate"])
    print(f"verdict={payload['verdict']}")
    print(f"evidence={target.relative_to(REPO)}")


if __name__ == "__main__":
    main()
