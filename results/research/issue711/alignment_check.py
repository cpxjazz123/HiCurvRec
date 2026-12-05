"""Issue #711: direct squared-distance nearest-centroid evidence.

Run from the repository root with the Stage2 interpreter.  Exercises the VQ
layer counterexample, RQVAE.get_indices, real sklearn residual KMeans
assignment plus its next residual, swap/true-tie/ordinary cases, the full
candidate suite, and the three-layer save/reload binding regression.
"""
from __future__ import annotations

import copy
import hashlib
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn as nn

REPO = Path(__file__).resolve().parents[3]
TREE = REPO / "stage2_RQ-VAE/reproduce/TIGER_2018_drqk_rq"
TEST_DIR = TREE / "tests"
PY = "/home/wlia0047/ar57_scratch/wenyu/genrec_env_v2/bin/python3.9"
BASE = "e38ad98a33c2f0d82db96d34a1e806d39b048492"
sys.path.insert(0, str(TREE))
import drqk  # noqa: E402
from model import RQVAE, VQLayer  # noqa: E402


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


def cfg(layers: int = 1):
    return SimpleNamespace(hidden_sizes=(2,), codebook_num=layers,
                           codebook_size=tuple([2] * layers), codebook_dim=2,
                           dropout=0.0, beta=0.25, vq_type="vq", ema_decay=0.99,
                           fix_code_embs=False, sk_epsilon=0.003, sk_iters=50)


def centroids():
    return torch.tensor([[1.0, 2.0 ** -13], [1.0, 0.0]], dtype=torch.float32)


def direct(latent, centers):
    return (latent[:, None, :] - centers[None, :, :]).pow(2).sum(-1)


def old_expansion(latent, centers):
    return (latent.pow(2).sum(-1, keepdim=True)
            - 2 * latent @ centers.t()
            + centers.pow(2).sum(-1, keepdim=True).t())


def counterexample():
    layer = VQLayer(2, 2)
    layer.embed.weight.data.copy_(centroids())
    residual = torch.tensor([[1.0, 0.0]], dtype=torch.float32)
    new = layer._distances(residual)
    old = old_expansion(residual, layer.get_code_embs())
    ref = direct(residual, layer.get_code_embs())
    return {
        "name": "distance_counterexample",
        "input": "r=(1,0), c0=(1,2^-13), c1=(1,0) in float32",
        "reference": "direct squared differences [2^-26, 0], argmin=1",
        "candidate": f"old={old.tolist()[0]}; new={new.tolist()[0]}; old_idx={int(torch.argmin(old, -1))}; new_idx={int(torch.argmin(new, -1))}",
        "max_abs_error": max(float((new - ref).abs().max()),
                             abs(float(new[0, 0]) - 2.0 ** -26)),
        "threshold": 1e-12,
        "passed": (float(old[0, 0]) == 0.0 and float(old[0, 1]) == 0.0
                   and abs(float(new[0, 0]) - 2.0 ** -26) <= 1e-12
                   and float(new[0, 1]) == 0.0
                   and int(torch.argmin(old, -1)) == 0
                   and int(torch.argmin(new, -1)) == 1),
    }


def get_indices_counterexample():
    torch.manual_seed(1)
    model = RQVAE(cfg(1), in_dim=2).eval()
    model.encoder = nn.Identity()
    model.rq.vq_layers[0].embed.weight.data.copy_(centroids())
    residual = torch.tensor([[1.0, 0.0]], dtype=torch.float32)
    got = int(model.get_indices(residual)[0, 0])
    return {
        "name": "get_indices_counterexample",
        "input": "the same residual through the real RQVAE.get_indices path",
        "reference": "direct argmin selects centroid index 1",
        "candidate": f"get_indices={got}",
        "max_abs_error": 0.0 if got == 1 else 1.0,
        "threshold": 0.0,
        "passed": got == 1,
    }


def real_fit_assignment():
    torch.manual_seed(2)
    model = RQVAE(cfg(1), in_dim=2).eval()
    model.encoder = nn.Identity()
    embeddings = centroids()
    drqk.residual_kmeans_refit(model, embeddings, seed=42)
    centers = [layer.get_code_embs().detach().clone()
               for layer in model.rq.vq_layers]
    residual = embeddings.clone()
    expected = []
    residuals = []
    for center in centers:
        idx = torch.argmin(direct(residual, center), dim=-1)
        expected.append(idx)
        residual = residual - center[idx]
        residuals.append(residual.clone())
    expected_tokens = torch.stack(expected, dim=-1)
    got = model.get_indices(embeddings)
    old_idx = torch.argmin(old_expansion(embeddings, centers[0]), dim=-1)
    old_residual = embeddings - centers[0][old_idx]
    new_residual = residuals[0]
    return {
        "name": "real_kmeans_assignment_and_next_residual",
        "input": "real sklearn KMeans fit on r=(1,0) and c0=(1,2^-13), seed 42",
        "reference": "direct labels, then residual = r - selected centroid",
        "candidate": f"centers={[c.tolist() for c in centers]}; got={got.tolist()}; expected={expected_tokens.tolist()}; old_idx={old_idx.tolist()}; old_residual={old_residual.tolist()}; new_residual={new_residual.tolist()}",
        "max_abs_error": float((got - expected_tokens).abs().max())
        if got.shape == expected_tokens.shape else 1.0,
        "threshold": 0.0,
        "passed": (torch.equal(got, expected_tokens)
                   and not torch.equal(old_idx, expected[0])
                   and torch.equal(old_residual[1], torch.tensor([0.0, -2.0 ** -13]))
                   and torch.equal(new_residual, torch.zeros_like(new_residual))),
    }


def swap_tie_ordinary():
    layer = VQLayer(2, 2)
    layer.embed.weight.data.copy_(centroids().flip(0))
    r = torch.tensor([[1.0, 0.0]], dtype=torch.float32)
    swap = int(torch.argmin(layer._distances(r), -1))
    tie_layer = VQLayer(2, 2)
    tie_layer.embed.weight.data.copy_(torch.tensor([[1.0, 0.0], [1.0, 0.0]]))
    tie = int(torch.argmin(tie_layer._distances(r), -1))
    torch.manual_seed(3)
    normal = VQLayer(2, 2)
    normal.embed.weight.data.copy_(torch.tensor([[0.25, -0.5], [2.0, 1.5]]))
    samples = torch.randn(64, 2)
    got = torch.argmin(normal._distances(samples), -1)
    ref = torch.argmin(direct(samples, normal.get_code_embs()), -1)
    err = int((got != ref).sum())
    return {
        "name": "swap_true_tie_and_ordinary",
        "input": "swapped centroids, identical centroids, and 64 random non-boundary samples",
        "reference": "swap -> index 0; true tie -> first index 0; ordinary -> direct argmin",
        "candidate": f"swap={swap}; tie={tie}; ordinary mismatches={err}/64",
        "max_abs_error": float(err),
        "threshold": 0.0,
        "passed": swap == 0 and tie == 0 and err == 0,
    }


def run_test(selector: Path):
    proc = subprocess.run([PY, "-m", "pytest", str(selector.relative_to(REPO)), "-q"],
                          cwd=REPO, text=True, capture_output=True)
    tail = (proc.stdout + proc.stderr).strip().splitlines()[-1]
    return proc.returncode == 0, tail


def main() -> None:
    ok_suite, suite_tail = run_test(TEST_DIR)
    ok_binding, binding_tail = run_test(TEST_DIR / "test_drq_checkpoint_binding.py")
    behaviors = [counterexample(), get_indices_counterexample(),
                 real_fit_assignment(), swap_tie_ordinary(),
                 {
                     "name": "candidate_drq_suite",
                     "input": "full candidate suite including #707-#709 regressions",
                     "reference": "all tests pass",
                     "candidate": suite_tail,
                     "max_abs_error": 0.0,
                     "threshold": 0.0,
                     "passed": ok_suite,
                 },
                 {
                     "name": "three_layer_save_reload_binding",
                     "input": "Issue #707 binding test: 32 random 8-D items, three 4-way levels, seed 42",
                     "reference": "fitted centroids, residuals, hard indices and full SID reload exactly",
                     "candidate": binding_tail,
                     "max_abs_error": 0.0,
                     "threshold": 0.0,
                     "passed": ok_binding,
                 },
                 {
                     "name": "only_distances_and_new_test_changed",
                     "input": f"git diff {BASE}..HEAD under the candidate tree",
                     "reference": "only model/layers.py and the new nearest-distance test",
                     "candidate": ", ".join(git("diff", "--name-only", BASE, "HEAD", "--",
                                                "stage2_RQ-VAE/reproduce/TIGER_2018_drqk_rq").splitlines()),
                     "max_abs_error": 0.0,
                     "threshold": 0.0,
                     "passed": sorted(git("diff", "--name-only", BASE, "HEAD", "--",
                                          "stage2_RQ-VAE/reproduce/TIGER_2018_drqk_rq").splitlines())
                     == ["stage2_RQ-VAE/reproduce/TIGER_2018_drqk_rq/model/layers.py",
                         "stage2_RQ-VAE/reproduce/TIGER_2018_drqk_rq/tests/test_offline_nearest_squared.py"],
                 }]
    commit = git("log", "-1", "--format=%H", "--",
                 "stage2_RQ-VAE/reproduce/TIGER_2018_drqk_rq")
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
            "equations": "section 4.2: frozen representation, per-level KMeans, nearest centroid and residual",
        },
        "verdict": "ALIGNED" if all(b["passed"] for b in behaviors) else "MISALIGNED",
        "alignment": {"path": "paper", "behaviors": behaviors},
        "deviation": {},
        "gap": "",
        "checked_at": datetime.now(timezone.utc).isoformat(),
    }
    target = REPO / ("results/research/issue354/mechanism_evidence/TIGER_2018_drqk_rq/"
                     f"alignment/{commit[:12]}__noconfig__issue711.json")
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
