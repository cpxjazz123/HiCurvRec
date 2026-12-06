"""Issue #717: R3 Eq. (5) top-K original-weight mixture evidence.

Run from the repository root with the Stage2 interpreter.  The reference
recursion below uses only the paper equations and torch topk/softmax; it never
calls the candidate quantizer to produce its expected values.
"""
from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn as nn
import torch.nn.functional as F

REPO = Path(__file__).resolve().parents[3]
TREE = REPO / "stage2_RQ-VAE/reproduce/TIGER_2018_r3_rq"
TEST_DIR = TREE / "tests"
PY = "/home/wlia0047/ar57_scratch/wenyu/genrec_env_v2/bin/python3.9"
BASE = "e09962af3b99e7056edde76ebe0d0a4bf7c36e9b"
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


def cfg(layers=1, size=5):
    return SimpleNamespace(hidden_sizes=(4,), codebook_num=layers,
                           codebook_size=tuple([size] * layers), codebook_dim=2,
                           dropout=0.0, beta=0.25, vq_type="vq", ema_decay=0.99,
                           fix_code_embs=False, sk_epsilon=0.003, sk_iters=50)


def codes5():
    return torch.tensor([[1.0, 0.0], [1.0, 1.0], [1.0, -1.0],
                         [0.0, 1.0], [-1.0, 1.0]], dtype=torch.float32)


def mix(weights, codes, k=4):
    k = min(int(k), int(codes.shape[0]))
    values, indices = torch.topk(weights, k, dim=-1)
    return (values.unsqueeze(-1) * codes[indices]).sum(dim=1)


def reference(model, z):
    ref = model.rq.ref
    residual = z - ((z * ref).sum(-1, keepdim=True) / ref.pow(2).sum()) * ref.unsqueeze(0)
    cumulative = z - residual
    tokens, residuals = [], []
    for layer in model.rq.vq_layers:
        codes = layer.get_code_embs()
        weights = torch.softmax(F.normalize(residual, dim=-1) @ F.normalize(codes, dim=-1).t(), -1)
        picked = mix(weights, codes, r3.TOP_K)
        tokens.append(weights.argmax(-1))
        cumulative = cumulative + picked
        residual = residual - picked
        residuals.append(residual)
    return cumulative, torch.stack(tokens, -1), residuals


def counterexample():
    model = RQVAE(cfg(1, 5), in_dim=2).eval()
    model.encoder = nn.Identity()
    model.rq.ref.data.copy_(torch.tensor([0.0, 1.0]))
    model.rq.vq_layers[0].embed.weight.data.copy_(codes5())
    z = torch.tensor([[1.0, 0.0]], dtype=torch.float32)
    cumulative, _, _, tokens = model.rq(z)
    expected, ref_tokens, _ = reference(model, z)
    codes = model.rq.vq_layers[0].get_code_embs()
    weights = torch.softmax(F.normalize(z, dim=-1) @ F.normalize(codes, dim=-1).t(), -1)
    old = weights @ codes
    diff = float((old - cumulative).abs().max())
    err = float((cumulative - expected).abs().max())
    return {
        "name": "five_code_counterexample",
        "input": "r=(1,0), codes (1,0),(1,1),(1,-1),(0,1),(-1,1), K=4",
        "reference": "full softmax denominator; mix only the four largest original weights",
        "candidate": f"old-vs-new max={diff:.6f}; reference error={err:.3e}; fifth weight={float(weights[0,4]):.6f}; tokens={tokens.tolist()}",
        "max_abs_error": err,
        "threshold": 1e-7,
        "passed": err <= 1e-7 and diff > 1e-6 and tokens.tolist() == [[0]]
        and torch.equal(tokens, ref_tokens),
    }


def three_layers():
    torch.manual_seed(1)
    model = RQVAE(cfg(3, 5), in_dim=2).eval()
    model.encoder = nn.Identity()
    model.rq.ref.data.copy_(torch.tensor([0.0, 1.0]))
    for layer in model.rq.vq_layers:
        layer.embed.weight.data.copy_(codes5())
    z = torch.tensor([[1.0, 0.0], [0.2, 0.8]], dtype=torch.float32)
    cumulative, _, _, tokens = model.rq(z)
    expected, ref_tokens, residuals = reference(model, z)
    err = float((cumulative - expected).abs().max())
    return {
        "name": "three_layer_real_forward_and_get_indices",
        "input": "two 2-D residuals through the real R3 quantizer, three 5-code levels, K=4",
        "reference": "independent Eq. (3)-(5) recursion, original top-K weights and residual subtraction",
        "candidate": f"cumulative error={err:.3e}; tokens={tokens.tolist()}; last residual={residuals[-1].tolist()}",
        "max_abs_error": err,
        "threshold": 1e-7,
        "passed": err <= 1e-7 and torch.equal(tokens, ref_tokens)
        and torch.equal(model.get_indices(z), ref_tokens),
    }


def gradients():
    torch.manual_seed(2)
    model = RQVAE(cfg(1, 5), in_dim=2)
    model.encoder = nn.Identity()
    model.rq.ref.data.copy_(torch.tensor([0.0, 1.0]))
    model.rq.vq_layers[0].embed.weight.data.copy_(codes5())
    z = torch.tensor([[1.0, 0.0]], dtype=torch.float32)
    upstream = torch.tensor([[0.3, -0.7]], dtype=torch.float32)
    cumulative, _, _, _ = model.rq(z)
    (cumulative * upstream).sum().backward()
    got_ref = model.rq.ref.grad.clone()
    got_codes = model.rq.vq_layers[0].embed.weight.grad.clone()

    ref_model = RQVAE(cfg(1, 5), in_dim=2)
    ref_model.encoder = nn.Identity()
    ref_model.rq.ref.data.copy_(torch.tensor([0.0, 1.0]))
    ref_model.rq.vq_layers[0].embed.weight.data.copy_(codes5())
    ref_cumulative, _, _ = reference(ref_model, z)
    (ref_cumulative * upstream).sum().backward()
    err = max(float((got_ref - ref_model.rq.ref.grad).abs().max()),
              float((got_codes - ref_model.rq.vq_layers[0].embed.weight.grad).abs().max()))
    unselected = float(got_codes[4].abs().sum())
    return {
        "name": "topk_and_denominator_gradients",
        "input": "the five-code layer and a fixed upstream gradient",
        "reference": "independent top-K mixture: selected rows plus denominator-only fifth row",
        "candidate": f"max gradient error={err:.3e}; discarded row gradient norm={unselected:.6f}",
        "max_abs_error": err,
        "threshold": 1e-6,
        "passed": err <= 1e-6 and unselected > 0,
    }


def degenerate_and_tie():
    torch.manual_seed(3)
    model = RQVAE(cfg(1, 3), in_dim=2).eval()
    model.encoder = nn.Identity()
    model.rq.ref.data.copy_(torch.tensor([0.0, 1.0]))
    model.rq.vq_layers[0].embed.weight.data.copy_(codes5()[:3])
    z = torch.tensor([[1.0, 0.0]], dtype=torch.float32)
    cumulative, _, _, tokens = model.rq(z)
    expected, ref_tokens, _ = reference(model, z)
    tie_model = RQVAE(cfg(1, 2), in_dim=2).eval()
    tie_model.encoder = nn.Identity()
    tie_model.rq.ref.data.copy_(torch.tensor([0.0, 1.0]))
    tie = torch.tensor([[1.0, 0.0], [1.0, 0.0]], dtype=torch.float32)
    tie_model.rq.vq_layers[0].embed.weight.data.copy_(tie)
    tie_cumulative, _, _, tie_tokens = tie_model.rq(z)
    tie_expected, _, _ = reference(tie_model, z)
    err = max(float((cumulative - expected).abs().max()),
              float((tie_cumulative - tie_expected).abs().max()))
    return {
        "name": "k_equals_codebook_and_true_tie",
        "input": "three-code layer (K=4 covers all rows) and two identical codes",
        "reference": "degenerate K=M is the full mixture; true tie keeps the first hard index",
        "candidate": f"max error={err:.3e}; tokens={tokens.tolist()}; tie tokens={tie_tokens.tolist()}",
        "max_abs_error": err,
        "threshold": 1e-7,
        "passed": err <= 1e-7 and torch.equal(tokens, ref_tokens)
        and tie_tokens.tolist() == [[0]],
    }


def reload():
    torch.manual_seed(4)
    model = RQVAE(cfg(3, 5), in_dim=2).eval()
    model.encoder = nn.Identity()
    z = torch.tensor([[1.0, 0.0], [0.2, 0.8]], dtype=torch.float32)
    tokens = model.get_indices(z)
    clone = RQVAE(cfg(3, 5), in_dim=2).eval()
    clone.encoder = nn.Identity()
    clone.load_state_dict(model.state_dict())
    return {
        "name": "save_reload_sid",
        "input": "three-level R3 state dict reloaded into a fresh model",
        "reference": "hard SID exact after reload",
        "candidate": f"tokens={tokens.tolist()}; reload_equal={torch.equal(clone.get_indices(z), tokens)}",
        "max_abs_error": 0.0 if torch.equal(clone.get_indices(z), tokens) else 1.0,
        "threshold": 0.0,
        "passed": torch.equal(clone.get_indices(z), tokens),
    }


def suite():
    proc = subprocess.run([PY, "-m", "pytest", str(TEST_DIR.relative_to(REPO)), "-q"],
                          cwd=REPO, text=True, capture_output=True)
    tail = (proc.stdout + proc.stderr).strip().splitlines()[-1]
    return {
        "name": "candidate_r3_suite",
        "input": "full candidate suite",
        "reference": "all tests pass",
        "candidate": tail,
        "max_abs_error": 0.0,
        "threshold": 0.0,
        "passed": proc.returncode == 0,
    }


def main() -> None:
    ref_md = REPO / "reprodce_data/md/07_R3-VAE.md"
    ref_sources = REPO / "reprodce_data/SOURCES.md"
    changed = sorted(git("diff", "--name-only", BASE, "HEAD", "--",
                         "stage2_RQ-VAE/reproduce/TIGER_2018_r3_rq").splitlines())
    behaviors = [counterexample(), three_layers(), gradients(), degenerate_and_tie(),
                 reload(), suite()]
    commit = git("log", "-1", "--format=%H", "--",
                 "stage2_RQ-VAE/reproduce/TIGER_2018_r3_rq")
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
                {"path": "reprodce_data/md/07_R3-VAE.md", "sha256": sha256(ref_md)},
                {"path": "reprodce_data/SOURCES.md", "sha256": sha256(ref_sources)},
            ],
            "equations": "section 3.3 equations (3)-(5): full softmax denominator, top-K original weights",
        },
        "verdict": "ALIGNED" if all(b["passed"] for b in behaviors) else "MISALIGNED",
        "alignment": {"path": "paper", "behaviors": behaviors},
        "deviation": {},
        "gap": "",
        "changed_files": changed,
        "checked_at": datetime.now(timezone.utc).isoformat(),
    }
    target = REPO / ("results/research/issue354/mechanism_evidence/TIGER_2018_r3_rq/"
                     f"alignment/{commit[:12]}__noconfig__issue717.json")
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
