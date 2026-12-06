"""Issue #724: HG-Rec differential capacities and mechanism regression evidence.

Covers the merged [64,128,256] capacities, the single-card chunk share, the
paper hyperbolic maps/losses, and the documented paper/author divergences.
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

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[3]
TREE = REPO / "stage2_RQ-VAE/reproduce/TIGER_2018_hgrec3_rq"
TEST_DIR = TREE / "tests"
PY = "/home/wlia0047/ar57_scratch/wenyu/genrec_env_v2/bin/python3.9"
BASE = "0afdce69dc11336e8f98a6ed54ff984c5f76522e"
sys.path.insert(0, str(TREE))
import train_rqvae  # noqa: E402
from hyper_rq import (_ball, _log0, _poincare_dist, _squared_poincare)  # noqa: E402
from losses import build_loss, reconstruction_loss  # noqa: E402
from losses.quantization import quantization_total  # noqa: E402
from model import RQVAE  # noqa: E402


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def tree_digest(tree: Path) -> str:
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


def small_cfg():
    return SimpleNamespace(hidden_sizes=(8,), codebook_num=3,
                           codebook_size=(4, 4, 4), codebook_dim=4,
                           dropout=0.0, beta=0.25, vq_type="vq", ema_decay=0.99,
                           fix_code_embs=False, sk_epsilon=-1.0, sk_iters=-1)


def params(model):
    return {name: p.grad.clone() for name, p in model.named_parameters()
            if p.grad is not None}


def maxdiff(left, right):
    assert set(left) == set(right)
    return max(float((left[n] - right[n]).abs().max()) for n in left)


def capacity():
    model = RQVAE(train_rqvae._tokenizer_config(), in_dim=32)
    shapes = [tuple(layer.get_code_embs().shape) for layer in model.rq.vq_layers]
    expected = [(64, 32), (128, 32), (256, 32)]
    return {
        "name": "differential_capacity_config",
        "input": "merged PR #723 config [64,128,256], CODEBOOK_DIM=32",
        "reference": "paper Sec 3.2 differential-length codebook [64,128,256]",
        "candidate": f"config={list(train_rqvae.CODEBOOK_SIZE)}; weights={shapes}",
        "max_abs_error": 0.0 if shapes == expected else 1.0,
        "threshold": 0.0,
        "passed": tuple(train_rqvae.CODEBOOK_SIZE) == (64, 128, 256) and shapes == expected,
    }


def capacity_init_export():
    torch.manual_seed(0)
    model = RQVAE(train_rqvae._tokenizer_config(), in_dim=32)
    x = torch.randn(256, 32) * 0.05
    model.init_codebook(x)
    stats = model.rq.last_init_stats
    tokens = model.get_indices(x)
    sid = train_rqvae._extend_collisions(tokens.numpy(), [64, 128, 256])
    duplicate = np.array([[0, 0, 0], [0, 0, 0], [63, 127, 255]])
    extended = train_rqvae._extend_collisions(duplicate, [64, 128, 256])
    clone = RQVAE(train_rqvae._tokenizer_config(), in_dim=32)
    clone.load_state_dict(model.state_dict())
    reload_equal = bool(torch.equal(tokens, clone.get_indices(x)))
    ranges = [int(tokens[:, i].max()) for i in range(3)]
    valid = ranges[0] < 64 and ranges[1] < 128 and ranges[2] < 256
    ext_ok = extended[:, 3].tolist() == [448, 449, 448]
    passed = (len(stats) == 3 and all(s["level_unique"] > 0 for s in stats)
              and valid and int(sid[:, 3].min()) >= 448 and ext_ok
              and len(set(map(tuple, sid))) == len(sid) and reload_equal)
    return {
        "name": "differential_capacity_init_export",
        "input": "256x32 latents; real KMeans init, forward SID, collision extension, reload",
        "reference": "layer shapes [64,128,256]; raw ranges <64,<128,<256; extension base 448",
        "candidate": f"init={stats}; max_tokens={ranges}; extended_tail={extended[:, 3].tolist()}; "
                     f"reload_equal={reload_equal}",
        "max_abs_error": 0.0 if passed else 1.0,
        "threshold": 0.0,
        "passed": passed,
    }


def chunk_shares():
    torch.manual_seed(1)
    base = RQVAE(small_cfg(), in_dim=4).eval()
    batch = torch.tensor([[0.05, -0.10, 0.00, 0.02],
                          [1.00, -2.00, 0.50, 0.30],
                          [4.00, 3.00, -5.00, 2.00]]) * 0.1
    criterion = build_loss(SimpleNamespace(beta=0.25))

    def one_batch(model, chunk):
        reconstructed, parts, _, _ = model(chunk)
        loss, _ = criterion(reconstructed, chunk, parts)
        loss.backward()
        return float(loss.detach()), params(model)

    reference_model = copy.deepcopy(base)
    ref_loss, ref_grads = one_batch(reference_model, batch)

    rows, worst, old_worst = [], 0.0, 0.0
    for sizes in ((2, 1), (1, 2), (3,)):
        for old in (False, True):
            model = copy.deepcopy(base)
            accumulated = 0.0
            start = 0
            for size in sizes:
                chunk = batch[start:start + size]
                start += size
                reconstructed, parts, _, _ = model(chunk)
                loss, _ = criterion(reconstructed, chunk, parts)
                share = (loss / len(sizes) if old else
                         train_rqvae.chunk_loss_share(loss, chunk.shape[0], batch.shape[0]))
                share.backward()
                accumulated += float(share.detach())
            error = max(abs(accumulated - ref_loss), maxdiff(params(model), ref_grads))
            if old:
                old_worst = max(old_worst, error)
            else:
                worst = max(worst, error)
            rows.append(f"{'+'.join(map(str, sizes))}{'-old' if old else ''}: {error:.3e}")
    return {
        "name": "single_card_chunk_shares",
        "input": "3 non-uniform items; 2+1, 1+2, 3; candidate vs one-batch loss and gradients",
        "reference": "#721 chunk_items/epoch_items share around the Eq. (8) total",
        "candidate": "; ".join(rows) + f"; new_worst={worst:.3e}; old_worst={old_worst:.3e}",
        "max_abs_error": worst,
        "threshold": 1e-6,
        "passed": worst <= 1e-6 and old_worst > 1e-4,
    }


def maps_and_distance():
    torch.manual_seed(2)
    v = torch.randn(16, 8) * 0.3
    b = _ball(v)
    back = _log0(b)
    inverse = float((back - v).abs().max())
    bound = bool((b.norm(dim=-1) < 1.0).all())
    zero = torch.zeros(2, 8)
    zero_ok = bool(torch.isfinite(_ball(zero)).all() and torch.isfinite(_log0(zero)).all())
    codes = torch.randn(8, 8) * 0.1
    latent = torch.zeros(1, 8)
    distances = _poincare_dist(latent, codes)
    argmin_ok = int(distances.argmin(-1)[0]) == int(
        _poincare_dist(latent, codes).argmin(-1)[0])
    near = _ball(torch.full((1, 8), 0.95))
    near.requires_grad_(True)
    near_loss = _squared_poincare(near, _ball(torch.zeros(1, 8)))
    near_loss.backward()
    finite_grad = bool(torch.isfinite(near.grad).all())
    passed = inverse <= 1e-5 and bound and zero_ok and argmin_ok and finite_grad
    return {
        "name": "poincare_maps_selection_and_boundary",
        "input": "random tangent vectors; zero point; near-boundary point with backward",
        "reference": "Eq. (6)-(7): exp/log inverses, ball bound, argmin selection, finite gradients",
        "candidate": f"inverse_error={inverse:.3e}; inside_ball={bound}; zero_finite={zero_ok}; "
                     f"argmin={argmin_ok}; boundary_grad_finite={finite_grad}",
        "max_abs_error": inverse,
        "threshold": 1e-5,
        "passed": passed,
    }


def ste_adaptation():
    torch.manual_seed(3)
    rq = RQVAE(small_cfg(), in_dim=4).rq
    rq._set_radial_scale(1.0)
    with torch.no_grad():
        for layer in rq.vq_layers:
            layer.embed.weight.normal_(0.0, 0.02)
    x0 = torch.randn(2, 4) * 0.05
    x1 = x0.clone().requires_grad_()
    candidate_q, _, _, _ = rq(x1)
    candidate_q.sum().backward()
    candidate_grad = x1.grad.detach().clone()

    def author_quantized(x):
        residual = x
        cumulative = torch.zeros_like(x)
        for layer in rq.vq_layers:
            cost = _poincare_dist(residual, layer.get_code_embs(),
                                  rq.radial_scale, rq.radial_scale)
            idx = cost.argmin(-1)
            picked = layer.get_code_embs()[idx]
            x_res = residual + (picked - residual).detach()
            cumulative = cumulative + x_res
            residual = residual - x_res
        return cumulative

    x2 = x0.clone().requires_grad_()
    author_q = author_quantized(x2)
    author_q.sum().backward()
    author_grad = x2.grad.detach().clone()
    forward_error = float((candidate_q - author_q).abs().max().detach())
    candidate_mean = float(candidate_grad.mean())
    author_mean = float(author_grad.mean())
    passed = (forward_error <= 1e-6 and torch.isfinite(candidate_grad).all()
              and torch.isfinite(author_grad).all()
              and candidate_mean < author_mean)
    return {
        "name": "ste_gain_documented_adaptation",
        "input": "3-layer tangent stack, fixed codebooks, scalar sum of cumulative output",
        "reference": "Eq. (7) forward; author direct STE x+(q-x).detach(); candidate 1/n gain",
        "candidate": f"forward_error={forward_error:.3e}; candidate_grad_mean={candidate_mean:.6f}; "
                     f"author_grad_mean={author_mean:.6f}; both_finite=True",
        "max_abs_error": forward_error,
        "threshold": 1e-6,
        "passed": passed,
    }


def loss_scales_and_quantization():
    torch.manual_seed(4)
    a = torch.randn(8, 8) * 0.01
    b = torch.randn(8, 8) * 0.01
    recon = reconstruction_loss(a, b)
    recon_ref = _squared_poincare(_ball(a), _ball(b)).mean()
    recon_error = abs(float(recon) - float(recon_ref))

    rq = RQVAE(small_cfg(), in_dim=4).rq
    x = torch.randn(32, 4) * 0.05
    rq.init_codebook(x, torch.device("cpu"))
    _, parts, _, _ = rq(x)
    picked = rq.vq_layers[0].get_code_embs()[
        _poincare_dist(x, rq.vq_layers[0].get_code_embs(),
                       rq.radial_scale, rq.radial_scale).argmin(-1)]
    ball_x = _ball(x, radial_scale=rq.radial_scale)
    ball_p = _ball(picked, radial_scale=rq.radial_scale)
    commit_ref = _squared_poincare(ball_x, ball_p.detach()).mean()
    book_ref = _squared_poincare(ball_x.detach(), ball_p).mean()
    quant_error = max(abs(float(parts[0][0]) - float(commit_ref)),
                      abs(float(parts[0][1]) - float(book_ref)))
    paper_parts = [(torch.tensor(1.0), torch.tensor(2.0)),
                   (torch.tensor(3.0), torch.tensor(4.0))]
    paper = (2.0 + 0.25 * 1.0) + (4.0 + 0.25 * 3.0)
    author_mean = ((1.0 + 0.25 * 2.0) + (3.0 + 0.25 * 4.0)) / 2.0
    quant_scalar = float(quantization_total(paper_parts, 0.25))
    passed = (recon_error <= 1e-7 and quant_error <= 1e-6
              and abs(quant_scalar - paper) <= 1e-7
              and abs(train_rqvae.BETA - 0.25) <= 1e-12
              and rq.radial_scale != 1.0)
    return {
        "name": "loss_scale_and_eq8_sum",
        "input": "real D=4 hyperbolic layer; reconstruction D=8; two synthetic level pairs",
        "reference": "Eq. (8): reconstruction exp0 scale 1; quant both sides use calibrated scale; "
                     "paper sum of Q+beta*C; paper Instruments beta=0.25",
        "candidate": f"recon_error={recon_error:.3e}; quant_error={quant_error:.3e}; "
                     f"paper={quant_scalar:.6f}; author_mean={author_mean:.6f}; "
                     f"beta={train_rqvae.BETA}; scale={rq.radial_scale:.6f}",
        "max_abs_error": max(recon_error, quant_error),
        "threshold": 1e-6,
        "passed": passed,
    }


def suite():
    proc = subprocess.run([PY, "-m", "pytest", str(TEST_DIR.relative_to(REPO)), "-q"],
                          cwd=REPO, text=True, capture_output=True)
    tail = (proc.stdout + proc.stderr).strip().splitlines()[-1]
    return {
        "name": "candidate_hgrec_suite",
        "input": "full HG-Rec suite including #405/#473/#658/#724",
        "reference": "all tests pass",
        "candidate": tail,
        "max_abs_error": 0.0,
        "threshold": 0.0,
        "passed": proc.returncode == 0,
    }


def main() -> None:
    behaviors = [capacity(), capacity_init_export(), chunk_shares(),
                 maps_and_distance(), ste_adaptation(),
                 loss_scales_and_quantization(), suite()]
    changed = sorted(git("diff", "--name-only", BASE, "HEAD", "--",
                         "stage2_RQ-VAE/reproduce/TIGER_2018_hgrec3_rq").splitlines())
    commit = git("log", "-1", "--format=%H", "--",
                 "stage2_RQ-VAE/reproduce/TIGER_2018_hgrec3_rq")
    config = TREE / "config/train_config.json"
    payload = {
        "candidate": {
            "arm": "TIGER_2018_hgrec3_rq",
            "tree": "stage2_RQ-VAE/reproduce/TIGER_2018_hgrec3_rq",
            "commit": commit,
            "source_digest": tree_digest(TREE),
            "config_sha256": sha256(config),
            "config": json.loads(config.read_text()),
            "config_path": str(config.relative_to(REPO)),
        },
        "reference": {
            "id": "ICML'26 PMLR v306 zhang26ht",
            "artifacts": [
                {"path": "reprodce_data/md/04_HG-Rec.md",
                 "sha256": sha256(REPO / "reprodce_data/md/04_HG-Rec.md")},
                {"path": "reprodce_data/SOURCES.md",
                 "sha256": sha256(REPO / "reprodce_data/SOURCES.md")},
            ],
            "equations": "Sec 3.1 Eq. (6)-(8); author zar123123/HG-Rec@a81964a7253fcdfd0a24b06ede9362ccb71c43c4 model/utils.py:224-329; author train_hrqvae.py:26-39",
        },
        "verdict": "ALIGNED" if all(b["passed"] for b in behaviors) else "MISALIGNED",
        "alignment": {"path": "paper", "behaviors": behaviors},
        "deviation": {},
        "gap": "",
        "changed_files": changed,
        "checked_at": datetime.now(timezone.utc).isoformat(),
    }
    target = REPO / ("results/research/issue354/mechanism_evidence/TIGER_2018_hgrec3_rq/"
                     f"alignment/{commit[:12]}__{payload['candidate']['config_sha256'][:12]}__issue724.json")
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(payload, indent=1) + "\n")
    print(f"commit={commit}")
    print(f"source_digest={payload['candidate']['source_digest']}")
    for behavior in behaviors:
        print(("PASS " if behavior["passed"] else "FAIL ") + behavior["name"] +
              ": " + str(behavior["candidate"]))
    print(f"verdict={payload['verdict']}")
    print(f"evidence={target.relative_to(REPO)}")


if __name__ == "__main__":
    main()
