"""Issue #731: GRIT radius surrogate, transform, residual and chunk-share evidence."""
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

REPO = Path(__file__).resolve().parents[3]
TREE = REPO / "stage2_RQ-VAE/reproduce/TIGER_2018_grit3_rq"
TEST_DIR = TREE / "tests"
PY = "/home/wlia0047/ar57_scratch/wenyu/genrec_env_v2/bin/python3.9"
BASE = "ed062526a4a374d9261d5ed483fa6c5f40563ce8"
sys.path.insert(0, str(TREE))
import train_rqvae  # noqa: E402
from losses import build_loss  # noqa: E402
from model.grit import grit_surrogate, power_radius  # noqa: E402
from model.layers import GritVQLayer  # noqa: E402
from model.model import RQVAE  # noqa: E402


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


def cfg():
    return SimpleNamespace(hidden_sizes=(8,), codebook_num=2,
                           codebook_size=(8, 8), codebook_dim=4,
                           dropout=0.0, beta=0.25, vq_type="grit",
                           ema_decay=0.99, fix_code_embs=False,
                           sk_epsilon=-1.0, sk_iters=-1)


def params(model):
    return {name: p.grad.clone() for name, p in model.named_parameters()
            if p.grad is not None}


def maxdiff(left, right):
    assert set(left) == set(right)
    return max(float((left[n] - right[n]).abs().max()) for n in left)


def chunked(base, batch, sizes, old=False, beta=0.25):
    model = copy.deepcopy(base)
    criterion = build_loss(SimpleNamespace(beta=beta))
    total = batch.shape[0]
    accumulated = 0.0
    start = 0
    for size in sizes:
        chunk = batch[start:start + size]
        start += size
        reconstructed, parts, _, _ = model(chunk)
        loss, _ = criterion(reconstructed, chunk, parts)
        share = (loss / len(sizes) if old else
                 train_rqvae.chunk_loss_share(loss, chunk.shape[0], total))
        share.backward()
        accumulated += float(share.detach())
    return accumulated, params(model)


def single(base, batch, beta=0.25):
    model = copy.deepcopy(base)
    criterion = build_loss(SimpleNamespace(beta=beta))
    reconstructed, parts, _, _ = model(batch)
    loss, _ = criterion(reconstructed, batch, parts)
    loss.backward()
    return float(loss.detach()), params(model)


def radius():
    torch.manual_seed(0)
    z = torch.randn(3, 5, requires_grad=True)
    z_hat = torch.randn(3, 5)
    q = grit_surrogate(z, z_hat, alpha=0.5)
    forward_error = float((q - z_hat).abs().max().detach())
    upstream = torch.randn(3, 5)
    q.mul(upstream).sum().backward()
    d = (z_hat - z).detach()
    rho2 = d.pow(2).sum(1, keepdim=True).clamp_min(1e-12)
    expected = upstream - 0.5 * d * (d * upstream).sum(1, keepdim=True) / rho2
    grad_error = float((z.grad - expected).abs().max())
    radius_error = float((power_radius(z_hat, z.detach()) -
                          (z_hat - z.detach()).norm(dim=1, keepdim=True) ** 0.5
                          ).abs().max())
    return {
        "name": "eq2_radius_surrogate",
        "input": "3x5 random z and z_hat; upstream random cotangent; alpha=0.5",
        "reference": "z_q=z+r*sg[(z_hat-z)/r], r=||z_hat-z||^0.5; analytic d/dz",
        "candidate": f"forward_error={forward_error:.3e}; gradient_error={grad_error:.3e}; "
                     f"radius_error={radius_error:.3e}",
        "max_abs_error": max(forward_error, grad_error, radius_error),
        "threshold": 1e-6,
        "passed": max(forward_error, grad_error, radius_error) <= 1e-6,
    }


def transform():
    torch.manual_seed(1)
    layer = GritVQLayer(16, 8)
    with torch.no_grad():
        layer.transform.weight.mul_(20.0)
        layer.embed.weight.normal_()
        layer.mix_a.normal_()
        layer.mix_b.normal_()
    codes = layer.get_code_embs()
    sigma = float(torch.linalg.matrix_norm(layer.effective_w(), ord=2).detach())
    raw = (layer.mix_a @ layer.mix_b.t()) @ layer.embed.weight @ layer.effective_w().t()
    expected = raw / raw.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    formula_error = float((codes - expected).abs().max().detach())
    (codes * torch.randn_like(codes)).sum().backward()
    grads = [p.grad for p in (layer.transform.weight, layer.embed.weight,
                               layer.mix_a, layer.mix_b)]
    grad_ok = all(g is not None and float(g.abs().sum()) > 0 for g in grads)
    passed = formula_error <= 1e-6 and sigma <= 1.0 + 1e-5 and grad_ok
    return {
        "name": "integrated_transform",
        "input": "GritVQLayer K=16 d=8 rank=8; shared W scaled by 20x",
        "reference": "E'=row_normalise((A B^T) E W_eff), ||W_eff||_2<=1",
        "candidate": f"formula_error={formula_error:.3e}; sigma={sigma:.9f}; grad_coupling={grad_ok}",
        "max_abs_error": formula_error,
        "threshold": 1e-6,
        "passed": passed,
    }


def real_model():
    torch.manual_seed(2)
    model = RQVAE(cfg(), in_dim=4).eval()
    x = torch.randn(48, 4) * 0.1
    model.init_codebook(x)
    reconstructed, parts, _, tokens = model(x)
    criterion = build_loss(SimpleNamespace(beta=0.25))
    total, components = criterion(reconstructed, x, parts)
    total_error = abs(float(total.detach()) - float(components["reconstruction"].detach())
                      - float(components["quantization"].detach()))
    clone = RQVAE(cfg(), in_dim=4)
    clone.load_state_dict(model.state_dict())
    clone.eval()
    with torch.no_grad():
        tokens2 = clone.get_indices(x)
    return {
        "name": "real_multilayer_grit_and_reload",
        "input": "real RQVAE with two GritVQLayer levels, 48 items; init, forward, loss, reload",
        "reference": "grit VQ type on every level; total=recon+quantization; reload SID equal",
        "candidate": f"levels={len(parts)}; total_split_error={total_error:.3e}; "
                     f"reload_equal={torch.equal(tokens, tokens2)}",
        "max_abs_error": total_error,
        "threshold": 1e-7,
        "passed": total_error <= 1e-7 and torch.equal(tokens, tokens2) and len(parts) == 2,
    }


def chunk():
    torch.manual_seed(3)
    base = RQVAE(cfg(), in_dim=4).eval()
    batch = torch.tensor([[0.05, -0.10, 0.00, 0.02],
                          [1.00, -2.00, 0.50, 0.30],
                          [4.00, 3.00, -5.00, 2.00]]) * 0.1
    expected_loss, expected = single(base, batch)
    rows, worst, old_worst = [], 0.0, 0.0
    for sizes in ((2, 1), (1, 2), (3,)):
        got_loss, got = chunked(base, batch, sizes)
        err = max(abs(got_loss - expected_loss), maxdiff(got, expected))
        old_loss, old = chunked(base, batch, sizes, old=True)
        old_err = max(abs(old_loss - expected_loss), maxdiff(old, expected))
        rows.append(f"{'+'.join(map(str, sizes))}: new={err:.3e}, old={old_err:.3e}")
        worst, old_worst = max(worst, err), max(old_worst, old_err)
    return {
        "name": "single_card_chunk_shares",
        "input": "3 non-uniform items; 2+1, 1+2, 3; GRIT RQVAE loss and all parameter gradients",
        "reference": "#721 chunk_items/epoch_items share; one-batch reference",
        "candidate": "; ".join(rows) + f"; new_worst={worst:.3e}; old_worst={old_worst:.3e}",
        "max_abs_error": worst,
        "threshold": 1e-6,
        "passed": worst <= 1e-6 and old_worst > 1e-4,
    }


def suite():
    proc = subprocess.run([PY, "-m", "pytest", str(TEST_DIR.relative_to(REPO)), "-q"],
                          cwd=REPO, text=True, capture_output=True)
    tail = (proc.stdout + proc.stderr).strip().splitlines()[-1]
    return {
        "name": "candidate_grit_suite",
        "input": "full GRIT suite",
        "reference": "all tests pass",
        "candidate": tail,
        "max_abs_error": 0.0,
        "threshold": 0.0,
        "passed": proc.returncode == 0,
    }


def main() -> None:
    behaviors = [radius(), transform(), real_model(), chunk(), suite()]
    commit = git("log", "-1", "--format=%H", "--",
                 "stage2_RQ-VAE/reproduce/TIGER_2018_grit3_rq")
    config = TREE / "config/train_config.json"
    changed = sorted(git("diff", "--name-only", BASE, "HEAD", "--",
                         "stage2_RQ-VAE/reproduce/TIGER_2018_grit3_rq").splitlines())
    payload = {
        "candidate": {
            "arm": "TIGER_2018_grit3_rq",
            "tree": "stage2_RQ-VAE/reproduce/TIGER_2018_grit3_rq",
            "commit": commit,
            "source_digest": tree_digest(TREE),
            "config_sha256": sha256(config),
            "config": json.loads(config.read_text()),
            "config_path": str(config.relative_to(REPO)),
        },
        "reference": {
            "id": "arXiv:2602.01140",
            "artifacts": [
                {"path": "reprodce_data/md/08_GRIT-VQ.md",
                 "sha256": sha256(REPO / "reprodce_data/md/08_GRIT-VQ.md")},
                {"path": "reprodce_data/SOURCES.md",
                 "sha256": sha256(REPO / "reprodce_data/SOURCES.md")},
            ],
            "equations": "Sec 4.1-4.3 Eq. (2), Appendix A.3; integrated transform and spectral clip",
        },
        "verdict": "ALIGNED" if all(b["passed"] for b in behaviors) else "MISALIGNED",
        "alignment": {"path": "paper", "behaviors": behaviors},
        "deviation": {},
        "gap": "",
        "changed_files": changed,
        "checked_at": datetime.now(timezone.utc).isoformat(),
    }
    target = REPO / ("results/research/issue354/mechanism_evidence/TIGER_2018_grit3_rq/"
                     f"alignment/{commit[:12]}__{payload['candidate']['config_sha256'][:12]}__issue731.json")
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
