"""Issue #722: R3 Eq. (11) uses a per-item squared L2 norm.

Checks the scalar, dL/dx_hat, model compute_loss, the shared trainer helper,
#721 chunk shares under the corrected reduction, and the unchanged SC/PD path.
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
import torch.nn.functional as F

REPO = Path(__file__).resolve().parents[3]
TREE = REPO / "stage2_RQ-VAE/reproduce/TIGER_2018_r3_rq"
TEST_DIR = TREE / "tests"
PY = "/home/wlia0047/ar57_scratch/wenyu/genrec_env_v2/bin/python3.9"
BASE = "4f01965a54381d0d5054590ddcf6bb5e5abcd8f9"
sys.path.insert(0, str(TREE))
import r3  # noqa: E402
import train_rqvae  # noqa: E402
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


def cfg(in_dim: int = 4):
    return SimpleNamespace(hidden_sizes=(8,), codebook_num=3,
                           codebook_size=(4, 4, 4), codebook_dim=in_dim,
                           dropout=0.0, beta=0.25, vq_type="vq", ema_decay=0.99,
                           fix_code_embs=False, sk_epsilon=0.003, sk_iters=50)


def reconstructed(model, batch):
    quantized, _, _, _ = model.rq(model.encoder(batch))
    return model.decoder(quantized)


def params(model):
    return {name: parameter.grad.clone()
            for name, parameter in model.named_parameters()
            if parameter.grad is not None}


def maxdiff(left, right):
    assert set(left) == set(right)
    return max(float((left[name] - right[name]).abs().max()) for name in left)


def eq11_scalar():
    predicted = torch.tensor([[1.0, 2.0], [0.0, 3.0]])
    target = torch.zeros_like(predicted)
    column = float(r3.reconstruction_loss(predicted, target))
    old = float(F.mse_loss(predicted, target))
    return {
        "name": "eq11_two_item_scalar",
        "input": "predicted=(1,2),(0,3), target=0; D=2, N=2",
        "reference": "sum over coordinates, then mean over items = 7.0",
        "candidate": f"candidate={column:.9f}; old_mse={old:.9f}",
        "max_abs_error": abs(column - 7.0),
        "threshold": 1e-7,
        "passed": abs(column - 7.0) <= 1e-7 and abs(old - 3.5) <= 1e-7,
    }


def eq11_gradient():
    predicted = torch.tensor([[1.0, 2.0], [0.0, 3.0]], requires_grad=True)
    target = torch.zeros_like(predicted)
    r3.reconstruction_loss(predicted, target).backward()
    expected = 2.0 * (predicted.detach() - target) / predicted.shape[0]
    error = float((predicted.grad - expected).abs().max())
    return {
        "name": "eq11_dL_dxhat",
        "input": "same two-item counterexample; autograd through candidate loss",
        "reference": "2*(x_hat-x)/N",
        "candidate": f"gradient max error={error:.3e}; grad={predicted.grad.tolist()}",
        "max_abs_error": error,
        "threshold": 1e-7,
        "passed": error <= 1e-7,
    }


def d1_check():
    predicted = torch.tensor([[1.0], [2.0], [4.0]])
    target = torch.zeros_like(predicted)
    new = r3.reconstruction_loss(predicted, target)
    old = F.mse_loss(predicted, target)
    error = float((new - old).abs())
    return {
        "name": "d1_matches_mse",
        "input": "3 items with D=1; candidate loss vs F.mse_loss",
        "reference": "D=1 makes coordinate sum and coordinate mean equal",
        "candidate": f"error={error:.3e}",
        "max_abs_error": error,
        "threshold": 1e-7,
        "passed": error <= 1e-7,
    }


def model_loss():
    torch.manual_seed(3)
    model = RQVAE(cfg(32), in_dim=32).eval()
    batch = torch.randn(6, 32)
    with torch.no_grad():
        recon, metric, _, _ = model(batch)
    total, rec = model.compute_loss(batch, recon, metric)
    expected = (recon - batch).square().sum(dim=-1).mean()
    error = max(abs(float(rec.detach()) - float(expected.detach())),
                abs(float(total.detach()) - float((expected + metric).detach())))
    return {
        "name": "real_model_compute_loss",
        "input": "real RQVAE D=32 forward, 6 items; RQVAE.compute_loss",
        "reference": "per-item squared coordinate sum, item mean; total=rec+metric",
        "candidate": f"recon={float(rec.detach()):.9f}; metric={float(metric.detach()):.9f}; "
                     f"total={float(total.detach()):.9f}; error={error:.3e}",
        "max_abs_error": error,
        "threshold": 1e-6,
        "passed": error <= 1e-6,
    }


def model_gradients():
    torch.manual_seed(4)
    base = RQVAE(cfg(32), in_dim=32).eval()
    batch = torch.randn(6, 32)
    candidate = copy.deepcopy(base)
    recon, metric, _, _ = candidate(batch)
    total, _ = candidate.compute_loss(batch, recon, metric)
    total.backward()
    got = params(candidate)

    reference = copy.deepcopy(base)
    recon_ref, metric_ref, _, _ = reference(batch)
    ref = (recon_ref - batch).square().sum(dim=-1).mean() + metric_ref
    ref.backward()
    expected = params(reference)
    error = maxdiff(got, expected)
    return {
        "name": "real_model_parameter_gradients",
        "input": "same D=32 model/batch through compute_loss and independent column reference",
        "reference": "independent squared-sum reference plus the same lambda metric",
        "candidate": f"max parameter gradient error={error:.3e}; tensors={len(got)}",
        "max_abs_error": error,
        "threshold": 1e-6,
        "passed": error <= 1e-6,
    }


def chunk_weights():
    torch.manual_seed(5)
    base = RQVAE(cfg(4), in_dim=4).eval()
    all_items = torch.tensor([[0.05, -0.10, 0.00, 0.02],
                              [1.00, -2.00, 0.50, 0.30],
                              [4.00, 3.00, -5.00, 2.00],
                              [2.00, 1.00, -1.00, 0.50]]) * 0.1
    cases = [
        (all_items[:3], ((2, 1), (1, 2), (3,))),
        (all_items, ((2, 2), (4,))),
    ]
    rows, worst = [], 0.0
    for batch, layouts in cases:
        reference_loss = r3.reconstruction_loss(reconstructed(base, batch), batch)
        for sizes in layouts:
            model = copy.deepcopy(base)
            start = 0
            total = reference_loss.new_zeros(())
            for size in sizes:
                chunk = batch[start:start + size]
                start += size
                loss = r3.reconstruction_loss(reconstructed(model, chunk), chunk)
                total = total + train_rqvae.r3_reconstruction_share(
                    loss, chunk.shape[0], batch.shape[0])
            error = abs(float(total.detach()) - float(reference_loss.detach()))
            worst = max(worst, error)
            rows.append(f"{'+'.join(map(str, sizes))}: {error:.3e}")
    return {
        "name": "chunk_shares_with_eq11_loss",
        "input": "3 non-uniform items for 2+1 and 1+2; 4 items for equal 2+2; single-batch reference",
        "reference": "#721 chunk_items/epoch_items shares around Eq. (11)",
        "candidate": "; ".join(rows) + f"; worst={worst:.3e}",
        "max_abs_error": worst,
        "threshold": 1e-6,
        "passed": worst <= 1e-6,
    }


def sc_pd_path():
    torch.manual_seed(11)
    model = RQVAE(cfg(4), in_dim=4).eval()
    batch = torch.tensor([[0.05, -0.10, 0.00, 0.02],
                          [1.00, -2.00, 0.50, 0.30],
                          [4.00, 3.00, -5.00, 2.00],
                          [2.00, 1.00, -1.00, 0.50]])
    sizes = (2, 2)
    metric_values, token_rows = [], []
    start = 0
    with torch.no_grad():
        for size in sizes:
            chunk = batch[start:start + size]
            start += size
            _, metric, _, tokens = model(chunk)
            metric_values.append(float(metric))
            token_rows.append(tokens)
    labels_equal = torch.equal(torch.cat(token_rows, 0), model.get_indices(batch))

    def candidate_metric():
        loss = None
        start = 0
        for size in sizes:
            chunk = batch[start:start + size]
            start += size
            term = model(chunk)[1]
            loss = term if loss is None else loss + term
        return loss / len(sizes)

    def reference_metric(target_model):
        loss = None
        start = 0
        for size in sizes:
            chunk = batch[start:start + size]
            start += size
            quantized, _, _, tokens = target_model.rq(target_model.encoder(chunk))
            term = r3.LAMBDA_METRIC * r3.metric_losses(quantized, chunk, tokens)
            loss = term if loss is None else loss + term
        return loss / len(sizes)

    model.zero_grad(set_to_none=True)
    candidate_metric().backward()
    got = params(model)
    reference_model = copy.deepcopy(model)
    reference_model.zero_grad(set_to_none=True)
    ref_loss = reference_metric(reference_model)
    ref_loss.backward()
    expected = params(reference_model)
    grad_error = maxdiff(got, expected)
    value_error = abs(sum(metric_values) / len(metric_values) -
                      float(ref_loss.detach()))
    return {
        "name": "same_split_sc_pd_unchanged",
        "input": "4 items split 2+2; per-chunk SC/PD, hard SID, gradients",
        "reference": "independent metric_losses(q,p,full-SID), equal chunk mean",
        "candidate": f"metric error={value_error:.3e}; labels_equal={labels_equal}; "
                     f"gradient error={grad_error:.3e}",
        "max_abs_error": max(value_error, grad_error),
        "threshold": 1e-7,
        "passed": value_error <= 1e-7 and grad_error <= 1e-7 and labels_equal,
    }


def suite():
    proc = subprocess.run([PY, "-m", "pytest", str(TEST_DIR.relative_to(REPO)), "-q"],
                          cwd=REPO, text=True, capture_output=True)
    tail = (proc.stdout + proc.stderr).strip().splitlines()[-1]
    return {
        "name": "candidate_r3_suite",
        "input": "full R3 suite including #717-#721",
        "reference": "all tests pass",
        "candidate": tail,
        "max_abs_error": 0.0,
        "threshold": 0.0,
        "passed": proc.returncode == 0,
    }


def main() -> None:
    behaviors = [eq11_scalar(), eq11_gradient(), d1_check(), model_loss(),
                 model_gradients(), chunk_weights(), sc_pd_path(), suite()]
    changed = sorted(git("diff", "--name-only", BASE, "HEAD", "--",
                         "stage2_RQ-VAE/reproduce/TIGER_2018_r3_rq").splitlines())
    commit = git("log", "-1", "--format=%H", "--",
                 "stage2_RQ-VAE/reproduce/TIGER_2018_r3_rq")
    payload = {
        "candidate": {
            "arm": "TIGER_2018_r3_rq",
            "tree": "stage2_RQ-VAE/reproduce/TIGER_2018_r3_rq",
            "commit": commit,
            "source_digest": tree_digest(TREE),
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
            "equations": "Sec. 3.5.1-3.5.3 Eq. (11)-(13): squared L2 reconstruction plus lambda*(-SC+PD)",
        },
        "verdict": "ALIGNED" if all(b["passed"] for b in behaviors) else "MISALIGNED",
        "alignment": {"path": "paper", "behaviors": behaviors},
        "deviation": {},
        "gap": "",
        "changed_files": changed,
        "checked_at": datetime.now(timezone.utc).isoformat(),
    }
    target = REPO / ("results/research/issue354/mechanism_evidence/TIGER_2018_r3_rq/"
                     f"alignment/{commit[:12]}__noconfig__issue722.json")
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
