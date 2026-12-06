"""Issue #750 alignment evidence against the author GHRQ-VAE implementation.

Run:
  /home/.../genrec_env_v2/bin/python3.9 results/research/issue750/alignment.py

The script does not train or export a SID.  It compares the candidate's actual
Poincare/HRA/HSTE path with the author `core_vq.py` using identical tensors,
weights and upstream gradients, and writes the evidence JSON plus a small NPZ
with the compared tensors and gradients.
"""
from __future__ import annotations

import hashlib
import json
import sys
import types
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[3]
TREE = REPO / "stage2_RQ-VAE/reproduce/TIGER_2018_geohrq_rq"
REF_ROOT = REPO / "reprodce_data/code/GHRQ-VAE"
OUT_DIR = REPO / "results/research/issue750"
EVIDENCE_DIR = REPO / "results/research/issue354/mechanism_evidence/TIGER_2018_geohrq_rq/alignment"
OUT_DIR.mkdir(parents=True, exist_ok=True)
EVIDENCE_DIR.mkdir(parents=True, exist_ok=True)

# The author module imports geoopt only to type its codebook parameters; the
# numerical code is self-contained.  A no-op stub avoids installing a new
# dependency while keeping every compared function unchanged.
geoopt = types.ModuleType("geoopt")


class _ManifoldParameter(torch.nn.Parameter):
    def __new__(cls, data, manifold=None):
        return super().__new__(cls, data)


class _PoincareBall:
    def __init__(self, c=1.0):
        self.c = c


geoopt.ManifoldParameter = _ManifoldParameter
geoopt.PoincareBall = _PoincareBall
sys.modules["geoopt"] = geoopt
sys.path.insert(0, str(REF_ROOT))
sys.path.insert(0, str(TREE))

from academicodec.quantization import core_vq as ref  # noqa: E402

import model.ghrq as cand  # noqa: E402


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def source_digest(tree: Path) -> str:
    digest = hashlib.sha256()
    files = sorted(path for path in tree.rglob("*.py")
                   if "__pycache__" not in path.parts and "tests" not in path.parts)
    config = tree / "config/train_config.json"
    if config.is_file():
        files.append(config)
    for path in files:
        digest.update(str(path.relative_to(tree)).encode())
        digest.update(b"\0")
        digest.update(bytes.fromhex(sha256(path)))
    return digest.hexdigest()


def max_error(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((a.detach() - b.detach()).abs().max())


def behavior(name, inputs, reference, candidate, error, threshold=1e-6,
             passed=None, artifact="results/research/issue750/alignment.npz"):
    if passed is None:
        passed = bool(error <= threshold)
    return {"name": name, "input": inputs, "reference": reference,
            "candidate": candidate, "max_abs_error": error,
            "threshold": threshold, "passed": bool(passed), "artifact": artifact}


def set_codebooks(candidate_rq, reference_rq):
    for level, (layer, ref_layer) in enumerate(zip(candidate_rq.vq_layers, reference_rq.layers)):
        code = cand.project(torch.randn_like(layer.embed), 1.0)
        layer.embed.data.copy_(code)
        with torch.no_grad():
            ref_layer._codebook.embed.data.copy_(code)


def main() -> int:
    torch.manual_seed(20261206)
    dim, n_codes, levels, batch = 8, 8, 3, 6
    arrays = {}
    behaviors = []

    # 1. Poincare maps and boundary projection.
    v = torch.randn(batch, dim)
    for name, candidate_fn, reference_fn in (
            ("exp_map0", cand.exp_map0, ref.exp_map0),
            ("log_map0", cand.log_map0, ref.log_map0),
            ("project", lambda x, c: cand.project(x, c),
             lambda x, c: ref.project(x, c))):
        got = candidate_fn(v, 1.0)
        want = reference_fn(v, 1.0)
        e = max_error(got, want)
        arrays[f"{name}_candidate"] = got.numpy()
        arrays[f"{name}_reference"] = want.numpy()
        behaviors.append(behavior(
            name, "fixed randn(6,8), c=1.0", "core_vq.py::%s" % name,
            "model/ghrq.py::%s" % name, e))
    ball = cand.exp_map0(v, 1.0)
    back = cand.log_map0(ball, 1.0)
    behaviors.append(behavior(
        "poincare_roundtrip", "fixed randn(6,8), c=1.0",
        "candidate exp_map0 then log_map0", "same", max_error(back, v), 2e-5))
    e = float((cand.project(torch.full((4, dim), 10.0), 1.0).norm(dim=-1) >= 1.0).sum())
    behaviors.append(behavior(
        "project_keeps_open_ball", "ten copies of 10.0 in each coordinate",
        "core_vq.py::project", "model/ghrq.py::project", e, 0.0,
        passed=bool(e == 0)))

    # 2. Full HRA/HSTE quantizer --- same codebooks, tangent input and upstream
    # gradient.  The author RVQ applies exp_map0 internally; the candidate model
    # applies it before the quantizer, so the comparison wraps the candidate in
    # the same map and compares gradients with respect to the shared tangent.
    tangent = torch.randn(batch, dim)
    upstream = torch.randn(batch, dim)
    candidate_rq = cand.GHRQResidualVectorQuantizer([n_codes] * levels, dim, c=1.0)
    reference_rq = ref.ResidualVectorQuantization(
        num_quantizers=levels, dim=dim, codebook_size=n_codes, codebook_dim=dim,
        c=1.0, ema=False, kmeans_init=False, new_method=True,
        block_hste_pt=True, hste_riemannian=True, gradient_correction=True,
        threshold_ema_dead_code=0, commitment_weight=0.25, codebook_weight=1.0)
    set_codebooks(candidate_rq, reference_rq)
    candidate_rq.train()
    reference_rq.train()
    xc = tangent.clone().requires_grad_(True)
    xr = tangent.clone().requires_grad_(True)
    cout, cparts, _, ctokens = candidate_rq(cand.exp_map0(xc, 1.0))
    cout = cand.log_map0(cout, 1.0)
    rout, rindices, rlosses, _ = reference_rq(xr.unsqueeze(-1), n_q=levels)
    rout = rout.squeeze(-1)
    e = max_error(cout, rout)
    arrays["hra_hste_candidate"] = cout.detach().numpy()
    arrays["hra_hste_reference"] = rout.detach().numpy()
    behaviors.append(behavior(
        "hra_hste_block_forward", "same ball input and codebooks, c=1.0",
        "core_vq.py::ResidualVectorQuantization.forward(new_method, block_hste_pt)",
        "model/ghrq.py::GHRQResidualVectorQuantizer.forward", e))
    e = max_error(ctokens, rindices.reshape(levels, batch).t())
    behaviors.append(behavior(
        "hard_geodesic_selection", "same ball input and codebooks",
        "core_vq.py::EuclideanCodebook.quantize", "model/ghrq.py::GHRQCodebook.forward", e))

    # Per-level loss: candidate reports (commitment, codebook), reference reports
    # codebook + beta * commitment.
    candidate_levels = torch.stack([c + 0.25 * k for k, c in cparts])
    e = max_error(candidate_levels, rlosses)
    arrays["loss_candidate"] = candidate_levels.detach().numpy()
    arrays["loss_reference"] = rlosses.detach().numpy()
    behaviors.append(behavior(
        "quantization_loss_per_level", "same input/codebooks; beta=0.25",
        "core_vq.py::VectorQuantization.forward loss",
        "model/ghrq.py::GHRQCodebook.forward parts", e))

    # Backward through the block, with the same upstream gradient.
    (cout * upstream).sum().add(candidate_levels.sum()).backward()
    (rout * upstream).sum().add(rlosses.sum()).backward()
    e = max_error(xc.grad, xr.grad)
    arrays["encoder_grad_candidate"] = xc.grad.detach().numpy()
    arrays["encoder_grad_reference"] = xr.grad.detach().numpy()
    behaviors.append(behavior(
        "block_hste_encoder_vjp", "same input/codebooks/upstream gradient",
        "core_vq.py::HyperbolicSTE + ResidualVectorQuantization.backward",
        "model/ghrq.py::HyperbolicSTE + GHRQResidualVectorQuantizer.backward", e))
    for level, (layer, ref_layer) in enumerate(zip(candidate_rq.vq_layers, reference_rq.layers)):
        e = max_error(layer.embed.grad, ref_layer._codebook.embed.grad)
        arrays[f"codebook_grad_candidate_{level}"] = layer.embed.grad.detach().numpy()
        arrays[f"codebook_grad_reference_{level}"] = ref_layer._codebook.embed.grad.detach().numpy()
        behaviors.append(behavior(
            f"codebook_grad_level_{level}", "same input/codebooks/upstream gradient",
            "core_vq.py::EuclideanCodebook.embed.grad",
            "model/ghrq.py::GHRQCodebook.embed.grad", e))

    # 3. HRA reverse-nested aggregation differs from the naive left-associated
    # aggregation under the identical codebooks.  The reference implements both;
    # compare its two modes and the candidate to the reverse mode.
    candidate_rq.eval()
    reference_rq.eval()
    reference_naive = ref.ResidualVectorQuantization(
        num_quantizers=levels, dim=dim, codebook_size=n_codes, codebook_dim=dim,
        c=1.0, ema=False, kmeans_init=False, new_method=False,
        block_hste_pt=False, hste_riemannian=False, gradient_correction=False)
    for layer, ref_layer in zip(reference_rq.layers, reference_naive.layers):
        with torch.no_grad():
            ref_layer._codebook.embed.data.copy_(layer._codebook.embed)
    with torch.no_grad():
        c_rev, _, _, _ = candidate_rq(cand.exp_map0(tangent, 1.0))
        c_rev = cand.log_map0(c_rev, 1.0)
        r_rev, _, _, _ = reference_rq(tangent.unsqueeze(-1), n_q=levels)
        r_left, _, _, _ = reference_naive(tangent.unsqueeze(-1), n_q=levels)
    e_rev = max_error(c_rev, r_rev.squeeze(-1))
    e_left = max_error(c_rev, r_left.squeeze(-1))
    arrays["hra_reverse_candidate"] = c_rev.numpy()
    arrays["hra_reverse_reference"] = r_rev.numpy()
    arrays["hra_left_reference"] = r_left.numpy()
    behaviors.append(behavior(
        "hra_reverse_nested", "same ball input and codebooks, eval",
        "core_vq.py::ResidualVectorQuantization.forward(new_method=True)",
        "model/ghrq.py::GHRQResidualVectorQuantizer.forward", e_rev))
    behaviors.append(behavior(
        "hra_left_is_different", "same ball input and codebooks, eval",
        "core_vq.py::ResidualVectorQuantization.forward(new_method=False)",
        "model/ghrq.py::GHRQResidualVectorQuantizer.forward", e_left,
        threshold=1e-9, passed=bool(e_left > 1e-6)))

    # 4. Direct d-HSTE VJP.
    x_ste = cand.project(torch.randn(batch, dim), 1.0)
    q_ste = cand.project(torch.randn(batch, dim), 1.0)
    g = torch.randn(batch, dim)
    xc = x_ste.clone().requires_grad_(True)
    xr = x_ste.clone().requires_grad_(True)
    cand.HyperbolicSTE.apply(xc, q_ste, 1.0, True).backward(g)
    ref.HyperbolicSTE.apply(xr, q_ste, 1.0, True).backward(g)
    e = max_error(xc.grad, xr.grad)
    arrays["ste_grad_candidate"] = xc.grad.detach().numpy()
    arrays["ste_grad_reference"] = xr.grad.detach().numpy()
    behaviors.append(behavior(
        "hyperbolic_ste_forward_vjp", "same x/q/upstream, c=1.0, riemannian=True",
        "core_vq.py::HyperbolicSTE", "model/ghrq.py::HyperbolicSTE", e))

    # 5. Real model path: the candidate RQVAE forward/backward and reload export.
    from types import SimpleNamespace
    from model.model import RQVAE

    config = SimpleNamespace(
        hidden_sizes=(32, 16), codebook_num=levels, codebook_size=tuple([n_codes] * levels),
        codebook_dim=dim, dropout=0.0, beta=0.25, vq_type="ghrq",
        ema_decay=0.99, sk_epsilon=0.0, sk_iters=0)
    model = RQVAE(config, in_dim=16)
    model.train()
    emb = torch.randn(10, 16)
    reconstructed, parts, unused, tokens = model(emb)
    loss = ((reconstructed - emb) ** 2).mean() + sum(a + b for a, b in parts)
    loss.backward()
    finite = bool(torch.isfinite(loss).item())
    encoder_grad = float(model.encoder.mlp[1].weight.grad.norm())
    behaviors.append(behavior(
        "real_rqvae_forward_backward", "small real RQVAE path, 10 items",
        "finite reconstruction + three quantizer levels + backward",
        "model/model.py::RQVAE.forward + compute_loss", 0.0, 0.0,
        passed=bool(finite and encoder_grad > 0.0 and len(parts) == levels)))
    model.eval()
    with torch.no_grad():
        before = model.get_indices(emb)
    state = {k: v.clone() for k, v in model.state_dict().items()}
    other = RQVAE(config, in_dim=16)
    other.load_state_dict(state)
    other.eval()
    with torch.no_grad():
        after = other.get_indices(emb)
    e = float((before != after).sum())
    behaviors.append(behavior(
        "real_reload_indices_identical", "same weights after state_dict reload",
        "checkpoint reload -> get_indices", "candidate get_indices", e, 0.0,
        passed=bool(e == 0)))

    np.savez_compressed(OUT_DIR / "alignment.npz", **arrays)
    evidence = {
        "candidate": {
            "tree": str(TREE.relative_to(REPO)),
            "commit": _git_head(TREE),
            "source_digest": source_digest(TREE),
            "config_sha256": sha256(TREE / "config/train_config.json"),
            "config": json.loads((TREE / "config/train_config.json").read_text()),
        },
        "reference": {
            "id": "arXiv:2609.26342v2 / Sland0r/GHRQ-VAE@58b7d1ca::academicodec/quantization/core_vq.py",
            "commit": "58b7d1ca018d97ac7cf75febb8c10c3a4e4cc7aa",
            "symbols": ["exp_map0", "log_map0", "project", "HyperbolicSTE",
                        "VectorQuantization", "ResidualVectorQuantization"],
            "artifacts": [
                {"path": str((REF_ROOT / "academicodec/quantization/core_vq.py").relative_to(REPO)),
                 "sha256": sha256(REF_ROOT / "academicodec/quantization/core_vq.py")},
                {"path": "reprodce_data/md/12_GeometryAwareHyperbolicRQVAE.md",
                 "sha256": sha256(REPO / "reprodce_data/md/12_GeometryAwareHyperbolicRQVAE.md")},
                {"path": "reprodce_data/code/GHRQ-VAE/recommendation/run.sh",
                 "sha256": sha256(REF_ROOT / "recommendation/run.sh")},
            ],
        },
        "verdict": "ALIGNED" if all(item["passed"] for item in behaviors) else "MISALIGNED",
        "alignment": {"path": "code", "behaviors": behaviors},
        "experiment_records": {},
        "checked_at": datetime.now(timezone.utc).isoformat(),
    }
    output = EVIDENCE_DIR / ("%s__%s__58b7d1ca.json" % (
        _git_head(TREE)[:12], evidence["candidate"]["config_sha256"][:12]))
    output.write_text(json.dumps(evidence, indent=2) + "\n", encoding="utf-8")
    fail = [b["name"] for b in behaviors if not b["passed"]]
    print(json.dumps({"evidence": str(output), "verdict": evidence["verdict"],
                      "failures": fail, "behaviors": len(behaviors)}, indent=2))
    return 0 if not fail else 1


def _git_head(tree: Path) -> str:
    import subprocess
    try:
        return subprocess.check_output(
            ["git", "-C", str(tree), "log", "-1", "--format=%H", "--", "."],
            text=True, stderr=subprocess.DEVNULL).strip() or subprocess.check_output(
            ["git", "-C", str(REPO), "rev-parse", "HEAD"], text=True,
            stderr=subprocess.DEVNULL).strip()
    except Exception:
        return ""


if __name__ == "__main__":
    raise SystemExit(main())
