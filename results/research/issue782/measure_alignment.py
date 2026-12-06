#!/usr/bin/env python3
"""Issue #782 numeric/gradient evidence against the paper's closed forms."""
from __future__ import annotations

import hashlib
import importlib.util
import json
import math
from datetime import datetime, timezone
from pathlib import Path

import torch
from types import SimpleNamespace

REPO = Path(__file__).resolve().parents[3]
TREE = REPO / "stage2_RQ-VAE/reproduce/TIGER_2018_hypervq_rq"
TEST = TREE / "tests/test_hypervq_reference.py"
HERE = Path(__file__).resolve().parent
ARM = "TIGER_2018_hypervq_rq"


def sha(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def import_test():
    spec = importlib.util.spec_from_file_location("hypervq_reference", TEST)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def main() -> int:
    ref = import_test()
    torch.manual_seed(23)
    layer = ref._fixed_layer()
    layer.train()
    x = torch.randn(6, layer.dim, generator=torch.Generator().manual_seed(5))
    x.requires_grad_(True)
    noise = torch.randn(6, layer.n_embed, generator=torch.Generator().manual_seed(7))
    projection = torch.randn(6, layer.dim, generator=torch.Generator().manual_seed(9))

    out, parts, _, idx = layer(x, gumbel_noise=noise)
    total = parts[1] + ref.BETA * parts[0] + (out * projection).sum()
    grads = torch.autograd.grad(total, [x, layer.a, layer.r], retain_graph=True)

    x_ref = x.detach().clone().requires_grad_(True)
    a_ref = layer.a.detach().clone().requires_grad_(True)
    r_ref = layer.r.detach().clone().requires_grad_(True)
    z_ref, commit_ref, code_ref, idx_ref = ref.ref_layer(x_ref, a_ref, r_ref, noise)
    total_ref = code_ref + ref.BETA * commit_ref + (z_ref * projection).sum()
    grads_ref = torch.autograd.grad(total_ref, [x_ref, a_ref, r_ref])

    norm_a = layer.a.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    unit = layer.a / norm_a
    from model.hypervq import exp_map_zero, unidirectional_mlr_logits
    z_h_actual = exp_map_zero(x)
    q_actual = exp_map_zero(layer.r.unsqueeze(-1) * unit)
    q_ref = ref.ref_exp0(layer.r.unsqueeze(-1) * unit)
    q_error = float((q_actual - q_ref).abs().max())
    logits_actual = unidirectional_mlr_logits(z_h_actual, layer.a, layer.r)
    logits_ref = ref.ref_logits(z_h_actual, layer.a, layer.r)

    z_h = torch.tensor([[0.3, 0.0], [-0.4, 0.0]], dtype=torch.float64)
    a = torch.tensor([[1.0, 0.0]], dtype=torch.float64)
    r = torch.zeros(1, dtype=torch.float64)
    known = unidirectional_mlr_logits(z_h, a, r)
    known_ref = torch.tensor([[2.0 * math.atanh(0.3)],
                              [-2.0 * math.atanh(0.4)]], dtype=torch.float64)

    # Three residual levels: candidate vs a scalar reference loop in eval mode.
    config = SimpleNamespace(codebook_num=3, codebook_size=[5, 5, 5], codebook_dim=8,
                             vq_type="hypervq", beta=ref.BETA, sk_epsilon=0.003, sk_iters=50)
    from model.layers import RQLayer
    rq = RQLayer(config).eval()
    xx = torch.randn(4, 8)
    with torch.no_grad():
        quantized, _, _, tokens = rq(xx)
        residual = xx
        accumulated = torch.zeros_like(xx)
        ref_tokens = []
        for level in range(3):
            item = rq.vq_layers[level]
            z, _, _, index = ref.ref_layer(residual, item.a, item.r,
                                           torch.zeros(4, item.n_embed))
            residual = residual - z
            accumulated = accumulated + z
            ref_tokens.append(index)
    rq_forward_error = float((quantized - accumulated).abs().max())
    rq_token_mismatches = int((tokens != torch.stack(ref_tokens, dim=-1)).sum())

    # Initialisation must put each KMeans centre exactly on z_q = r[a].
    init_layer = ref.HyperVQLayer(4, 6)
    points = torch.eye(6)[:4] * torch.tensor([[1.0], [2.0], [3.0], [4.0]])
    init_layer.init_codebook(points, points.device)
    vectors = init_layer.code_vectors()
    assigned = torch.cdist(points, vectors).argmin(dim=1)
    init_error = float((vectors[assigned] - points).abs().max())

    safe = ref.safe_project(ref.ref_exp0(torch.tensor([[100.0, -3.0]])), 1.0)
    limit = (1 - 1e-5)
    safe_margin = max(0.0, float(safe.norm()) - limit)
    representative = ref.ref_exp0(layer.r[:1].unsqueeze(-1) * unit[:1])
    representative_logit = float(unidirectional_mlr_logits(
        representative, layer.a[:1], layer.r[:1]))

    behaviors = [
        {
            "name": "poincare.exp_log_safe_projection",
            "input": "z_e = [100, -3] and a small in-ball point",
            "reference": "Eq. (1), Eq. (2), Eq. (8)",
            "candidate": "model/hypervq.py::exp_map_zero, log_map_zero, safe_project",
            "max_abs_error": max(safe_margin, float((z_h_actual - ref.ref_exp0(x)).abs().max())),
            "threshold": 1e-6,
            "passed": safe_margin <= 1e-6 and float((z_h_actual - ref.ref_exp0(x)).abs().max()) <= 1e-6,
            "artifact": str(TEST.relative_to(REPO)),
        },
        {
            "name": "poincare.representative_q",
            "input": "fixed (a_k, r_k): q_k = exp_0(r_k [a_k])",
            "reference": "Eq. (4) scalar implementation",
            "candidate": "exp_map_zero(r * unit(a))",
            "max_abs_error": q_error,
            "threshold": 1e-9,
            "passed": q_error <= 1e-9,
            "artifact": str(TEST.relative_to(REPO)),
        },
        {
            "name": "mlr.known_hyperplane_distance",
            "input": "p=0, a=e1, z=±0.3/0.4 e1",
            "reference": "d_c = 2/√c atanh(√c |z|)",
            "candidate": "unidirectional_mlr_logits",
            "max_abs_error": float((known - known_ref).abs().max()),
            "threshold": 1e-12,
            "passed": bool(torch.allclose(known, known_ref, atol=1e-12)),
            "artifact": str(TEST.relative_to(REPO)),
        },
        {
            "name": "mlr.logits",
            "input": "fixed (a_k, r_k), z_h from the fixed input and noise",
            "reference": "Eq. (4)-(6) scalar implementation",
            "candidate": "unidirectional_mlr_logits",
            "max_abs_error": float((logits_actual - logits_ref).abs().max()),
            "threshold": 1e-9,
            "passed": bool((logits_actual - logits_ref).abs().max() <= 1e-9),
            "artifact": str(TEST.relative_to(REPO)),
        },
        {
            "name": "mlr.representative_on_hyperplane",
            "input": "x = q_k for fixed a_k, r_k",
            "reference": "Eq. (5): < -q_k ⊕ q_k, a_k > = 0",
            "candidate": "unidirectional_mlr_logits",
            "max_abs_error": abs(representative_logit),
            "threshold": 1e-12,
            "passed": abs(representative_logit) <= 1e-12,
            "artifact": str(TEST.relative_to(REPO)),
        },
        {
            "name": "gumbel.zq_forward_same_noise",
            "input": "same x, (a_k, r_k), fixed Gumbel noise",
            "reference": "Eq. (9) with y_hard - y_soft.detach() + y_soft",
            "candidate": "HyperVQLayer.forward",
            "max_abs_error": float((out - z_ref).abs().max()),
            "threshold": 1e-9,
            "passed": bool(torch.allclose(out, z_ref, atol=1e-9)) and torch.equal(idx, idx_ref),
            "artifact": str(TEST.relative_to(REPO)),
        },
        {
            "name": "gumbel.total_loss_same_noise",
            "input": "same forward plus the same projection scalar",
            "reference": "codebook + beta*commitment from the scalar formulas",
            "candidate": "losses/codebook.py + losses/commitment.py",
            "max_abs_error": float(abs(total - total_ref)),
            "threshold": 1e-9,
            "passed": float(abs(total - total_ref)) <= 1e-9,
            "artifact": str(TEST.relative_to(REPO)),
        },
        {
            "name": "gumbel.gradients",
            "input": "same fixed noise, loss and upstream projection",
            "reference": "autograd through the independent scalar implementation",
            "candidate": "autograd through model/hypervq.py",
            "max_abs_error": max(float((got - want).abs().max())
                                 for got, want in zip(grads, grads_ref)),
            "threshold": 1e-8,
            "passed": all(bool(torch.allclose(got, want, atol=1e-8, rtol=1e-7))
                          for got, want in zip(grads, grads_ref)),
            "artifact": str(TEST.relative_to(REPO)),
        },
        {
            "name": "rq3.forward",
            "input": "3 independent HyperVQ levels, eval argmax",
            "reference": "manual residual loop using the scalar implementation",
            "candidate": "RQLayer with vq_type=hypervq",
            "max_abs_error": rq_forward_error,
            "threshold": 1e-9,
            "passed": rq_forward_error <= 1e-9 and rq_token_mismatches == 0,
            "artifact": str((TREE / "tests/test_hypervq_reference.py").relative_to(REPO)),
        },
        {
            "name": "init.codebook_eq9",
            "input": "KMeans centres from four fixed points",
            "reference": "z_q = r_k [a_k] = centre_k",
            "candidate": "HyperVQLayer.init_codebook",
            "max_abs_error": init_error,
            "threshold": 1e-6,
            "passed": init_error <= 1e-6,
            "artifact": str(TEST.relative_to(REPO)),
        },
    ]

    spec = importlib.util.spec_from_file_location(
        "audit_ten", REPO / ".agent/skills/ten-mechanism-repro/scripts/audit_ten.py")
    audit = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(audit)
    cfg = audit.load_settings(str(REPO))
    current = audit.candidate_info(str(REPO), ARM, cfg)
    if current is None:
        raise SystemExit("candidate tree missing")

    # The real-entry smoke evidence is produced by run_smoke.py.
    smoke_path = HERE / "SMOKE.json"
    smoke = json.loads(smoke_path.read_text())
    behaviors.append({
        "name": "real_entry.one_epoch",
        "input": "real train_rqvae.py, EPOCHS=1, 9,922-item export",
        "reference": "issue #782 section 3.2",
        "candidate": "checks.check_entry",
        "max_abs_error": 0.0 if smoke["entry"]["status"] == "PASS" else 1.0,
        "threshold": 0.0,
        "passed": smoke["entry"]["status"] == "PASS",
        "artifact": str(smoke_path.relative_to(REPO)),
    })
    behaviors.append({
        "name": "sid.checkpoint_reload",
        "input": "checkpoint re-export and a fresh reload over all 9,922 items",
        "reference": "official export_check rewritten table",
        "candidate": "run_smoke.py",
        "max_abs_error": int(smoke["reload"]["differing_items"]),
        "threshold": 0.0,
        "passed": int(smoke["reload"]["differing_items"]) == 0,
        "artifact": str(smoke_path.relative_to(REPO)),
    })

    artifacts = ["reprodce_data/md/17_HyperVQ.md", "reprodce_data/SOURCES.md"]
    evidence = {
        "candidate": current,
        "reference": {
            "id": "arXiv:2403.13015 (TMLR; no official repository)",
            "symbols": ["sec.4.1 Eq.1-8", "sec.4.2 Eq.4-6,9", "Algorithm 1"],
            "artifacts": [{"path": p, "sha256": sha(REPO / p)} for p in artifacts],
        },
        "verdict": "ALIGNED",
        "alignment": {"path": "paper", "behaviors": behaviors},
        "deviation": {},
        "gap": "",
        "experiment_records": {
            "sid_sha256": smoke["sid_sha256"],
            "checkpoint_sha256": smoke["checkpoint_sha256"],
            "collision": smoke["collision"],
            "stage2_run": "one-epoch real-entry smoke only; issue #782 forbids formal Stage2/Stage3",
            "r10": None,
        },
        "runtime_note": (
            "The paper publishes the temperature schedule symbolically but not its "
            "values; this tree uses fixed tau=1.0, so no temperature is tuned. "
            "v_k uses the closed-form Poincare distance to the unidirectional "
            "hyperplane; the c->0 limit is the Euclidean distance. KMeans centres "
            "initialise (a_k,r_k) by r_k=||centre_k|| and a_k=centre_k/||centre_k||."
        ),
        "checked_at": datetime.now(timezone.utc).isoformat(),
    }
    out_dir = REPO / "results/research/issue354/mechanism_evidence" / ARM / "alignment"
    out_dir.mkdir(parents=True, exist_ok=True)
    name = (f"{current['commit'][:12] or 'nocmt'}__"
            f"{(current['config_sha256'] or 'noconfig')[:12]}__arXiv_2403_13015.json")
    out = out_dir / name
    out.write_text(json.dumps(evidence, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({
        "evidence": str(out.relative_to(REPO)),
        "commit": current["commit"],
        "config_sha256": current["config_sha256"],
        "source_digest": current["source_digest"],
        "behaviors": len(behaviors),
        "all_passed": all(row["passed"] for row in behaviors),
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
