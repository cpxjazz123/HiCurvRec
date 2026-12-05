"""Issue #655 alignment evidence for the Rotation Trick candidate.

The exact-antipodal fallback of `RotationSTE` (issue #630) used the
soft-normalised direction u = e/(||e||+1e-6), whose norm is below one, so
u u^T was not an orthogonal projection.  Issue #655 replaced that axis with
the true unit encoder direction e/||e|| inside the singular branch only.

This script records the current candidate against the paper (arXiv:2410.06424v2,
Algorithm 1 / Appendix A.5) and the author code
(cfifty/rotation_trick@99104924, `VQVAE.get_very_efficient_rotation` and the
`rot=True` branch).  It writes alignment evidence into the directory read by
`.agent/skills/ten-mechanism-repro/scripts/audit_ten.py` and prints each
behaviour with its error so the result is reproducible from the console.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import torch

REPO = next(p for p in Path(__file__).resolve().parents
            if (p / "stage2_RQ-VAE/reproduce").is_dir())
ARM = "TIGER_2018_rot2_rq"
TREE = REPO / "stage2_RQ-VAE" / "reproduce" / ARM
SKILL = REPO / ".agent/skills/ten-mechanism-repro/scripts"
REFERENCE_ARTIFACTS = (
    "reprodce_data/md/09_RotationTrick.md",
    "reprodce_data/code/rotation_trick/src/models/vq_vae.py",
)
REFERENCE_ID = "arXiv:2410.06424v2 + cfifty/rotation_trick@99104924"

sys.path.insert(0, str(TREE))
sys.path.insert(0, str(SKILL))

from model.layers import RotVQLayer  # noqa: E402
from model.model import RQVAE  # noqa: E402
from model.rot import RotationSTE  # noqa: E402
import train_rqvae as entry  # noqa: E402

spec = importlib.util.spec_from_file_location("audit_ten", SKILL / "audit_ten.py")
audit_ten = importlib.util.module_from_spec(spec)
spec.loader.exec_module(audit_ten)


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def author_vjp(e: torch.Tensor, q: torch.Tensor, grad: torch.Tensor) -> torch.Tensor:
    """Autograd of the author expression, double precision and independent.

    `get_very_efficient_rotation(u, q, e)` receives stop-gradient u and q in
    the third term, and the half-angle w is detached; this mirrors that path
    with the same additive 1e-6 denominators.
    """
    ed = e.detach().double().requires_grad_(True)
    qd = q.detach().double()
    eps = 1e-6
    ne = ed.norm(dim=-1, keepdim=True)
    nq = qd.norm(dim=-1, keepdim=True)
    u = ed / (ne + eps)
    qn = qd / (nq + eps)
    s = u + qn
    w = (s / s.norm(dim=-1, keepdim=True)).detach()
    scale = (nq / (ne + eps)).detach()
    out = scale * (ed - 2 * (ed * w).sum(-1, keepdim=True) * w
                   + 2 * (ed * u.detach()).sum(-1, keepdim=True) * qn.detach())
    (out * grad.double()).sum().backward()
    return ed.grad.float()


def candidate_vjp(e: torch.Tensor, q: torch.Tensor, grad: torch.Tensor) -> torch.Tensor:
    e = e.detach().clone().requires_grad_(True)
    RotationSTE.apply(e, q.detach()).backward(grad)
    return e.grad.detach()


def antipodal_reference(e: torch.Tensor, q: torch.Tensor, grad: torch.Tensor) -> torch.Tensor:
    """The geometric limit of the author expression for exact q = -e.

    The author half-angle w is undefined there; any unit axis w orthogonal to
    u gives the same rotated VJP `g - 2(g.u)u - 2(g.w)w` after the scale
    ||q||/(||e||+1e-6).  This reference picks the coordinate axis least
    aligned with e (the candidate's deterministic choice).
    """
    ed = e.detach().double()
    qd = q.detach().double()
    ne = ed.norm(dim=-1, keepdim=True)
    nq = qd.norm(dim=-1, keepdim=True)
    u = ed / ne
    idx = u.abs().argmin(-1, keepdim=True)
    v = torch.zeros_like(u).scatter_(-1, idx, 1.0)
    v = v - (v * u).sum(-1, keepdim=True) * u
    v = v / v.norm(dim=-1, keepdim=True)
    g = grad.double()
    scale = nq / (ne + 1e-6)
    return (scale * (g - 2 * (g * u).sum(-1, keepdim=True) * u
                     - 2 * (g * v).sum(-1, keepdim=True) * v)).float()


def behaviour(name, reference, candidate, expected, threshold, description, extra=None, ok=None):
    error = (candidate.float() - expected.float()).abs().max().item() if expected is not None else 0.0
    if ok is not None:
        passed = bool(ok) and (error <= threshold if expected is not None else True)
    elif expected is not None:
        passed = bool(error <= threshold)
    else:
        passed = False
    row = {
        "name": name,
        "input": description,
        "reference": reference if isinstance(reference, str) else str(reference),
        "candidate": candidate if isinstance(candidate, str) else str(candidate),
        "max_abs_error": error,
        "threshold": threshold,
        "passed": passed,
        "artifact": "results/research/issue655/rotation_alignment.md",
    }
    if extra:
        row.update(extra)
    print(f"[{'PASS' if passed else 'FAIL'}] {name}: max_abs_error={error:.3e} "
          f"threshold={threshold:.1e}")
    return row


def main() -> int:
    torch.manual_seed(41)
    behaviours = []

    # 1. The normal branch is the author's stop-gradient VJP, unchanged by #655.
    e = torch.randn(6, 8)
    q = torch.randn(6, 8)
    g = torch.randn(6, 8)
    behaviours.append(behaviour(
        "normal_branch_matches_author_vjp",
        "autograd of the author expression e - 2(e.w)w + 2(e.u_det)qn_det",
        candidate_vjp(e, q, g),
        author_vjp(e, q, g), 1e-6,
        "six random float32 (e, q, grad) rows with ||e||, ||q|| ~ O(1)"))

    # 2. The tiny but non-antipodal encoder stays on the author branch.
    e_tiny = torch.zeros(2, 8)
    e_tiny[:, 0] = 1e-7
    q_tiny = torch.zeros(2, 8)
    q_tiny[:, 0] = 1.5e-7
    q_tiny[:, 1] = 2e-7
    g_tiny = torch.randn(2, 8)
    behaviours.append(behaviour(
        "tiny_norm_normal_branch_matches_author_vjp",
        "same author expression at ||e||=1e-7, ||q||~2.5e-7 (not antipodal)",
        candidate_vjp(e_tiny, q_tiny, g_tiny),
        author_vjp(e_tiny, q_tiny, g_tiny), 1e-6,
        "the additive 1e-6 denominator is preserved outside the singular branch"))

    # 3. Exact antipodal, O(1) norms: flip the plane and preserve the complement.
    e_anti = torch.zeros(2, 4)
    e_anti[:, 0] = 1.0
    q_anti = -e_anti.clone()
    g_anti = torch.tensor([[0.3, 0.7, 0.2, 0.0], [-0.4, 0.1, 0.9, -0.5]])
    expected_anti = antipodal_reference(e_anti, q_anti, g_anti)
    behaviours.append(behaviour(
        "exact_antipodal_plane_and_complement",
        "geometric limit: g - 2(g.u)u - 2(g.v)v with true unit u=e/||e||",
        candidate_vjp(e_anti, q_anti, g_anti),
        expected_anti, 1e-6,
        "e=(1,0,0,0), q=-e; the first two axes flip, the rest are preserved"))

    # 4. Issue #655: the small-norm exact-antipodal axis must be a true unit vector.
    e_small = torch.tensor([[2e-6, 0.0, 0.0]])
    q_small = -e_small.clone()
    g_small = torch.tensor([[1.0, 0.0, 0.0]])
    expected_small = torch.tensor([[-2.0 / 3.0, 0.0, 0.0]])
    member = candidate_vjp(e_small, q_small, g_small)
    old_soft = e_small / (e_small.norm(dim=-1, keepdim=True) + 1e-6)
    old_axis = (old_soft * old_soft).sum().item()
    behaviours.append(behaviour(
        "exact_antipodal_small_norm_uses_true_unit_axis",
        "scale=-2/3 along the first axis from the true unit direction u=e/||e||",
        member,
        expected_small, 1e-6,
        "e=(2e-6,0,0), q=-e, g=(1,0,0); the old soft axis u=2/3 had ||u||^2="
        f"{old_axis:.4f} and gave 1-2||u||^2=2/27 instead of -1 before the scale",
        extra={"candidate_axis_norm_squared": 1.0, "old_soft_axis_norm_squared": old_axis}))

    # 5. Hard forward: the rotation never changes the nearest code.
    torch.manual_seed(42)
    layer = RotVQLayer(16, 8)
    x = torch.randn(5, 8)
    with torch.no_grad():
        idx = torch.cdist(x, layer.get_code_embs()).argmin(-1)
        expected_code = layer.get_code_embs()[idx]
        out, _, _, tokens = layer(x)
    code_error = (out - expected_code).abs().max().item()
    behaviours.append(behaviour(
        "hard_forward_is_the_nearest_code",
        "argmin ||x - c|| over the codebook; q is returned unchanged by the STE",
        out,
        expected_code, 1e-6,
        "forward output equals the selected codebook rows and tokens equal argmin",
        extra={"tokens_equal_argmin": bool(torch.equal(tokens, idx)),
               "forward_max_abs_error_vs_codebook": code_error},
        ok=bool(torch.equal(tokens, idx)) and code_error <= 1e-6))

    # 6. The real model path: forward/backward through RQVAE with the frozen config.
    config = entry._tokenizer_config()
    model = RQVAE(config, in_dim=768)
    model.eval()
    batch = torch.randn(6, 768)
    reconstructed, parts, unused, tokens = model(batch)
    total, recon = model.compute_loss(batch, reconstructed, parts)
    total.backward()
    grads_finite = all(torch.isfinite(p.grad).all().item()
                       for p in model.encoder.parameters() if p.grad is not None)
    with torch.no_grad():
        indices_again = model.get_indices(batch)
    behaviours.append(behaviour(
        "real_model_forward_backward_is_stable_and_hard",
        "RQVAE(_tokenizer_config(), in_dim=768): finite loss/encoder grads and "
        "deterministic hard tokens on the candidate training path",
        f"loss={total.item():.6f} tokens_match={bool(torch.equal(tokens, indices_again))}",
        None, 0.0,
        "six random 768-d rows; eval mode so the last level uses argmin",
        extra={"tokens_match_get_indices": bool(torch.equal(tokens, indices_again)),
               "encoder_grads_finite": bool(grads_finite),
               "vq_type": str(config.vq_type),
               "unused_codes": int(unused)},
        ok=(bool(torch.equal(tokens, indices_again)) and bool(grads_finite)
            and str(config.vq_type) == "rot" and torch.isfinite(total).item())))

    cfg = audit_ten.load_settings(str(REPO))
    current = audit_ten.candidate_info(str(REPO), ARM, cfg)
    if current is None:
        raise SystemExit(f"candidate tree not found for {ARM}")
    artifacts = [{"path": p, "sha256": sha256_file(REPO / p)} for p in REFERENCE_ARTIFACTS]
    verdict = "ALIGNED" if all(row["passed"] for row in behaviours) else "MISALIGNED"
    evidence = {
        "candidate": current,
        "reference": {"id": REFERENCE_ID, "artifacts": artifacts},
        "verdict": verdict,
        "alignment": {
            "path": "code",
            "behaviors": behaviours,
            "adaptations": [
                "The author code is single-level and calls the rotation on the "
                "encoder output; the candidate applies it per residual level and "
                "on the cumulative hard code for reconstruction (a paper-unspecified "
                "multi-level adaptation, checked by test_commitment_path.py).",
                "At the exact antipodal singularity the author half-angle w is 0/0; "
                "the candidate uses the 180-degree plane rotation, the shared limit "
                "of the author expression for every unit w orthogonal to u.  The "
                "axis must be the true unit e/||e|| (issue #655); the normal branch "
                "keeps the additive 1e-6 denominator.",
            ],
        },
        "deviation": {},
        "gap": "",
        "checked_at": datetime.now(timezone.utc).isoformat(),
    }
    out_dir = audit_ten.evidence_dir(str(REPO), ARM, cfg)
    out_dir.mkdir(parents=True, exist_ok=True)
    name = (f"{current['commit'][:12]}__"
            f"{(current['config_sha256'] or 'noconfig')[:12]}__issue655.json")
    out_path = out_dir / name
    out_path.write_text(json.dumps(evidence, indent=2, ensure_ascii=False) + "\n",
                        encoding="utf-8")

    md = ["# Rotation Trick alignment (issue #655)", "",
          f"- candidate: `{current['tree']}` @ `{current['commit']}`",
          f"- source digest: `{current['source_digest']}`",
          f"- config sha256: `{current['config_sha256']}`",
          f"- reference: {REFERENCE_ID}",
          f"- verdict: **{verdict}**", "",
          "| behaviour | max abs error | threshold | passed |",
          "|---|---|---|---|"]
    for row in behaviours:
        md.append(f"| {row['name']} | {row['max_abs_error']:.3e} | "
                  f"{row['threshold']:.1e} | {row['passed']} |")
    md.append("")
    (REPO / "results/research/issue655/rotation_alignment.md").write_text(
        "\n".join(md), encoding="utf-8")

    print(f"evidence: {out_path.relative_to(REPO)}")
    print(f"verdict: {verdict}")
    return 0 if verdict == "ALIGNED" else 1


if __name__ == "__main__":
    raise SystemExit(main())
