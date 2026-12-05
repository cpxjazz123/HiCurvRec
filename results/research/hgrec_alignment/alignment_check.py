"""HG-Rec (group 4) alignment evidence.

Paper: ICML'26 PMLR v306 zhang26ht (md/04_HG-Rec.md).  No author repository is
registered, so this is path B.  Behaviours checked against the paper:

* exp0/log0 on the Poincare ball and the ball-bound distance;
* per-level selection = argmin of the Poincare distance;
* Eq. (7): r_l = r_{l-1} - e_l in the tangent space;
* Eq. (8): quantisation terms are squared Poincare distances with the same
  expmap on both sides, summed over levels;
* reconstruction is d_B(exp(s), exp(s_hat))^2, not Euclidean MSE;
* zero/coincident points and their gradients are finite;
* a checkpoint reload reproduces the SID bitwise.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import torch

REPO = next(p for p in Path(__file__).resolve().parents
            if (p / "stage2_RQ-VAE/reproduce").is_dir())
ARM = "TIGER_2018_hgrec3_rq"
TREE = REPO / "stage2_RQ-VAE/reproduce" / ARM
SKILL = REPO / ".agent/skills/ten-mechanism-repro/scripts"
REFERENCE_ARTIFACTS = ("reprodce_data/md/04_HG-Rec.md",)
REFERENCE_ID = "ICML'26 PMLR v306 zhang26ht"

sys.path.insert(0, str(TREE))
sys.path.insert(0, str(SKILL))

import hyper_rq  # noqa: E402
from hyper_rq import (HyperbolicRQLayer, _ball, _log0, _poincare_dist,  # noqa: E402
                      _squared_poincare)
from losses.quantization import quantization_total  # noqa: E402
from losses.reconstruction import reconstruction_loss  # noqa: E402
from model.model import RQVAE  # noqa: E402
import train_rqvae as entry  # noqa: E402

spec = importlib.util.spec_from_file_location("audit_ten", SKILL / "audit_ten.py")
audit_ten = importlib.util.module_from_spec(spec)
spec.loader.exec_module(audit_ten)


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def behaviour(name, reference, candidate, expected, threshold, description,
              extra=None, ok=None):
    error = 0.0
    if expected is not None:
        error = float((candidate.float() - expected.float()).abs().max())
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
        "artifact": "results/research/hgrec_alignment/hgrec_alignment.md",
    }
    if extra:
        row.update(extra)
    print(f"[{'PASS' if passed else 'FAIL'}] {name}: max_abs_error={error:.3e} "
          f"threshold={threshold:.1e}")
    return row


def paper_paths(rq: HyperbolicRQLayer, z: torch.Tensor):
    """Per-level (residual, picked tangent, tokens) following Eq. (7)."""
    latent = z.view(z.shape[0], rq.codebook_dim)
    cumulative = torch.zeros_like(latent)
    residuals, picked, idxs = [], [], []
    with torch.no_grad():
        for layer in rq.vq_layers:
            cost = _poincare_dist(latent - cumulative, layer.get_code_embs(),
                                  rq.radial_scale, rq.radial_scale)
            ind = cost.argmin(-1)
            residuals.append((latent - cumulative).clone())
            picked.append(layer.get_code_embs()[ind].clone())
            idxs.append(ind.clone())
            cumulative = cumulative + layer.get_code_embs()[ind]
    return residuals, picked, torch.stack(idxs, 1)


def main() -> int:
    behaviours = []
    config = entry._tokenizer_config()
    scale = 1.0

    # 1. exp/log and the ball bound.
    torch.manual_seed(1)
    v = torch.randn(16, 8) * 0.3
    b = _ball(v)
    back = _log0(b)
    finite_zero = torch.isfinite(_ball(torch.zeros(2, 8))).all() & torch.isfinite(
        _log0(torch.zeros(2, 8))).all()
    behaviours.append(behaviour(
        "exp_log_maps_and_ball_bound",
        "Poincare exp0/log0: log0(exp0(v)) = v and ||exp0(v)|| < 1",
        back, v, 1e-6,
        "16 random 8-d tangent vectors with radial scale 1",
        extra={"max_ball_norm": float(b.norm(dim=-1).max()),
               "zero_finite": bool(finite_zero),
               "inverse_max_error": float((back - v).abs().max())},
        ok=(bool((b.norm(dim=-1) < 1.0).all()) and bool(finite_zero))))

    # 2. Selection and residual on the real forward: argmin of the ball distance.
    torch.manual_seed(2)
    model = RQVAE(config, in_dim=768)
    model.eval()
    batch = torch.randn(24, 768)
    z = model.encoder(batch)
    with torch.no_grad():
        _, parts, _, tokens = model.rq(z)
    residuals, picked, ref_tokens = paper_paths(model.rq, z)
    trunc = any(bool((torch.tanh(math.sqrt(hyper_rq.CURVATURE) * scale
                                 * p.norm(dim=-1)) > 1 - 1e-6).any())
                for p in picked)
    behaviours.append(behaviour(
        "selection_is_argmin_of_the_poincare_distance",
        "Eq. (6): c_l = argmin_i d_B(exp(r_{l-1}), exp(e_i)); the residual "
        "fed to each level is z - sum_{j<l} e_j",
        f"tokens match={bool(torch.equal(tokens, ref_tokens))} truncation={trunc}",
        None, 0.0,
        "24 random 768-d items through the real 3-level tokenizer",
        extra={"tokens_match": bool(torch.equal(tokens, ref_tokens)),
               "truncated_pick": trunc},
        ok=bool(torch.equal(tokens, ref_tokens)) and not trunc))

    # 3. Two-level controlled residual: tangent subtraction, not Möbius.
    torch.manual_seed(0)
    cfg2 = SimpleNamespace(codebook_num=2, codebook_dim=4, codebook_size=8,
                           vq_type="vq", beta=0.25, sk_epsilon=-1.0, sk_iters=-1,
                           fix_code_embs=False, ema_decay=0.99)
    rq = HyperbolicRQLayer(cfg2)
    zz = torch.tensor([[0.20, -0.10, 0.30, 0.05]])
    e1 = torch.tensor([0.10, 0.20, -0.05, 0.00])
    with torch.no_grad():
        rq.vq_layers[0].embed.weight.copy_(e1.expand_as(rq.vq_layers[0].embed.weight))
    x, y = -_ball(e1), _ball(zz)
    x2, y2 = x.pow(2).sum(-1, keepdim=True), y.pow(2).sum(-1, keepdim=True)
    xy = (x * y).sum(-1, keepdim=True)
    mobius = _log0(((1 + 2 * xy + y2) * x + (1 - x2) * y)
                   / (1 + 2 * xy + x2 * y2))
    paper = zz - e1
    separate = not torch.allclose(paper, mobius, atol=1e-5)
    with torch.no_grad():
        rq.vq_layers[1].embed.weight[0].copy_(paper[0])
        rq.vq_layers[1].embed.weight[1].copy_(mobius[0])
    _, _, _, tok = rq(zz)
    behaviours.append(behaviour(
        "next_residual_is_tangent_subtraction",
        "Eq. (7): r_1 = r_0 - e_{1,c_1} in the tangent space; the Möbius "
        "displacement is a different point in more than one dimension",
        f"second token={int(tok[0, 1])}",
        None, 0.0,
        "two-level controlled codebooks: row 0 is z-e_1, row 1 is the Möbius image",
        extra={"tangent_subtraction_token": int(tok[0, 1]),
               "mobius_differs": bool(separate)},
        ok=(separate and int(tok[0, 1]) == 0)))

    # 4. Eq. (8) quantisation terms and the level sum.
    commit_max = book_max = 0.0
    for level, layer in enumerate(model.rq.vq_layers):
        ball_res = _ball(residuals[level], radial_scale=model.rq.radial_scale)
        ball_pick = _ball(picked[level], radial_scale=model.rq.radial_scale)
        commit_ref = _squared_poincare(ball_res, ball_pick.detach()).mean()
        book_ref = _squared_poincare(ball_res.detach(), ball_pick).mean()
        commit_max = max(commit_max, abs(float(parts[level][0]) - float(commit_ref)))
        book_max = max(book_max, abs(float(parts[level][1]) - float(book_ref)))
    total = quantization_total(parts, float(config.beta))
    total_ref = sum(float(c + float(config.beta) * cm) for cm, c in parts)
    behaviours.append(behaviour(
        "quantisation_terms_match_eq8_and_sum",
        "Eq. (8): sum_l d_B(sg[r],e)^2 + beta d_B(r,sg[e])^2 with the same "
        "expmap on both sides; the levels are summed, not averaged",
        total, torch.tensor(total_ref), 1e-5,
        "the 24-item real forward, three levels",
        extra={"commit_max_error": commit_max, "book_max_error": book_max,
               "level_sum": float(total), "reference_sum": total_ref},
        ok=(commit_max <= 1e-5 and book_max <= 1e-5)))

    # 5. Hyperbolic reconstruction against the explicit distance.
    torch.manual_seed(3)
    target = torch.randn(8, 768) * 0.02
    recon = target + 0.01 * torch.randn(8, 768)
    got = reconstruction_loss(recon, target)
    ref = _squared_poincare(_ball(target), _ball(recon)).mean()
    euclid = (recon - target).pow(2).sum(-1).mean()
    behaviours.append(behaviour(
        "reconstruction_is_the_squared_poincare_distance",
        "Eq. (8): L_recon = d_B(exp(s), exp(s_hat))^2",
        got, ref, 1e-6,
        "eight 768-d targets and decoder outputs at the real scale",
        extra={"euclidean_value": float(euclid),
               "difference_from_euclidean": abs(float(got) - float(euclid))},
        ok=abs(float(got) - float(euclid)) > 1e-6))

    # 6. Zero and coincident points with finite gradients (#436 contract).
    at_zero = torch.zeros(3, 8, requires_grad=True)
    loss_zero = reconstruction_loss(at_zero, torch.zeros(3, 8))
    loss_zero.backward()
    grad_finite = bool(torch.isfinite(at_zero.grad).all())
    coincident = torch.randn(4, 8) * 0.1
    d_zero = _squared_poincare(_ball(coincident), _ball(coincident))
    behaviours.append(behaviour(
        "zero_and_coincident_points_are_finite",
        "exp0(0)=0, d_B(x,x)=0, and the zero-point reconstruction gradient is finite",
        f"zero_loss={float(loss_zero.detach()):.1e} max_self_distance={float(d_zero.max().detach()):.1e}",
        None, 0.0,
        "three zero points and four coincident points",
        extra={"zero_loss": float(loss_zero),
               "max_self_distance": float(d_zero.max()),
               "grad_finite": grad_finite},
        ok=(grad_finite and float(d_zero.max()) <= 1e-10)))

    # 7. Checkpoint reload reproduces the SID and the radial buffer.
    torch.manual_seed(4)
    reload_model = RQVAE(config, in_dim=768)
    reload_model.eval()
    init_emb = torch.randn(600, 768)
    reload_model.init_codebook(init_emb)
    state = reload_model.state_dict()
    scale_before = reload_model.rq.radial_scale
    clone = RQVAE(config, in_dim=768)
    clone.load_state_dict(state)
    reload_model.eval()
    clone.eval()
    with torch.no_grad():
        t1 = reload_model.get_indices(batch)
        t2 = clone.get_indices(batch)
    behaviours.append(behaviour(
        "checkpoint_reload_reproduces_the_sid",
        "the checkpoint carries the codebooks and the fixed radial-scale "
        "buffers; a reloaded model exports the same tokens",
        f"tokens_equal={bool(torch.equal(t1, t2))}",
        None, 0.0,
        "600-item k-means initialisation, then the 24-item probe batch",
        extra={"tokens_equal": bool(torch.equal(t1, t2)),
               "radial_scale_before": scale_before,
               "radial_scale_after": clone.rq.radial_scale},
        ok=(bool(torch.equal(t1, t2))
            and abs(scale_before - clone.rq.radial_scale) < 1e-9)))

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
            "path": "paper",
            "behaviors": behaviours,
            "adaptations": [
                "The paper writes exp_o^c and d_B with the curvature c; the "
                "candidate uses c=1 and one fixed radial scale s, applied to "
                "both sides of selection and of the quantisation terms.  The "
                "scale keeps the latent ball image inside the resolvable band "
                "and is stored as a checkpoint buffer.",
                "Per-level codebook sizes follow the frozen candidate config; "
                "the paper's differential-length strategy is a separate "
                "hyperparameter choice.",
            ],
        },
        "deviation": {},
        "gap": "",
        "checked_at": datetime.now(timezone.utc).isoformat(),
    }
    out_dir = audit_ten.evidence_dir(str(REPO), ARM, cfg)
    out_dir.mkdir(parents=True, exist_ok=True)
    name = (f"{current['commit'][:12]}__"
            f"{(current['config_sha256'] or 'noconfig')[:12]}__issue658.json")
    out_path = out_dir / name
    out_path.write_text(json.dumps(evidence, indent=2, ensure_ascii=False) + "\n",
                        encoding="utf-8")

    md = ["# HG-Rec alignment (group 4)", "",
          f"- candidate: `{current['tree']}` @ `{current['commit']}`",
          f"- source digest: `{current['source_digest']}`",
          f"- config sha256: `{current['config_sha256']}`",
          f"- reference: {REFERENCE_ID}", f"- verdict: **{verdict}**", "",
          "| behaviour | max abs error | threshold | passed |",
          "|---|---|---|---|"]
    for row in behaviours:
        md.append(f"| {row['name']} | {row['max_abs_error']:.3e} | "
                  f"{row['threshold']:.1e} | {row['passed']} |")
    md.append("")
    (REPO / "results/research/hgrec_alignment/hgrec_alignment.md").write_text(
        "\n".join(md), encoding="utf-8")

    print(f"evidence: {out_path.relative_to(REPO)}")
    print(f"verdict: {verdict}")
    return 0 if verdict == "ALIGNED" else 1


if __name__ == "__main__":
    raise SystemExit(main())
