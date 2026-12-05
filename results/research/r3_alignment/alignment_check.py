"""R3-VAE (group 7) alignment evidence.

Paper: arXiv:2604.11440v3 (md/07_R3-VAE.md).  Path B behaviours:

* reference projection alpha=<z,r>/||r||^2, e0=z-alpha r;
* rating s_k=<e,c_k>/(||e|| ||c_k||), full softmax weights w, soft
  quantisation e_hat=sum w_k c_k and residual e_l=e_{l-1}-e_hat;
* SID = argmax w per level;
* SC Eq. (9) and PD Eq. (10), L_metric=-SC+PD, lambda=0.01;
* no STE: the soft weights and the reference vector carry gradients;
* codebook initialisation by residual KMeans and checkpoint reload.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import torch
import torch.nn.functional as F
from sklearn.cluster import KMeans

REPO = next(p for p in Path(__file__).resolve().parents
            if (p / "stage2_RQ-VAE/reproduce").is_dir())
ARM = "TIGER_2018_r3_rq"
TREE = REPO / "stage2_RQ-VAE/reproduce" / ARM
SKILL = REPO / ".agent/skills/ten-mechanism-repro/scripts"
REFERENCE_ARTIFACTS = ("reprodce_data/md/07_R3-VAE.md",)
REFERENCE_ID = "arXiv:2604.11440v3"

sys.path.insert(0, str(TREE))
sys.path.insert(0, str(SKILL))

import r3  # noqa: E402
from model import RQVAE  # noqa: E402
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
        error = float((candidate.detach().float() - expected.detach().float()).abs().max())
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
        "artifact": "results/research/r3_alignment/r3_alignment.md",
    }
    if extra:
        row.update(extra)
    print(f"[{'PASS' if passed else 'FAIL'}] {name}: max_abs_error={error:.3e} "
          f"threshold={threshold:.1e}")
    return row


def manual_rates(rq, z):
    _, residual, base = r3.reference_projection(z, rq.ref)
    cumulative = base
    tokens = []
    for layer in rq.vq_layers:
        _, weights = r3.rating_weights(residual, layer.get_code_embs())
        picked = weights @ layer.get_code_embs()
        tokens.append(weights.argmax(-1))
        cumulative = cumulative + picked
        residual = residual - picked
    return torch.stack(tokens, 1), cumulative


def main() -> int:
    behaviours = []
    config = entry._tokenizer_config()

    # 1. Reference projection.
    torch.manual_seed(1)
    z = torch.randn(5, 8)
    ref = torch.randn(8)
    alpha, e0, base = r3.reference_projection(z, ref)
    expected_alpha = (z * ref).sum(-1, keepdim=True) / ref.pow(2).sum()
    behaviours.append(behaviour(
        "reference_projection_matches_the_paper",
        "Sec. 3.1: alpha=<z,r>/||r||^2, e0=z-alpha r",
        alpha, expected_alpha, 1e-6,
        "five random 8-d latents and one reference vector",
        extra={"e0_error": float((e0 - (z - expected_alpha * ref)).abs().max())}))

    # 2. Rating weights and soft residual.
    torch.manual_seed(2)
    residual = torch.randn(4, 8)
    codes = torch.randn(16, 8)
    scores, weights = r3.rating_weights(residual, codes)
    ref_scores = F.normalize(residual, dim=-1) @ F.normalize(codes, dim=-1).t()
    ref_weights = torch.softmax(ref_scores, dim=-1)
    behaviours.append(behaviour(
        "rating_is_normalised_dot_softmax",
        "Sec. 3.2: s_k=<e,c_k>/(||e|| ||c_k||), w=softmax_k(s_k), "
        "e_hat=sum_k w_k c_k",
        weights, ref_weights, 1e-6,
        "four residuals, sixteen codewords",
        extra={"score_error": float((scores - ref_scores).abs().max()),
               "weights_sum_error": float((weights.sum(-1) - 1).abs().max()),
               "picked": (weights @ codes).shape}))

    # 3. Real two-segment selection and cumulative reconstruction.
    torch.manual_seed(3)
    model = RQVAE(config, in_dim=64)
    batch = torch.randn(12, 64)
    with torch.no_grad():
        z = model.encoder(batch)
        tokens, cumulative = manual_rates(model.rq, z)
        quantized, _, _, got_tokens = model.rq(z)
    behaviours.append(behaviour(
        "sid_is_the_argmax_and_cumulative_is_alpha_r_plus_sum",
        "Sec. 3.2: per-level SID=argmax_k w_k; z_hat=alpha r + sum_l e_hat_l",
        got_tokens, tokens, 0.0,
        "12 random 64-d items through the real R3RQLayer",
        extra={"tokens_equal": bool(torch.equal(got_tokens, tokens)),
               "cumulative_error": float((quantized - cumulative).abs().max()),
               "levels": got_tokens.shape[1]},
        ok=(bool(torch.equal(got_tokens, tokens))
            and float((quantized - cumulative).abs().max()) <= 1e-6)))

    # 4. SC/PD equations.
    q = torch.tensor([[1.0, 0.0], [0.9, 0.1], [0.0, 1.0], [0.1, 0.9]])
    p = torch.tensor([[1.0, 0.0], [0.8, 0.2], [0.0, 1.0], [0.2, 0.8]])
    cluster = torch.tensor([0, 0, 1, 1])
    sc = r3.semantic_cohesion(q, cluster)
    ref_sc = ((F.normalize(q[:2], dim=-1) @ F.normalize(q[:2], dim=-1).t())[0, 1]
              + (F.normalize(q[2:], dim=-1) @ F.normalize(q[2:], dim=-1).t())[0, 1]) / 2
    pd = r3.preference_discrimination(p, cluster)
    c0, c1 = F.normalize(p[:2].mean(0), dim=-1), F.normalize(p[2:].mean(0), dim=-1)
    ref_pd = torch.log(torch.exp(-2.0 * (1.0 - c0 @ c1)))
    behaviours.append(behaviour(
        "sc_pd_match_the_equations",
        "Eq. (9)-(10): SC is the mean intra-cluster pairwise cosine of q; "
        "PD=log mean exp(-2(1-cos(p_centroid_a,p_centroid_b)))",
        torch.stack([sc, pd]), torch.stack([ref_sc, ref_pd]), 1e-6,
        "two clusters of two items",
        extra={"sc": float(sc), "pd": float(pd),
               "metric": float(r3.metric_losses(q, p, cluster)),
               "lambda": r3.LAMBDA_METRIC}))

    # 5. No STE: soft weights and the reference carry gradients.
    torch.manual_seed(5)
    model2 = RQVAE(config, in_dim=64)
    batch2 = torch.randn(10, 64)
    recon, metric, _, _ = model2(batch2)
    loss = F.mse_loss(recon, batch2) + metric
    loss.backward()
    ref_grad = float(model2.rq.ref.grad.abs().sum())
    code_grads = [float(layer.embed.weight.grad.abs().sum())
                  for layer in model2.rq.vq_layers]
    behaviours.append(behaviour(
        "soft_rating_has_no_ste_and_trains_ref_and_codebooks",
        "Sec. 3.2: the softmax weights make the codeword mix differentiable; "
        "no straight-through estimator is used",
        f"ref={ref_grad:.3e} codes={code_grads}",
        None, 0.0,
        "forward + MSE + lambda L_metric on 10 items",
        extra={"ref_grad": ref_grad, "code_grads": code_grads,
               "metric_weighted": float(metric.detach())},
        ok=(ref_grad > 0 and all(g > 0 for g in code_grads))))

    # 6. Codebook initialisation by residual KMeans.
    torch.manual_seed(6)
    model3 = RQVAE(config, in_dim=64)
    init = torch.randn(400, 64)
    with torch.no_grad():
        z0 = model3.encoder(init)
        _, e0, _ = r3.reference_projection(z0, model3.rq.ref)
    model3.init_codebook(init)
    residual = e0
    errors = []
    for layer in model3.rq.vq_layers:
        centers = KMeans(n_clusters=layer.n_embed, n_init="auto", random_state=42).fit(
            residual.detach().cpu().numpy()).cluster_centers_
        errors.append(float((layer.get_code_embs().detach().cpu().numpy()
                             - centers).__abs__().max()))
        _, weights = r3.rating_weights(residual, layer.get_code_embs())
        idx = weights.argmax(-1)
        residual = residual - layer.get_code_embs()[idx]
    behaviours.append(behaviour(
        "init_codebook_is_residual_kmeans",
        "Sec. 3.2: C1=KMeans(e0), C_l=KMeans(residual of level l-1)",
        f"max_error={max(errors):.3e}",
        None, 0.0,
        "400 items, three 256-way codebooks",
        extra={"max_error": max(errors), "levels": len(errors)},
        ok=max(errors) <= 1e-4))

    # 7. Reload reproduces the SID.
    clone = RQVAE(config, in_dim=64)
    clone.load_state_dict(model2.state_dict())
    model2.eval()
    clone.eval()
    with torch.no_grad():
        t1 = model2.get_indices(batch2)
        t2 = clone.get_indices(batch2)
    behaviours.append(behaviour(
        "checkpoint_reload_reproduces_the_sid",
        "the reference vector and rating codebooks are checkpointed; a reload "
        "exports the same SID",
        f"equal={bool(torch.equal(t1, t2))}",
        None, 0.0,
        "10 items after the real forward",
        extra={"tokens_equal": bool(torch.equal(t1, t2))},
        ok=bool(torch.equal(t1, t2))))

    cfg_audit = audit_ten.load_settings(str(REPO))
    current = audit_ten.candidate_info(str(REPO), ARM, cfg_audit)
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
                "The paper's reference vector lives in the input embedding "
                "space. The candidate applies the same alpha/e0 equations in "
                "the tokenizer latent space (32-d), then decodes alpha r + "
                "sum e_hat with the frozen MLP decoder; this is a dimension "
                "adaptation of the same mechanism.",
                "The paper does not define the preference vector p used by "
                "PD. The candidate uses the input item embedding as p and "
                "clusters by the first SID code; recorded as an adaptation.",
                "lambda=0.01 follows the paper's Sec. 4.2 setting.",
            ],
        },
        "deviation": {},
        "gap": "",
        "checked_at": datetime.now(timezone.utc).isoformat(),
    }
    out_dir = audit_ten.evidence_dir(str(REPO), ARM, cfg_audit)
    out_dir.mkdir(parents=True, exist_ok=True)
    name = (f"{current['commit'][:12]}__"
            f"{(current['config_sha256'] or 'noconfig')[:12]}__issue660.json")
    out_path = out_dir / name
    out_path.write_text(json.dumps(evidence, indent=2, ensure_ascii=False) + "\n",
                        encoding="utf-8")

    md = ["# R3-VAE alignment (group 7)", "",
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
    (REPO / "results/research/r3_alignment/r3_alignment.md").write_text(
        "\n".join(md), encoding="utf-8")

    print(f"evidence: {out_path.relative_to(REPO)}")
    print(f"verdict: {verdict}")
    return 0 if verdict == "ALIGNED" else 1


if __name__ == "__main__":
    raise SystemExit(main())
