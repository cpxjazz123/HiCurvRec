"""GRIT-VQ (group 8) alignment evidence.

Paper: arXiv:2602.01140 (md/08_GRIT-VQ.md).  No author repository is
registered; path B.  Behaviours checked:

* Eq. (2): z_q = z + r(z_hat,z) sg[(z_hat-z)/r] with the power radius
  r = ||z_hat-z||^alpha, alpha=0.5; hard forward;
* Sec. 4.3: E' = row_normalise(M E W), M = A B^T of rank r << K, and the
  spectral clipping of W;
* the shared transform couples every codeword's gradient;
* real RQVAE forward/backward and checkpoint-reload SID.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import torch

REPO = next(p for p in Path(__file__).resolve().parents
            if (p / "stage2_RQ-VAE/reproduce").is_dir())
ARM = "TIGER_2018_grit3_rq"
TREE = REPO / "stage2_RQ-VAE/reproduce" / ARM
SKILL = REPO / ".agent/skills/ten-mechanism-repro/scripts"
REFERENCE_ARTIFACTS = ("reprodce_data/md/08_GRIT-VQ.md",)
REFERENCE_ID = "arXiv:2602.01140"

sys.path.insert(0, str(TREE))
sys.path.insert(0, str(SKILL))

from model.grit import grit_surrogate, power_radius  # noqa: E402
from model.layers import GritVQLayer  # noqa: E402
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
        "artifact": "results/research/grit_alignment/grit_alignment.md",
    }
    if extra:
        row.update(extra)
    print(f"[{'PASS' if passed else 'FAIL'}] {name}: max_abs_error={error:.3e} "
          f"threshold={threshold:.1e}")
    return row


def main() -> int:
    behaviours = []

    # 1. Radius surrogate: hard forward value and the formula's gradient.
    torch.manual_seed(1)
    z = torch.randn(4, 6, requires_grad=True)
    z_hat = torch.randn(4, 6)
    out = grit_surrogate(z, z_hat, alpha=0.5)
    out.sum().backward()
    got_grad = z.grad.clone()
    z2 = z.detach().clone().requires_grad_(True)
    delta = z_hat - z2
    r = delta.flatten(1).norm(dim=1, keepdim=True).clamp_min(1e-8) ** 0.5
    ref = z2 + r * (delta / r).detach()
    ref.sum().backward()
    behaviours.append(behaviour(
        "radius_surrogate_matches_eq2",
        "Eq. (2): z_q = z + r(z_hat,z) sg[(z_hat-z)/r], r=||z_hat-z||^0.5",
        got_grad, z2.grad, 1e-6,
        "four random 6-d latent/codeword pairs",
        extra={"hard_forward_equal": bool(torch.allclose(out, z_hat)),
               "radius_alpha": 0.5,
               "value_max_error": float((out - z_hat).abs().max().detach())},
        ok=bool(torch.allclose(out, z_hat, atol=1e-6))))

    # 2. Integrated transform: row_normalise(M E W), M=A B^T, rank << K.
    torch.manual_seed(2)
    layer = GritVQLayer(16, 8)
    with torch.no_grad():
        layer.embed.weight.copy_(torch.randn_like(layer.embed.weight))
        layer.mix_a.copy_(torch.randn_like(layer.mix_a))
        layer.mix_b.copy_(torch.randn_like(layer.mix_b))
        layer.transform.weight.copy_(torch.eye(8) * 0.5)
    mix = layer.mix_a @ layer.mix_b.t()
    raw = mix @ layer.embed.weight @ layer.effective_w().t()
    ref = raw / raw.norm(dim=-1, keepdim=True)
    behaviours.append(behaviour(
        "transform_is_row_normalised_low_rank_mew",
        "Sec. 4.3: E' = row_normalise((A B^T) E W), A,B in R^{K x r}, r << K "
        "and W shared across codes",
        layer.get_code_embs(), ref, 1e-6,
        "K=16, d=8, rank=8, random low-rank mix and W=0.5 I",
        extra={"rank": layer.rank, "n_codes": layer.n_embed,
               "mix_shape": list(layer.mix_a.shape)}))

    # 3. Spectral clipping: ||W||_2 <= bound.
    torch.manual_seed(3)
    clipped = GritVQLayer(16, 8)
    with torch.no_grad():
        clipped.transform.weight.mul_(20.0)
    sigma = torch.linalg.matrix_norm(clipped.effective_w(), ord=2)
    behaviours.append(behaviour(
        "spectral_clip_bounds_effective_w",
        "Sec. 4.3: a mild spectral constraint on W; ||W_eff||_2 <= 1",
        sigma.detach(), torch.tensor(1.0), 2e-5,
        "W scaled to 20x the identity before the forward",
        extra={"sigma": float(sigma.detach()),
               "bound": clipped.spectral_bound}))

    # 4. The shared transform couples codeword gradients.
    torch.manual_seed(4)
    layer2 = GritVQLayer(16, 8)
    for p in layer2.parameters():
        p.grad = None
    codes = layer2.get_code_embs()
    codes[0].sum().backward()
    row_grads = layer2.embed.weight.grad.abs().sum(-1)
    others = float(row_grads[1:].sum())
    mix_grad = float(layer2.mix_a.grad.abs().sum() + layer2.mix_b.grad.abs().sum())
    w_grad = float(layer2.transform.weight.grad.abs().sum())
    behaviours.append(behaviour(
        "integrated_transform_couples_codeword_gradients",
        "one transformed code's loss reaches the raw codebook through the "
        "shared M and W, not only its own row",
        f"other_rows={others:.3e} mix={mix_grad:.3e} w={w_grad:.3e}",
        None, 0.0,
        "loss = sum of transformed code 0 only",
        extra={"other_row_grad": others, "mix_grad": mix_grad,
               "w_grad": w_grad},
        ok=(others > 0 and mix_grad > 0 and w_grad > 0)))

    # 5. Hard forward: SID is the argmin over transformed codes.
    torch.manual_seed(5)
    layer3 = GritVQLayer(16, 8)
    x = torch.randn(12, 8)
    with torch.no_grad():
        codes = layer3.get_code_embs()
        idx = torch.cdist(x, codes).argmin(-1)
        out, _, _, tokens = layer3(x)
    behaviours.append(behaviour(
        "hard_forward_is_the_transformed_argmin",
        "the hard assignment operates on the transformed codebook C'; the "
        "surrogate only changes the backward",
        tokens, idx, 0.0,
        "12 random 8-d latents, 16 transformed codes",
        extra={"tokens_match": bool(torch.equal(tokens, idx)),
               "output_is_code": bool(torch.allclose(
                   torch.nn.functional.embedding(idx, codes), out, atol=1e-6))},
        ok=(bool(torch.equal(tokens, idx)) and bool(torch.allclose(
            torch.nn.functional.embedding(idx, codes), out, atol=1e-6)))))

    # 6. Real RQVAE forward/backward and reload.
    torch.manual_seed(6)
    config = entry._tokenizer_config()
    model = RQVAE(config, in_dim=64)
    model.train()
    batch = torch.randn(16, 64)
    recon, parts, _, tokens = model(batch)
    total, _ = model.compute_loss(batch, recon, parts)
    total.backward()
    finite = all(torch.isfinite(p.grad).all().item()
                 for p in model.parameters() if p.grad is not None)
    enc_grad = sum(float(p.grad.abs().sum()) for p in model.encoder.parameters()
                   if p.grad is not None)
    clone = RQVAE(config, in_dim=64)
    clone.load_state_dict(model.state_dict())
    model.eval()
    clone.eval()
    with torch.no_grad():
        t1 = model.get_indices(batch)
        t2 = clone.get_indices(batch)
    behaviours.append(behaviour(
        "real_path_forward_backward_and_reload",
        "the real RQVAE path trains the transform/mix with finite gradients "
        "and a reloaded checkpoint exports the same SID",
        f"enc_grad={enc_grad:.3e} tokens_equal={bool(torch.equal(t1, t2))}",
        None, 0.0,
        "16 random 64-d items through the candidate config",
        extra={"encoder_grad": enc_grad, "finite": finite,
               "tokens_equal": bool(torch.equal(t1, t2)),
               "mix_params": ["mix_a", "mix_b"]},
        ok=(enc_grad > 0 and finite and bool(torch.equal(t1, t2)))))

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
                "The paper's linear M uses rank r << K. The candidate uses "
                "rank 8 for the 16-way codebooks and 8 for the 256-way "
                "codebooks; the rank is a complexity choice, not a learned "
                "output dimension.",
                "The paper specifies a mild spectral constraint on W without "
                "a numeric bound; the candidate clips to ||W||_2 <= 1 with a "
                "stop-gradient scale.",
                "The paper uses no auxiliary losses by default. The candidate "
                "keeps the baseline commitment/codebook terms as the paper's "
                "optional regularizers; the radius surrogate is the encoder "
                "gradient path.",
            ],
        },
        "deviation": {},
        "gap": "",
        "checked_at": datetime.now(timezone.utc).isoformat(),
    }
    out_dir = audit_ten.evidence_dir(str(REPO), ARM, cfg_audit)
    out_dir.mkdir(parents=True, exist_ok=True)
    name = (f"{current['commit'][:12]}__"
            f"{(current['config_sha256'] or 'noconfig')[:12]}__issue661.json")
    out_path = out_dir / name
    out_path.write_text(json.dumps(evidence, indent=2, ensure_ascii=False) + "\n",
                        encoding="utf-8")

    md = ["# GRIT alignment (group 8)", "",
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
    (REPO / "results/research/grit_alignment/grit_alignment.md").write_text(
        "\n".join(md), encoding="utf-8")

    print(f"evidence: {out_path.relative_to(REPO)}")
    print(f"verdict: {verdict}")
    return 0 if verdict == "ALIGNED" else 1


if __name__ == "__main__":
    raise SystemExit(main())
