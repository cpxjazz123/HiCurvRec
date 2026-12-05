"""DRQ-VAE (group 6) alignment evidence.

Paper: arXiv:2606.01844v1 (md/06_DRQ.md).  No author repository is registered,
so this is path B.  Behaviours checked against the paper:

* stage 1 is a continuous VAE: decoder(encoder(x)) with the reconstruction
  objective; no commitment loss and no STE gradient into the quantizer;
* stage 2 is post-hoc residual K-Means on the frozen encoder output, with the
  centroids replacing the codebooks;
* Eq. (1) O_pi = sum_ij pi_i pi_j exp(-||c_i-c_j||^2/(4 sigma^2)) and
  K_eff = 1/O_pi are reproduced as diagnostics;
* the saved checkpoint (codebooks fitted) reproduces the exported SID.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from sklearn.cluster import KMeans

REPO = next(p for p in Path(__file__).resolve().parents
            if (p / "stage2_RQ-VAE/reproduce").is_dir())
ARM = "TIGER_2018_drqk_rq"
TREE = REPO / "stage2_RQ-VAE/reproduce" / ARM
SKILL = REPO / ".agent/skills/ten-mechanism-repro/scripts"
REFERENCE_ARTIFACTS = ("reprodce_data/md/06_DRQ.md",)
REFERENCE_ID = "arXiv:2606.01844v1"

sys.path.insert(0, str(TREE))
sys.path.insert(0, str(SKILL))

import drqk  # noqa: E402
from model import RQVAE  # noqa: E402

spec = importlib.util.spec_from_file_location("audit_ten", SKILL / "audit_ten.py")
audit_ten = importlib.util.module_from_spec(spec)
spec.loader.exec_module(audit_ten)


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def cfg(dim=768):
    return SimpleNamespace(hidden_sizes=(512, 256, 128), codebook_num=3,
                           codebook_size=(256, 256, 256), codebook_dim=32,
                           dropout=0.0, beta=0.25, vq_type="vq",
                           ema_decay=0.99, fix_code_embs=False,
                           sk_epsilon=0.003, sk_iters=50)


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
        "artifact": "results/research/drq_alignment/drq_alignment.md",
    }
    if extra:
        row.update(extra)
    print(f"[{'PASS' if passed else 'FAIL'}] {name}: max_abs_error={error:.3e} "
          f"threshold={threshold:.1e}")
    return row


def main() -> int:
    behaviours = []

    # 1. Stage 1: continuous VAE, no quantizer in the graph.
    torch.manual_seed(0)
    model = RQVAE(cfg(), in_dim=768)
    model.eval()
    batch = torch.randn(32, 768)
    got = drqk.continuous_reconstruction(model, batch)
    ref = model.decoder(model.encoder(batch))
    loss = (got - batch).pow(2).mean()
    loss.backward()
    rq_grads = [p.grad for layer in model.rq.vq_layers for p in layer.parameters()]
    enc_grad = sum(float(p.grad.abs().sum()) for p in model.encoder.parameters()
                   if p.grad is not None)
    dec_grad = sum(float(p.grad.abs().sum()) for p in model.decoder.parameters()
                   if p.grad is not None)
    behaviours.append(behaviour(
        "stage1_is_a_continuous_vae",
        "paper Sec. 4: L = E||x - D(E(x))||^2, no commitment loss and no STE "
        "gradient into the quantizer",
        got, ref, 1e-6,
        "32 random 768-d items through the real encoder/decoder",
        extra={"max_reconstruction_error": float((got - ref).abs().max()),
               "encoder_grad": enc_grad, "decoder_grad": dec_grad,
               "rq_grad_leak": any(g is not None and float(g.abs().sum()) > 0
                                   for g in rq_grads)},
        ok=(enc_grad > 0 and dec_grad > 0
            and all(g is None or float(g.abs().sum()) == 0.0 for g in rq_grads))))

    # 2. Stage 2: residual K-Means equals an independent sklearn refit.
    torch.manual_seed(1)
    model2 = RQVAE(cfg(), in_dim=768)
    model2.eval()
    emb = torch.randn(600, 768)
    with torch.no_grad():
        z = model2.encoder(emb)
    report = drqk.residual_kmeans_refit(model2, emb, seed=42)
    residual = z.clone()
    level_errors = []
    residual_norms = []
    manual_tokens = []
    for level, layer in enumerate(model2.rq.vq_layers):
        centers = KMeans(n_clusters=layer.n_embed, n_init=1,
                         random_state=42 + level, max_iter=300).fit(
            residual.detach().cpu().numpy()).cluster_centers_
        level_errors.append(float(
            (layer.embed.weight.detach().cpu().numpy() - centers).__abs__().max()))
        idx = torch.argmin(layer._distances(residual), dim=-1)
        manual_tokens.append(idx)
        residual = residual - layer.embed.weight[idx]
        residual_norms.append(float(residual.norm(dim=-1).mean()))
    with torch.no_grad():
        codes = model2.rq(z)[3]
    manual = torch.stack(manual_tokens, 1)
    behaviours.append(behaviour(
        "posthoc_residual_kmeans_matches_the_paper",
        "Sec. 4: level-1 K-Means on z, then residual K-Means per level; the "
        "centroids replace the codebooks and the SID is exported from them",
        f"max_centroid_error={max(level_errors):.3e}",
        None, 0.0,
        "600 frozen encoder outputs, three 256-way levels, seed 42",
        extra={"max_centroid_error": max(level_errors),
               "residual_norms": residual_norms,
               "nonincreasing_residual": all(
                   residual_norms[i] >= residual_norms[i + 1]
                   for i in range(len(residual_norms) - 1)),
               "tokens_match_manual": bool(torch.equal(codes, manual)),
               "report_levels": len(report["levels"])},
        ok=(max(level_errors) <= 1e-4 and bool(torch.equal(codes, manual))
            and all(residual_norms[i] >= residual_norms[i + 1]
                    for i in range(len(residual_norms) - 1)))))

    # 3. Eq. (1) diagnostics.
    torch.manual_seed(2)
    codebook = torch.randn(16, 8)
    prior = torch.softmax(torch.randn(16), dim=0)
    sigma2 = 0.5
    got = drqk.overlap_rate(codebook, prior, sigma2)
    dist2 = (codebook[:, None, :] - codebook[None, :, :]).pow(2).sum(-1)
    ref = (prior[:, None] * prior[None, :]
           * torch.exp(-dist2 / (4.0 * sigma2))).sum()
    keff = drqk.effective_codebook_size(codebook, prior, sigma2)
    behaviours.append(behaviour(
        "overlap_rate_and_keff_match_eq1",
        "Eq. (1): O_pi = sum_ij pi_i pi_j exp(-||c_i-c_j||^2/(4 sigma^2)); "
        "K_eff = 1/O_pi",
        got, ref.double(), 1e-8,
        "16 codewords, a simplex prior, sigma^2=0.5",
        extra={"o_pi": float(got), "k_eff": float(keff),
               "keff_matches_inverse": abs(float(keff) - 1.0 / float(got)) < 1e-8},
        ok=abs(float(keff) - 1.0 / float(got)) < 1e-8))

    # 4. The fitted checkpoint reproduces the exported SID.
    clone = RQVAE(cfg(), in_dim=768)
    clone.load_state_dict(model2.state_dict())
    model2.eval()
    clone.eval()
    with torch.no_grad():
        t1 = model2.get_indices(emb[:128])
        t2 = clone.get_indices(emb[:128])
    behaviours.append(behaviour(
        "fitted_checkpoint_reproduces_the_sid",
        "the refitted centroids are saved in the codebook parameters; a reload "
        "exports the same SID bitwise",
        f"equal={bool(torch.equal(t1, t2))}",
        None, 0.0,
        "128 items after the post-hoc residual K-Means fit",
        extra={"tokens_equal": bool(torch.equal(t1, t2)),
               "unique_triples": len({tuple(int(v) for v in row)
                                      for row in t1.tolist()})},
        ok=bool(torch.equal(t1, t2))))

    # 5. The real stage-2 path: continuous gradient step then refit + export.
    torch.manual_seed(3)
    model3 = RQVAE(cfg(), in_dim=768)
    model3.train()
    opt = torch.optim.AdamW(model3.parameters(), lr=1e-3)
    batch3 = torch.randn(64, 768)
    opt.zero_grad(set_to_none=True)
    recon = drqk.continuous_reconstruction(model3, batch3)
    vae_loss = (recon - batch3).pow(2).mean()
    vae_loss.backward()
    opt.step()
    drqk.residual_kmeans_refit(model3, torch.randn(300, 768), seed=42)
    model3.eval()
    with torch.no_grad():
        sid = model3.get_indices(torch.randn(64, 768))
    behaviours.append(behaviour(
        "real_continuous_step_then_refit_export",
        "one real continuous optimisation step, then the paper's post-hoc "
        "residual K-Means and the SID export",
        f"vae_loss={float(vae_loss.detach()):.6f} sid={list(sid.shape)}",
        None, 0.0,
        "64-item VAE step, 300-item refit, 64-item export",
        extra={"vae_loss": float(vae_loss.detach()),
               "sid_shape": list(sid.shape),
               "unique_triples": len({tuple(int(v) for v in row)
                                      for row in sid.tolist()}),
               "max_code": int(sid.max())},
        ok=(float(vae_loss.detach()) > 0 and sid.shape == (64, 3)
            and int(sid.max()) < 256)))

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
                "The paper's base DRQ-VAE sets the optional contrastive weight "
                "lambda=0; the candidate trains the same continuous VAE with "
                "lambda=0 and does not build the behaviour-pair stream.",
                "The paper uses K=4096, L=3; the frozen TIGER recipe uses "
                "K=256, L=3, and the post-hoc K-Means follows the same "
                "level-wise residual scheme.",
                "O_pi and K_eff are computed as diagnostics on the fitted "
                "codebooks; they are not training losses in the paper.",
            ],
        },
        "deviation": {},
        "gap": "",
        "checked_at": datetime.now(timezone.utc).isoformat(),
    }
    out_dir = audit_ten.evidence_dir(str(REPO), ARM, cfg_audit)
    out_dir.mkdir(parents=True, exist_ok=True)
    name = (f"{current['commit'][:12]}__"
            f"{(current['config_sha256'] or 'noconfig')[:12]}__drq.json")
    out_path = out_dir / name
    out_path.write_text(json.dumps(evidence, indent=2, ensure_ascii=False) + "\n",
                        encoding="utf-8")

    md = ["# DRQ alignment (group 6)", "",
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
    (REPO / "results/research/drq_alignment/drq_alignment.md").write_text(
        "\n".join(md), encoding="utf-8")

    print(f"evidence: {out_path.relative_to(REPO)}")
    print(f"verdict: {verdict}")
    return 0 if verdict == "ALIGNED" else 1


if __name__ == "__main__":
    raise SystemExit(main())
