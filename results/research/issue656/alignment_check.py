"""Issue #656 alignment evidence for LETTER (group 1).

Compares the current candidate with paper arXiv:2405.07314v3 and the author
code in reprodce_data/code/LETTER (RQ-VAE @ 8d0154e2):

* Eq. (3) / ``rqvae.py::CF_loss``: raw-inner-product batch InfoNCE.
* Eq. (4) / ``vq.py::diversity_loss_main_entry``: capacity-constrained
  codebook clustering and same-cluster codeword contrastive CE, computed from
  ``embedding(indices)`` before the straight-through replacement.

Writes new-format alignment evidence under the directory read by
``.agent/skills/ten-mechanism-repro/scripts/audit_ten.py``.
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
import torch.nn.functional as F

REPO = next(p for p in Path(__file__).resolve().parents
            if (p / "stage2_RQ-VAE/reproduce").is_dir())
ARM = "TIGER_2018_letter5_rq"
TREE = REPO / "stage2_RQ-VAE/reproduce" / ARM
SKILL = REPO / ".agent/skills/ten-mechanism-repro/scripts"
REFERENCE_ARTIFACTS = (
    "reprodce_data/md/01_LETTER.md",
    "reprodce_data/code/LETTER/RQ-VAE/models/vq.py",
    "reprodce_data/code/LETTER/RQ-VAE/models/rqvae.py",
    "reprodce_data/code/LETTER/RQ-VAE/trainer.py",
)
REFERENCE_ID = "arXiv:2405.07314v3"

sys.path.insert(0, str(TREE))
sys.path.insert(0, str(SKILL))

import letter2 as l2  # noqa: E402
from model import RQVAE  # noqa: E402
import train_rqvae as entry  # noqa: E402

spec = importlib.util.spec_from_file_location("audit_ten", SKILL / "audit_ten.py")
audit_ten = importlib.util.module_from_spec(spec)
spec.loader.exec_module(audit_ten)


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fixture_cfg():
    return SimpleNamespace(hidden_sizes=(16, 32), codebook_num=3,
                           codebook_size=(64, 64, 64), codebook_dim=32, dropout=0.0,
                           beta=0.25, vq_type="vq", ema_decay=0.99,
                           fix_code_embs=False, sk_epsilon=0.003, sk_iters=50)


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
        "artifact": "results/research/issue656/letter_alignment.md",
    }
    if extra:
        row.update(extra)
    print(f"[{'PASS' if passed else 'FAIL'}] {name}: max_abs_error={error:.3e} "
          f"threshold={threshold:.1e}")
    return row


def regression_behaviours():
    """The #656 behaviours, re-run by later LETTER repairs as the regression suite."""
    behaviours = []

    # 1. Capacity-constrained k-means against the author solver's labels.
    fixture = json.loads((TREE / "tests/fixtures/letter_reference_labels.json").read_text())
    mismatched = []
    for key, item in sorted(fixture.items()):
        rng = np.random.default_rng(int(item["codebook_seed"]))
        codebook = torch.from_numpy(rng.normal(size=(256, 32)))
        got = l2.constrained_labels(codebook, n_clusters=10)
        ref = np.asarray(item["labels"], dtype=np.int64)
        if not np.array_equal(got, ref):
            mismatched.append(key)
    behaviours.append(behaviour(
        "constrained_kmeans_labels_match_the_author_solver",
        "author trainer.py::constrained_km / k_means_constrained 0.7.3, "
        "size_min=min(N/2k,10), size_max=6k, max_iter=10, n_init=10",
        f"candidate labels for {len(fixture)} fixed codebooks",
        None, 0.0,
        "three seed-fixed 256x32 codebooks; the fixture holds the author "
        "package's labels and the candidate must reproduce them exactly",
        extra={"fixtures": len(fixture), "mismatched": mismatched},
        ok=not mismatched))

    # 2. Diversity loss value against the author expression.
    torch.manual_seed(3)
    codebook = torch.randn(16, 8)
    labels = np.array([0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3])
    indices = torch.tensor([0, 5, 10, 15])
    x_q = codebook[indices]
    got = l2.eq4_diversity(x_q, indices, codebook, labels,
                           np.random.default_rng(42))
    rng = np.random.default_rng(42)
    pos = []
    for i in indices.tolist():
        members = np.nonzero(labels == labels[i])[0]
        others = [int(m) for m in members if int(m) != int(i)]
        pos.append(others[int(rng.integers(len(others)))])
    logits = x_q @ codebook.t()
    mask = torch.zeros_like(logits)
    mask[torch.arange(len(indices)), indices] = 1e12
    ref = F.cross_entropy(logits - mask, torch.tensor(pos))
    behaviours.append(behaviour(
        "diversity_loss_matches_the_author_equation",
        "Eq. (4): masked self codeword, same-cluster positive, raw-dot CE "
        "(author vq.py::diversity_loss, temp=1)",
        got, ref, 1e-6,
        "16 codewords in four same-cluster groups, seeded positive sampling",
        extra={"positives": pos}))

    # 3. Diversity gradient path: codebook only, as in the author's pre-STE placement.
    torch.manual_seed(4)
    layer = SimpleNamespace(embed=torch.nn.Embedding(16, 8))
    residual = torch.randn(2, 8, requires_grad=True)
    ind = torch.tensor([0, 5])
    loss = l2.level_diversity(residual, layer, ind, labels, np.random.default_rng(7))
    loss.backward()
    residual_grad = 0.0 if residual.grad is None else float(residual.grad.abs().sum())
    code_grad = float(layer.embed.weight.grad.abs().sum())
    behaviours.append(behaviour(
        "diversity_gradient_is_codebook_only",
        "author vq.py: diversity is computed from embedding(indices) before "
        "x_q = x + (x_q - x).detach(), so the encoder residual gets no gradient",
        f"residual_grad={residual_grad:.3e} codebook_grad={code_grad:.3e}",
        None, 0.0,
        "level_diversity(residual, layer, indices, labels, rng) then backward",
        extra={"residual_grad_sum": residual_grad, "codebook_grad_sum": code_grad},
        ok=(residual_grad == 0.0 and code_grad > 0.0)))

    # 4. Collaborative loss value against the author raw-dot CE.
    torch.manual_seed(5)
    q = torch.randn(6, 32)
    h = torch.randn(6, 64)
    proj = torch.linalg.qr(torch.randn(64, 32)).Q
    got = l2.collab_loss(q, h, proj)
    ref = F.cross_entropy((q @ proj.t()) @ h.t(), torch.arange(6))
    legacy = F.cross_entropy(
        F.normalize(q @ proj.t(), dim=-1) @ F.normalize(h, dim=-1).t() / 0.07,
        torch.arange(6))
    behaviours.append(behaviour(
        "collab_loss_matches_the_author_raw_inner_product",
        "Eq. (3) and rqvae.py::CF_loss: cross_entropy(q_hat @ cf.T, arange(B)); "
        "no cosine normalisation and no temperature",
        got, ref, 1e-6,
        "six 32-d queries, six 64-d CF vectors, fixed isometric 32->64 map",
        extra={"legacy_cosine_temp_value": float(legacy),
               "legacy_difference": abs(float(got) - float(legacy))},
        ok=abs(float(got) - float(legacy)) > 1e-3))

    # 5. The in-batch denominator: step must score the batch's CF rows only.
    torch.manual_seed(6)
    model = RQVAE(fixture_cfg(), in_dim=32)
    model.eval()
    emb = torch.randn(300, 32)
    aux = l2.LetterAux(REPO, ARM, emb, torch.device("cpu"), 1, 0)
    items = torch.arange(17, 17 + 64)
    aux.next_batch = lambda: items.numpy()
    stats = aux.step(model, weight=0.5, epoch=1)
    with torch.no_grad():
        q_step, _, _, _ = model.rq(model.encoder(emb[items]))
        ref = l2.collab_loss(q_step, aux.collab[items], aux.proj_weight)
    err = abs(float(stats["collab"]) - float(ref))
    behaviours.append(behaviour(
        "collab_uses_the_batch_cf_rows",
        "author CF_loss(dense_out, cf_embedding[emb_idx]) with arange(B) targets",
        torch.tensor(float(stats["collab"])),
        ref, 1e-5,
        "fixed 64-item batch through LetterAux.step on a small RQVAE",
        extra={"step_value": float(stats["collab"]), "reference_value": float(ref)}))

    # 6. Real training path: both encoder and codebooks receive the auxiliary grads.
    torch.manual_seed(7)
    config = entry._tokenizer_config()
    model = RQVAE(config, in_dim=768)
    model.eval()
    emb = torch.randn(600, 768)
    aux = l2.LetterAux(REPO, ARM, emb, torch.device("cpu"), 1, 0)
    items = torch.arange(11, 11 + 128)
    aux.next_batch = lambda: items.numpy()
    model.encoder(emb[items]).pow(2).mean().backward()
    enc_before = [p.grad.detach().clone() if p.grad is not None else None
                  for p in model.encoder.parameters()]
    code_before = [p.grad.detach().clone() if p.grad is not None else None
                   for layer in model.rq.vq_layers for p in layer.parameters()]
    stats = aux.step(model, weight=0.5, epoch=1)

    def delta(params, before):
        total = 0.0
        for p, b in zip(params, before):
            if p.grad is None:
                continue
            base = b if b is not None else torch.zeros_like(p.grad)
            total += float((p.grad - base).abs().sum())
        return total

    enc_delta = delta(model.encoder.parameters(), enc_before)
    code_delta = delta((q for layer in model.rq.vq_layers for q in layer.parameters()),
                       code_before)
    behaviours.append(behaviour(
        "real_path_updates_encoder_and_codebooks",
        "the real RQVAE forward plus LetterAux.step (native encoder grad seeds "
        "the 10% budget; collab reaches encoder/codebook, diversity codebook)",
        f"enc_delta={enc_delta:.3e} code_delta={code_delta:.3e} "
        f"losses={stats}",
        None, 0.0,
        "full 768-d tokenizer config, 128-item seeded batch, eval mode",
        extra={"encoder_delta": enc_delta, "codebook_delta": code_delta,
               "stats": stats, "vq_type": str(config.vq_type)},
        ok=(enc_delta > 0.0 and code_delta > 0.0
            and all(np.isfinite(v) for v in stats.values()))))

    return behaviours


def main() -> int:
    behaviours = regression_behaviours()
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
                "The frozen CF teacher is 64-d while the codebook is 32-d; the "
                "candidate embeds the quantised vector with a fixed seeded "
                "orthonormal map (64x32). The map preserves the query norm and "
                "is stop-gradient, so Eq. (3)'s raw inner product is unchanged "
                "up to the teacher's own dimensionality.",
                "The paper writes Eq. (4) with the codeword e_{c_l}; the author "
                "code computes it from embedding(indices) before the STE, whose "
                "value is the same codeword and whose gradient is codebook-only. "
                "The candidate now follows the author's placement.",
            ],
        },
        "deviation": {},
        "gap": "",
        "checked_at": datetime.now(timezone.utc).isoformat(),
    }
    out_dir = audit_ten.evidence_dir(str(REPO), ARM, cfg)
    out_dir.mkdir(parents=True, exist_ok=True)
    name = (f"{current['commit'][:12]}__"
            f"{(current['config_sha256'] or 'noconfig')[:12]}__issue656.json")
    out_path = out_dir / name
    out_path.write_text(json.dumps(evidence, indent=2, ensure_ascii=False) + "\n",
                        encoding="utf-8")

    md = ["# LETTER alignment (issue #656)", "",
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
    (REPO / "results/research/issue656/letter_alignment.md").write_text(
        "\n".join(md), encoding="utf-8")

    print(f"evidence: {out_path.relative_to(REPO)}")
    print(f"verdict: {verdict}")
    return 0 if verdict == "ALIGNED" else 1


if __name__ == "__main__":
    raise SystemExit(main())
