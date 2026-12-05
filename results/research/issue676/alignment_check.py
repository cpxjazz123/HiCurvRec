"""Issue #676 alignment evidence for LETTER (group 1): gradient assembly.

The paper's ``RqVae.compute_loss`` is a fixed-coefficient weighted sum and
``Trainer._train_epoch`` backprops it directly.  The candidate used to scale the
two regulariser gradients to at most 10% of the existing encoder-gradient norm
and multiply by an extra weight, which zeroed even the codebook-only diversity
gradient when the encoder base gradient was near zero.

This script re-runs the #656 regression suite and the #674 enablement checks,
then compares the real training update against an independent reference
``base_grad + COEFF_COLLAB * grad(Eq.3) + COEFF_DIV * grad(mean Eq.4)`` in an
ordinary case and in a near-zero-encoder case, plus the pre-fix tree measured
from git.
"""

from __future__ import annotations

import hashlib
import importlib.util
import io
import json
import subprocess
import sys
import tarfile
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

REPO = next(p for p in Path(__file__).resolve().parents
            if (p / "stage2_RQ-VAE/reproduce").is_dir())
ARM = "TIGER_2018_letter5_rq"
TREE = REPO / "stage2_RQ-VAE/reproduce" / ARM
SKILL = REPO / ".agent/skills/ten-mechanism-repro/scripts"
BEFORE_COMMIT = "d474e19875afd906d4e0595723a3fef28320ed07"
SOURCE_FILES = ("train_rqvae.py", "letter2.py", "tests/test_letter5.py",
                "config/train_config.json")
EPS = 1e-6

sys.path.insert(0, str(TREE))
sys.path.insert(0, str(SKILL))

import letter2 as l2  # noqa: E402
from model import RQVAE  # noqa: E402
import train_rqvae as entry  # noqa: E402
import audit_ten  # noqa: E402


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


issue656 = _load("letter_issue656", REPO / "results/research/issue656/alignment_check.py")
behaviour = issue656.behaviour
sha256_file = issue656.sha256_file


BEFORE_RUNNER = r"""
import json
import sys
from pathlib import Path

import numpy as np
import torch
from types import SimpleNamespace

import letter2 as l2
import train_rqvae as entry
from model import RQVAE

repo = Path(sys.argv[1])
cfg = SimpleNamespace(hidden_sizes=(16, 32), codebook_num=3, codebook_size=(64, 64, 64),
                      codebook_dim=32, dropout=0.0, beta=0.25, vq_type="vq",
                      ema_decay=0.99, fix_code_embs=False, sk_epsilon=0.003, sk_iters=50)
torch.manual_seed(1)
emb = torch.randn(300, 32)
items = torch.arange(11, 75)


def build(seed):
    torch.manual_seed(seed)
    model = RQVAE(cfg, in_dim=32)
    model.eval()
    return model


def base_gradient(model):
    batch = emb[items]
    reconstructed, quant_parts, _, _ = model(batch)
    loss, _ = entry.CRITERION(reconstructed, batch, quant_parts)
    loss.backward()


def fixed_aux(model):
    aux = l2.LetterAux(repo, "TIGER_2018_letter5_rq", emb, torch.device("cpu"), 1, 0)
    aux.next_batch = lambda: items.numpy()
    labels = np.arange(64) // 8
    aux._labels = {id(layer): labels.copy() for layer in model.rq.vq_layers}
    aux._labels_epoch = 1
    return aux


def reference_grads(model, aux):
    idx = aux.next_batch()
    it = torch.from_numpy(idx.astype(np.int64))
    z = model.encoder(aux.embeddings[it])
    q = model.rq(z)[0]
    collab = l2.collab_loss(q, aux.collab[it], aux.proj_weight)
    residuals = aux.level_residuals(model, z)
    div = 0.0
    for layer, r in zip(model.rq.vq_layers, residuals):
        ind = layer._indices(layer._distances(r), False)
        div = div + l2.level_diversity(r, layer, ind, aux._labels[id(layer)], aux.rng)
    div = div / len(residuals)
    loss = l2.COEFF_COLLAB * collab + l2.COEFF_DIV * div
    params = list(model.parameters())
    grads = torch.autograd.grad(loss, params, allow_unused=True)
    return {id(p): g for p, g in zip(params, grads) if g is not None}


def measure(zero_encoder):
    candidate = build(0)
    reference = build(0)
    base_gradient(candidate)
    base_gradient(reference)
    if zero_encoder:
        for p in candidate.encoder.parameters():
            p.grad = torch.zeros_like(p.grad)
        for p in reference.encoder.parameters():
            p.grad = torch.zeros_like(p.grad)
    base = {id(p): (None if p.grad is None else p.grad.detach().clone())
            for p in candidate.parameters()}
    aux = fixed_aux(candidate)
    ref_aux = fixed_aux(reference)
    stats = aux.step(candidate, 0.2, epoch=1)
    reg = reference_grads(reference, ref_aux)
    error = 0.0
    applied = 0.0
    for pc, pr in zip(candidate.parameters(), reference.parameters()):
        extra = reg.get(id(pr))
        expected = pr.grad if extra is None else pr.grad + extra
        error = max(error, float((pc.grad - expected).abs().max()))
        b = base.get(id(pc))
        if b is not None:
            applied = max(applied, float((pc.grad - b).abs().max()))
    codebook = [p for layer in reference.rq.vq_layers for p in layer.parameters()]
    div_norm = sum(float(reg[id(p)].abs().sum()) for p in codebook if id(p) in reg)
    return {"stats": stats, "max_abs_error": error,
            "applied_aux_gradient": applied, "reference_div_codebook_norm": div_norm}


print(json.dumps({"ordinary": measure(False), "near_zero_encoder": measure(True)}))
"""


def measure_before():
    work = REPO / "results/research/issue676/.before_tree"
    if work.exists():
        import shutil
        shutil.rmtree(work)
    work.mkdir(parents=True)
    try:
        archive = subprocess.check_output(
            ["git", "-C", str(REPO), "archive", BEFORE_COMMIT,
             "stage2_RQ-VAE/reproduce/" + ARM])
        with tarfile.open(fileobj=io.BytesIO(archive)) as tar:
            tar.extractall(work)
        tree = work / "stage2_RQ-VAE/reproduce" / ARM
        out = subprocess.check_output([sys.executable, "-c", BEFORE_RUNNER, str(REPO)],
                                      cwd=str(tree), text=True)
        return json.loads(out.strip().splitlines()[-1])
    finally:
        import shutil
        shutil.rmtree(work, ignore_errors=True)


def build_pair():
    torch.manual_seed(0)
    candidate = RQVAE(issue656.fixture_cfg(), in_dim=32)
    torch.manual_seed(0)
    reference = RQVAE(issue656.fixture_cfg(), in_dim=32)
    candidate.eval()
    reference.eval()
    torch.manual_seed(1)
    emb = torch.randn(300, 32)
    items = torch.arange(11, 75)
    return candidate, reference, emb, items


def base_gradient(model, emb, items):
    batch = emb[items]
    reconstructed, quant_parts, _, _ = model(batch)
    loss, _ = entry.CRITERION(reconstructed, batch, quant_parts)
    loss.backward()


def fixed_aux(model, emb, items):
    aux = l2.LetterAux(REPO, ARM, emb, torch.device("cpu"), 1, 0)
    aux.next_batch = lambda: items.numpy()
    labels = np.arange(64) // 8
    aux._labels = {id(layer): labels.copy() for layer in model.rq.vq_layers}
    aux._labels_epoch = 1
    return aux


def reference_grads(model, aux):
    idx = aux.next_batch()
    items = torch.from_numpy(idx.astype(np.int64)).to(aux.device)
    z = model.encoder(aux.embeddings[items])
    q, _, _, _ = model.rq(z)
    collab = l2.collab_loss(q, aux.collab[items], aux.proj_weight)
    residuals = aux.level_residuals(model, z)
    div = 0.0
    for layer, r in zip(model.rq.vq_layers, residuals):
        indices = layer._indices(layer._distances(r), False)
        div = div + l2.level_diversity(r, layer, indices, aux._labels[id(layer)], aux.rng)
    div = div / len(residuals)
    loss = l2.COEFF_COLLAB * collab + l2.COEFF_DIV * div
    params = list(model.parameters())
    grads = torch.autograd.grad(loss, params, allow_unused=True)
    return {id(p): g for p, g in zip(params, grads) if g is not None}


def measure_after(zero_encoder):
    candidate, reference, emb, items = build_pair()
    base_gradient(candidate, emb, items)
    base_gradient(reference, emb, items)
    if zero_encoder:
        for p in candidate.encoder.parameters():
            p.grad = torch.zeros_like(p.grad)
        for p in reference.encoder.parameters():
            p.grad = torch.zeros_like(p.grad)
    base = {id(p): (None if p.grad is None else p.grad.detach().clone())
            for p in candidate.parameters()}
    aux = fixed_aux(candidate, emb, items)
    ref_aux = fixed_aux(reference, emb, items)
    stats = aux.step(candidate, epoch=1)
    reg = reference_grads(reference, ref_aux)
    error = 0.0
    applied = 0.0
    for pc, pr in zip(candidate.parameters(), reference.parameters()):
        extra = reg.get(id(pr))
        expected = pr.grad if extra is None else pr.grad + extra
        error = max(error, float((pc.grad - expected).abs().max()))
        b = base.get(id(pc))
        if b is not None:
            applied = max(applied, float((pc.grad - b).abs().max()))
    codebook = [p for layer in reference.rq.vq_layers for p in layer.parameters()]
    div_norm = sum(float(reg[id(p)].abs().sum()) for p in codebook if id(p) in reg)
    return {"stats": stats, "max_abs_error": error,
            "applied_aux_gradient": applied, "reference_div_codebook_norm": div_norm}


def hard_code_and_reload():
    torch.manual_seed(11)
    model = RQVAE(issue656.fixture_cfg(), in_dim=32)
    model.eval()
    emb = torch.randn(64, 32)
    with torch.no_grad():
        latent = model.encoder(emb)
        tokens = model.rq(latent)[3]
        first = model.rq.vq_layers[0]
        distances = first._distances(latent)
        hard = first._indices(distances, False)
        argmin = distances.argmin(dim=-1)
        hard_ok = bool(torch.equal(hard, argmin))
        path = REPO / "results/research/issue676/reload.pt"
        torch.save(model.rq.state_dict(), path)
        other = RQVAE(issue656.fixture_cfg(), in_dim=32)
        other.rq.load_state_dict(torch.load(path))
        other.eval()
        reloaded = other.rq(latent)[3]
        reload_ok = bool(torch.equal(reloaded, tokens))
        path.unlink()
    return {"hard_equals_argmin": hard_ok, "reload_tokens_equal": reload_ok}


def first_and_later_epochs():
    torch.manual_seed(0)
    model = RQVAE(issue656.fixture_cfg(), in_dim=32)
    model.eval()
    emb = torch.randn(300, 32)
    items = torch.arange(11, 75)
    aux = fixed_aux(model, emb, items)
    model.encoder(emb[items]).pow(2).mean().backward()
    first = aux.step(model, epoch=1)
    second = aux.step(model, epoch=2)
    return {"epoch_1": first, "epoch_2": second}


def source_hashes():
    before = {}
    for rel in SOURCE_FILES:
        blob = subprocess.check_output(
            ["git", "-C", str(REPO), "show", f"{BEFORE_COMMIT}:"
             f"stage2_RQ-VAE/reproduce/{ARM}/{rel}"])
        before[rel] = hashlib.sha256(blob).hexdigest()
    after = {rel: sha256_file(TREE / rel) for rel in SOURCE_FILES}
    return before, after


def main() -> int:
    behaviours = issue656.regression_behaviours()

    epochs = first_and_later_epochs()
    behaviours.append(behaviour(
        "auxiliary_regularisers_run_at_first_and_later_epochs",
        "#674 keeps the terms enabled from the first update; #676 does not reintroduce a gate",
        f"epoch_1={epochs['epoch_1']} epoch_2={epochs['epoch_2']}",
        None, 0.0,
        "LetterAux.step at epochs 1 and 2 on a fixed batch and codebook",
        extra={"measurement": epochs},
        ok=all(v > 0.0 for stats in epochs.values()
               for v in (stats["collab"], stats["div"]))))

    ordinary = measure_after(False)
    near_zero = measure_after(True)
    behaviours.append(behaviour(
        "gradients_are_base_plus_the_weighted_regularisers",
        "author compute_loss: weighted sum of the base and both regularisers, "
        "backpropagated directly; no 10%-of-native scale and no extra weight",
        f"max_abs_error={ordinary['max_abs_error']:.3e} stats={ordinary['stats']}",
        None, EPS,
        "real CRITERION base gradient + independent COEFF_COLLAB*Eq.(3) + "
        "COEFF_DIV*mean Eq.(4) reference, same batch/params/positives/coefficients",
        extra={"measurement": ordinary},
        ok=(ordinary["max_abs_error"] <= EPS
            and ordinary["stats"]["collab"] > 0.0 and ordinary["stats"]["div"] > 0.0)))

    behaviours.append(behaviour(
        "near_zero_encoder_base_keeps_the_diversity_gradient",
        "the old scale used the existing encoder-gradient norm; a near-zero "
        "base must no longer zero the codebook diversity gradient",
        f"max_abs_error={near_zero['max_abs_error']:.3e} "
        f"div_norm={near_zero['reference_div_codebook_norm']:.3e}",
        None, EPS,
        "same reference with the encoder base gradients zeroed",
        extra={"measurement": near_zero},
        ok=(near_zero["max_abs_error"] <= EPS
            and near_zero["reference_div_codebook_norm"] > 0.0
            and near_zero["applied_aux_gradient"] > 0.0)))

    before = measure_before()
    before_ok = (before["ordinary"]["max_abs_error"] > EPS
                 and before["near_zero_encoder"]["applied_aux_gradient"] == 0.0
                 and before["near_zero_encoder"]["reference_div_codebook_norm"] > 0.0)
    behaviours.append(behaviour(
        "pre_fix_gradient_deviates_from_the_weighted_sum",
        f"{BEFORE_COMMIT[:12]} LetterAux.step scaled by 0.2*min(1, 0.1*native/aux)",
        f"before={before}",
        None, 0.0,
        "the pre-fix tree extracted from git; same two cases as the fixed path",
        extra={"before": before},
        ok=before_ok))

    hard = hard_code_and_reload()
    behaviours.append(behaviour(
        "hard_code_selection_and_reload_still_hold",
        "#656 keeps the author hard assignment and the exported SID",
        f"hard={hard['hard_equals_argmin']} reload={hard['reload_tokens_equal']}",
        None, 0.0,
        "layer._indices(distances, False) equals argmin; rq.state_dict save/load "
        "reproduces the token matrix on the same latent",
        extra={"measurement": hard},
        ok=(hard["hard_equals_argmin"] and hard["reload_tokens_equal"])))

    cfg = audit_ten.load_settings(str(REPO))
    current = audit_ten.candidate_info(str(REPO), ARM, cfg)
    if current is None:
        raise SystemExit(f"candidate tree not found for {ARM}")
    artifacts = [{"path": p, "sha256": sha256_file(REPO / p)}
                 for p in issue656.REFERENCE_ARTIFACTS]
    verdict = "ALIGNED" if all(row["passed"] for row in behaviours) else "MISALIGNED"
    before_hashes, after_hashes = source_hashes()
    evidence = {
        "candidate": current,
        "reference": {"id": issue656.REFERENCE_ID, "artifacts": artifacts},
        "verdict": verdict,
        "alignment": {
            "path": "code",
            "behaviors": behaviours,
            "adaptations": [
                "The frozen CF teacher is 64-d while the codebook is 32-d; the "
                "candidate embeds the quantised vector with a fixed seeded "
                "orthonormal map (64x32), as in #656.",
                "Eq. (4) is computed from embedding(indices) before the STE, "
                "so its gradient is codebook-only, as in #656.",
                "Issue #674 keeps both terms active from the first update. Issue "
                "#676 removes the extra norm-dependent scale and weight, leaving "
                "the author's fixed-coefficient sum. Batch flow, coefficients, "
                "global clipping and the training protocol are unchanged.",
            ],
        },
        "repair": {
            "issue": 676,
            "before_commit": BEFORE_COMMIT,
            "before_source_sha256": before_hashes,
            "after_source_sha256": after_hashes,
            "config_changed": False,
            "full_stage2_or_stage3_run": False,
        },
        "deviation": {},
        "gap": "",
        "checked_at": datetime.now(timezone.utc).isoformat(),
    }
    out_dir = audit_ten.evidence_dir(str(REPO), ARM, cfg)
    out_dir.mkdir(parents=True, exist_ok=True)
    name = (f"{current['commit'][:12]}__"
            f"{(current['config_sha256'] or 'noconfig')[:12]}__issue676.json")
    out_path = out_dir / name
    out_path.write_text(json.dumps(evidence, indent=2, ensure_ascii=False) + "\n",
                        encoding="utf-8")

    md = ["# LETTER gradient assembly (issue #676)", "",
          f"- candidate: `{current['tree']}` @ `{current['commit']}`",
          f"- before: `{BEFORE_COMMIT}`",
          f"- source digest: `{current['source_digest']}`",
          f"- config sha256: `{current['config_sha256']}`",
          f"- reference: {issue656.REFERENCE_ID}", f"- verdict: **{verdict}**", "",
          "| behaviour | passed |", "|---|---|"]
    for row in behaviours:
        md.append(f"| {row['name']} | {row['passed']} |")
    md.append("")
    (REPO / "results/research/issue676/letter_gradients.md").write_text(
        "\n".join(md), encoding="utf-8")

    print(f"evidence: {out_path.relative_to(REPO)}")
    print(f"verdict: {verdict}")
    return 0 if verdict == "ALIGNED" else 1


if __name__ == "__main__":
    raise SystemExit(main())
