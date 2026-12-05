"""Issue #674 alignment evidence for LETTER (group 1): regulariser timing.

The paper trainer calls ``RqVae.compute_loss`` from its first epoch, with the
collaborative term and the diversity term already weighted by their fixed
coefficients.  The candidate used to hand both terms a ``behavior_weight`` ramp
that was zero for the first 500 epochs; this script re-runs the #656 regression
suite and adds the timing behaviours:

* the production auxiliary budget is the same non-zero value at every epoch;
* the pre-fix tree (``BEFORE_COMMIT``) really applies neither regulariser at
  its first update (zero weight, no auxiliary gradients);
* the fixed first update carries the collaborative gradient in the encoder and
  the codebooks, and the diversity gradient in the codebooks only.

Writes new-format alignment evidence under the directory read by
``.agent/skills/ten-mechanism-repro/scripts/audit_ten.py``.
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
BEFORE_COMMIT = "d8c9eef188fb32eeddbf95bdac7a5c9b30377c42"
SOURCE_FILES = ("train_rqvae.py", "letter2.py", "tests/test_letter5.py",
                "config/train_config.json")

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


def fixture_cfg():
    return issue656.fixture_cfg()


BEFORE_RUNNER = r"""
import json
import numpy as np
import torch
import train_rqvae as entry
import letter2 as l2
from model import RQVAE
from types import SimpleNamespace

cfg = SimpleNamespace(hidden_sizes=(16, 32), codebook_num=3, codebook_size=(64, 64, 64),
                      codebook_dim=32, dropout=0.0, beta=0.25, vq_type="vq",
                      ema_decay=0.99, fix_code_embs=False, sk_epsilon=0.003, sk_iters=50)
torch.manual_seed(0)
model = RQVAE(cfg, in_dim=32)
model.eval()
emb = torch.randn(300, 32)
aux = l2.LetterAux(entry.REPO_ROOT, entry.ARM_NAME, emb, torch.device("cpu"), 1, 0)
items = torch.arange(11, 75)
aux.next_batch = lambda: items.numpy()
labels = np.arange(64) // 8
aux._labels = {id(layer): labels.copy() for layer in model.rq.vq_layers}
aux._labels_epoch = 1
model.encoder(emb[items]).pow(2).mean().backward()
snapshot = {id(p): (None if p.grad is None else p.grad.detach().clone())
            for p in model.parameters()}

def delta(params):
    total = 0.0
    for p in params:
        if p.grad is None:
            continue
        base = snapshot.get(id(p))
        total += float((p.grad.detach() - (base if base is not None
                                            else torch.zeros_like(p.grad))).abs().sum())
    return total

weight = float(entry.behavior_weight(1))
stats = aux.step(model, weight, epoch=1)
print(json.dumps({
    "behavior_weight_epoch_1": weight,
    "behavior_weight_epoch_500": float(entry.behavior_weight(500)),
    "behavior_weight_epoch_1000": float(entry.behavior_weight(entry.EPOCHS)),
    "stats": stats,
    "encoder_delta": delta(model.encoder.parameters()),
    "codebook_delta": delta([q for layer in model.rq.vq_layers for q in layer.parameters()]),
}))
"""


def measure_before():
    """Run the pre-fix tree's real trainer weight and LetterAux.step at epoch 1."""
    work = REPO / "results/research/issue674/.before_tree"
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
        out = subprocess.check_output([sys.executable, "-c", BEFORE_RUNNER],
                                      cwd=str(tree), text=True)
        return json.loads(out.strip().splitlines()[-1])
    finally:
        import shutil
        shutil.rmtree(work, ignore_errors=True)


def _snapshot(model):
    return {id(p): (None if p.grad is None else p.grad.detach().clone())
            for p in model.parameters()}


def _delta(params, snapshot):
    total = 0.0
    for p in params:
        if p.grad is None:
            continue
        base = snapshot.get(id(p))
        total += float((p.grad.detach() - (base if base is not None
                                            else torch.zeros_like(p.grad))).abs().sum())
    return total


def measure_update(collab_coeff, div_coeff):
    """The fixed first update through LetterAux.step with the real production weight."""
    saved = (l2.COEFF_COLLAB, l2.COEFF_DIV)
    l2.COEFF_COLLAB, l2.COEFF_DIV = collab_coeff, div_coeff
    try:
        torch.manual_seed(0)
        model = RQVAE(fixture_cfg(), in_dim=32)
        model.eval()
        emb = torch.randn(300, 32)
        items = torch.arange(11, 75)
        aux = l2.LetterAux(REPO, ARM, emb, torch.device("cpu"), 1, 0)
        aux.next_batch = lambda: items.numpy()
        labels = np.arange(64) // 8
        aux._labels = {id(layer): labels.copy() for layer in model.rq.vq_layers}
        aux._labels_epoch = 1
        model.encoder(emb[items]).pow(2).mean().backward()
        snapshot = _snapshot(model)
        weight = entry.letter_aux_weight(1)
        stats = aux.step(model, weight=weight, epoch=1)
        return {
            "weight": weight,
            "stats": stats,
            "encoder_delta": _delta(model.encoder.parameters(), snapshot),
            "codebook_delta": _delta(
                [q for layer in model.rq.vq_layers for q in layer.parameters()], snapshot),
        }
    finally:
        l2.COEFF_COLLAB, l2.COEFF_DIV = saved


def hard_code_and_reload():
    """Hard code selection and SID reload still hold after the timing repair."""
    torch.manual_seed(11)
    model = RQVAE(fixture_cfg(), in_dim=32)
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
        path = REPO / "results/research/issue674/reload.pt"
        torch.save(model.rq.state_dict(), path)
        other = RQVAE(fixture_cfg(), in_dim=32)
        other.rq.load_state_dict(torch.load(path))
        other.eval()
        reloaded = other.rq(latent)[3]
        reload_ok = bool(torch.equal(reloaded, tokens))
        path.unlink()
    return {"hard_equals_argmin": hard_ok, "reload_tokens_equal": reload_ok,
            "n_tokens": int(tokens.numel())}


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

    policy = {epoch: float(entry.letter_aux_weight(epoch))
              for epoch in (1, 2, 499, 500, 1000)}
    before = measure_before()
    both = measure_update(0.10, 0.01)
    collab = measure_update(0.10, 0.0)
    div = measure_update(0.0, 0.01)
    hard_reload = hard_code_and_reload()
    before_hashes, after_hashes = source_hashes()

    uniform = (set(policy.values()) == {float(entry.LETTER_AUX_WEIGHT)}
               and float(entry.LETTER_AUX_WEIGHT) > 0.0)
    behaviours.append(behaviour(
        "auxiliary_regularisers_are_not_epoch_gated",
        "author trainer.py::_train_epoch calls RqVae.compute_loss with both terms "
        "from the first epoch; coefficients are fixed",
        f"policy weights={policy}",
        None, 0.0,
        "production letter_aux_weight(epoch) for epoch 1, 2, 499, 500, 1000",
        extra={"policy_weights": policy, "constants": {"LETTER_AUX_WEIGHT":
                                                       float(entry.LETTER_AUX_WEIGHT)}},
        ok=uniform))

    before_zero = (before["behavior_weight_epoch_1"] == 0.0
                   and before["stats"]["collab"] == 0.0
                   and before["stats"]["div"] == 0.0
                   and before["encoder_delta"] == 0.0
                   and before["codebook_delta"] == 0.0)
    behaviours.append(behaviour(
        "pre_fix_first_update_had_no_regulariser_gradient",
        f"{BEFORE_COMMIT[:12]} train_rqvae.behavior_weight(1) and LetterAux.step",
        f"before={before}",
        None, 0.0,
        "the pre-fix tree extracted from git; fixed batch, codebook, labels and "
        "sampling; the first update carried neither auxiliary term",
        extra={"before": before},
        ok=before_zero))

    behaviours.append(behaviour(
        "first_update_carries_the_collaborative_gradient",
        "Eq. (3) applied in the first update with the production weight; the "
        "diversity coefficient is zeroed to isolate the term",
        f"encoder_delta={collab['encoder_delta']:.3e} "
        f"codebook_delta={collab['codebook_delta']:.3e}",
        None, 0.0,
        "LetterAux.step at letter_aux_weight(1) on the full 32-d fixture; the "
        "quantised representation reaches the encoder through the STE, so the "
        "collaborative term carries no codebook gradient",
        extra={"measurement": collab},
        ok=(collab["encoder_delta"] > 0.0 and collab["codebook_delta"] == 0.0)))

    behaviours.append(behaviour(
        "first_update_carries_the_diversity_gradient",
        "Eq. (4) applied in the first update with the production weight; the "
        "collaborative coefficient is zeroed to isolate the term",
        f"encoder_delta={div['encoder_delta']:.3e} "
        f"codebook_delta={div['codebook_delta']:.3e}",
        None, 0.0,
        "LetterAux.step at letter_aux_weight(1); author placement is codebook-only",
        extra={"measurement": div},
        ok=(div["encoder_delta"] == 0.0 and div["codebook_delta"] > 0.0)))

    behaviours.append(behaviour(
        "hard_code_selection_and_reload_still_hold",
        "#656 keeps the author hard assignment and the exported SID; the timing "
        "repair must not touch either",
        f"hard={hard_reload['hard_equals_argmin']} "
        f"reload={hard_reload['reload_tokens_equal']}",
        None, 0.0,
        "one fixed 32-d batch: layer._indices(distances, False) equals argmin; "
        "rq.state_dict save/load reproduces the token matrix on the same latent",
        extra={"measurement": hard_reload},
        ok=(hard_reload["hard_equals_argmin"] and hard_reload["reload_tokens_equal"])))

    behaviours.append(behaviour(
        "first_update_carries_both_regularisers_together",
        "the untouched production coefficients at the first update",
        f"stats={both['stats']}",
        None, 0.0,
        "LetterAux.step at letter_aux_weight(1) with COEFF_COLLAB=0.10, COEFF_DIV=0.01",
        extra={"measurement": both},
        ok=(both["stats"]["collab"] > 0.0 and both["stats"]["div"] > 0.0
            and both["stats"]["scale"] > 0.0
            and both["encoder_delta"] > 0.0 and both["codebook_delta"] > 0.0)))

    cfg = audit_ten.load_settings(str(REPO))
    current = audit_ten.candidate_info(str(REPO), ARM, cfg)
    if current is None:
        raise SystemExit(f"candidate tree not found for {ARM}")
    artifacts = [{"path": p, "sha256": sha256_file(REPO / p)}
                 for p in issue656.REFERENCE_ARTIFACTS]
    verdict = "ALIGNED" if all(row["passed"] for row in behaviours) else "MISALIGNED"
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
                "Issue #674 removes only the epoch gate and ramp: both terms use "
                "the existing non-zero final budget (0.2) from the first update. "
                "The collision guard, batch flow, coefficients and gradient "
                "scaling are unchanged.",
            ],
        },
        "repair": {
            "issue": 674,
            "before_commit": BEFORE_COMMIT,
            "before_source_sha256": before_hashes,
            "after_source_sha256": after_hashes,
            "config_changed": False,
            "production_weights": {"before_epoch_1": before["behavior_weight_epoch_1"],
                                   "before_epoch_500": before["behavior_weight_epoch_500"],
                                   "after_epoch_1": policy[1]},
            "full_stage2_or_stage3_run": False,
        },
        "deviation": {},
        "gap": "",
        "checked_at": datetime.now(timezone.utc).isoformat(),
    }
    out_dir = audit_ten.evidence_dir(str(REPO), ARM, cfg)
    out_dir.mkdir(parents=True, exist_ok=True)
    name = (f"{current['commit'][:12]}__"
            f"{(current['config_sha256'] or 'noconfig')[:12]}__issue674.json")
    out_path = out_dir / name
    out_path.write_text(json.dumps(evidence, indent=2, ensure_ascii=False) + "\n",
                        encoding="utf-8")

    md = ["# LETTER regulariser timing (issue #674)", "",
          f"- candidate: `{current['tree']}` @ `{current['commit']}`",
          f"- before: `{BEFORE_COMMIT}`",
          f"- source digest: `{current['source_digest']}`",
          f"- config sha256: `{current['config_sha256']}`",
          f"- reference: {issue656.REFERENCE_ID}", f"- verdict: **{verdict}**", "",
          "| behaviour | passed |", "|---|---|"]
    for row in behaviours:
        md.append(f"| {row['name']} | {row['passed']} |")
    md.append("")
    (REPO / "results/research/issue674/letter_timing.md").write_text(
        "\n".join(md), encoding="utf-8")

    print(f"evidence: {out_path.relative_to(REPO)}")
    print(f"verdict: {verdict}")
    return 0 if verdict == "ALIGNED" else 1


if __name__ == "__main__":
    raise SystemExit(main())
