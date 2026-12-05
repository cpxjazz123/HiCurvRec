"""Issue #677 alignment evidence for LETTER (group 1): per-batch binding.

The paper trainer computes both regularisers from the same ``data, emb_idx``
and the same quantization inside ``_train_epoch``.  The candidate used to draw
an independent auxiliary item batch once per epoch.  This script re-runs the
#656 regressions and compares two disjoint real micro-batches against their own
CF rows and RQ outputs, plus the pre-fix path measured from git.
"""

from __future__ import annotations

import hashlib
import importlib.util
import io
import json
import re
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
BEFORE_COMMIT = "a1e0ddfc4ff157d7b74c2e6e128ece94b0b908b6"
SOURCE_FILES = ("train_rqvae.py", "letter2.py", "model/model.py",
                "tests/test_letter5.py", "config/train_config.json")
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
import inspect
import json
import sys
from pathlib import Path

import numpy as np
import torch
from types import SimpleNamespace

import letter2 as l2
from model import RQVAE

repo = Path(sys.argv[1])
cfg = SimpleNamespace(hidden_sizes=(16, 32), codebook_num=3, codebook_size=(64, 64, 64),
                      codebook_dim=32, dropout=0.0, beta=0.25, vq_type="vq",
                      ema_decay=0.99, fix_code_embs=False, sk_epsilon=0.003, sk_iters=50)
torch.manual_seed(0)
model = RQVAE(cfg, in_dim=32)
model.eval()
torch.manual_seed(1)
emb = torch.randn(300, 32)
A = torch.arange(17, 81)
B = torch.arange(91, 155)


def quantized_of(ids):
    with torch.no_grad():
        z = model.encoder(emb[ids])
        q, _, _, _ = model.rq(z)
    return q


aux = l2.LetterAux(repo, "TIGER_2018_letter5_rq", emb, torch.device("cpu"), 1, 0)
draws = []
original = aux.next_batch
aux.next_batch = lambda: (draws.append(original()), draws[-1])[1]
stats = aux.step(model, epoch=1)
sample = [int(v) for v in draws[0]] if draws else []
ref_a = l2.collab_loss(quantized_of(A), aux.collab[A], aux.proj_weight)
ref_b = l2.collab_loss(quantized_of(B), aux.collab[B], aux.proj_weight)
print(json.dumps({
    "step_signature": str(inspect.signature(l2.LetterAux.step)),
    "sampled_size": len(sample),
    "overlap_A": len(set(sample) & set(int(v) for v in A)),
    "overlap_B": len(set(sample) & set(int(v) for v in B)),
    "stats_collab": float(stats["collab"]),
    "ref_A": float(ref_a),
    "ref_B": float(ref_b),
    "diff_A": abs(float(stats["collab"]) - float(ref_a)),
    "diff_B": abs(float(stats["collab"]) - float(ref_b)),
}))
"""


def measure_before():
    work = REPO / "results/research/issue677/.before_tree"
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


def fixture_model():
    torch.manual_seed(0)
    model = RQVAE(issue656.fixture_cfg(), in_dim=32)
    model.eval()
    torch.manual_seed(1)
    emb = torch.randn(300, 32)
    return model, emb


def fixed_aux(model, emb):
    aux = l2.LetterAux(REPO, ARM, emb, torch.device("cpu"), 1, 0)
    labels = np.arange(64) // 8
    aux._labels = {id(layer): labels.copy() for layer in model.rq.vq_layers}
    aux._labels_epoch = 1
    return aux


def forward(model, emb, ids):
    return model(emb[ids], return_quantized=True)


def batch_terms(model, aux, emb, ids):
    _, _, _, tokens, quantized = forward(model, emb, ids)
    _, stats = aux.auxiliary_loss(model, ids, quantized, tokens, epoch=1)
    return stats, quantized, tokens


def joint_gradient(model, aux, emb, ids):
    reconstructed, parts, _, tokens, quantized = forward(model, emb, ids)
    base, _ = entry.CRITERION(reconstructed, emb[ids], parts)
    aux_loss, _ = aux.auxiliary_loss(model, ids, quantized, tokens, epoch=1)
    (base + aux_loss).backward()
    return {id(p): p.grad.detach().clone() for p in model.parameters()}


def reference_gradient(model, aux, emb, ids):
    reconstructed, parts, _, tokens, quantized = forward(model, emb, ids)
    base, _ = entry.CRITERION(reconstructed, emb[ids], parts)
    collab = l2.collab_loss(quantized, aux.collab[ids], aux.proj_weight)
    div = 0.0
    for level, layer in enumerate(model.rq.vq_layers):
        div = div + l2.level_diversity(None, layer, tokens[:, level],
                                       aux._labels[id(layer)], aux.rng)
    div = div / len(model.rq.vq_layers)
    (base + l2.COEFF_COLLAB * collab + l2.COEFF_DIV * div).backward()
    return {id(p): p.grad.detach().clone() for p in model.parameters()}


def gradient_error(model, reference):
    error = 0.0
    for p, q in zip(model.parameters(), reference.parameters()):
        error = max(error, float((p.grad - q.grad).abs().max()))
    return error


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
        hard_ok = bool(torch.equal(first._indices(distances, False),
                                   distances.argmin(dim=-1)))
        path = REPO / "results/research/issue677/reload.pt"
        torch.save(model.rq.state_dict(), path)
        other = RQVAE(issue656.fixture_cfg(), in_dim=32)
        other.rq.load_state_dict(torch.load(path))
        other.eval()
        reload_ok = bool(torch.equal(other.rq(latent)[3], tokens))
        path.unlink()
    return {"hard_equals_argmin": hard_ok, "reload_tokens_equal": reload_ok}


def smoke_record():
    summary = REPO / "results/research/issue677/smoke_summary.json"
    if summary.is_file():
        data = json.loads(summary.read_text(encoding="utf-8"))
        return {"present": True, "exit_code": data.get("exit_code"),
                "epoch": [f"{data['loss']:.8f}", f"{data['recon']:.8f}",
                          f"{data['collision']:.6f}"],
                "exported_items": data.get("exported_unique")}
    log = REPO / "results/research/issue677/smoke.log"
    if not log.is_file():
        return {"present": False}
    text = log.read_text(encoding="utf-8", errors="replace")
    epoch = re.findall(r"\[RQ-VAE\] epoch=1 loss=([0-9.]+) recon=([0-9.]+).*?"
                       r"collision=([0-9.]+)", text)
    exported = re.findall(r"exported raw_shape=\((\d+), 3\)", text)
    return {"present": True,
            "epoch": epoch[-1] if epoch else None,
            "exported_items": int(exported[-1]) if exported else None}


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

    model, emb = fixture_model()
    A = torch.arange(17, 81)
    B = torch.arange(91, 155)
    stats_a, quant_a, tokens_a = batch_terms(model, fixed_aux(model, emb), emb, A)
    stats_b, quant_b, tokens_b = batch_terms(model, fixed_aux(model, emb), emb, B)
    aux_ref = fixed_aux(model, emb)
    with torch.no_grad():
        ref_a = float(l2.collab_loss(quant_a, aux_ref.collab[A], aux_ref.proj_weight))
        ref_b = float(l2.collab_loss(quant_b, aux_ref.collab[B], aux_ref.proj_weight))
        wrong_a = float(l2.collab_loss(quant_a, aux_ref.collab[B], aux_ref.proj_weight))
        wrong_b = float(l2.collab_loss(quant_b, aux_ref.collab[A], aux_ref.proj_weight))
    bound = (abs(stats_a["collab"] - ref_a) <= EPS
             and abs(stats_b["collab"] - ref_b) <= EPS
             and abs(stats_a["collab"] - wrong_a) > 1e-3
             and abs(stats_b["collab"] - wrong_b) > 1e-3)
    behaviours.append(behaviour(
        "each_micro_batch_uses_its_own_ids_and_quantisation",
        "author Eq. (3): quantised batch against cf_embedding[emb_idx] of the same batch",
        f"A={stats_a['collab']:.6f} ref_A={ref_a:.6f} B={stats_b['collab']:.6f} "
        f"ref_B={ref_b:.6f}",
        None, EPS,
        "two disjoint 64-item micro-batches through one model; the batch's own "
        "quantised vector is scored against its own CF rows and against the other batch",
        extra={"batch_A": {"stats": stats_a, "reference": ref_a,
                           "cross_reference": wrong_a},
               "batch_B": {"stats": stats_b, "reference": ref_b,
                           "cross_reference": wrong_b}},
        ok=bound))

    changed_tokens = tokens_a.clone()
    changed_tokens[:, 0] = (changed_tokens[:, 0] + 1) % 64
    _, stats_changed = fixed_aux(model, emb).auxiliary_loss(
        model, A, quant_a, changed_tokens, epoch=1)
    behaviours.append(behaviour(
        "diversity_uses_this_forward_selected_codewords",
        "author Eq. (4): embedding(indices) of the forward's hard codes",
        f"div_forward={stats_a['div']:.6f} div_other_codes={stats_changed['div']:.6f}",
        None, 1e-6,
        "same ids and quantisation, first-level codes shifted",
        extra={"forward": stats_a["div"], "shifted": stats_changed["div"]},
        ok=abs(stats_a["div"] - stats_changed["div"]) > 1e-6))

    torch.manual_seed(0)
    candidate = RQVAE(issue656.fixture_cfg(), in_dim=32)
    candidate.eval()
    torch.manual_seed(0)
    reference = RQVAE(issue656.fixture_cfg(), in_dim=32)
    reference.eval()
    candidate_grads = joint_gradient(candidate, fixed_aux(candidate, emb), emb, A)
    ref_grads = reference_gradient(reference, fixed_aux(reference, emb), emb, A)
    error = 0.0
    for p, q in zip(candidate.parameters(), reference.parameters()):
        error = max(error, float((p.grad - q.grad).abs().max()))
    behaviours.append(behaviour(
        "single_backward_equals_base_plus_the_batch_terms",
        "author _train_epoch: one backward over base + COEFF_COLLAB*Eq.(3) + "
        "COEFF_DIV*mean Eq.(4)",
        f"max_abs_gradient_error={error:.3e}",
        None, EPS,
        "same parameters, micro-batch and RQ forward; independent reference sum",
        extra={"max_abs_gradient_error": error, "stats": stats_a},
        ok=error <= EPS))

    epochs = {}
    aux = fixed_aux(model, emb)
    for epoch in (1, 2):
        _, _, _, tokens, quantized = forward(model, emb, A)
        _, epochs[epoch] = aux.auxiliary_loss(model, A, quantized, tokens, epoch=epoch)
    behaviours.append(behaviour(
        "regularisers_run_at_first_and_later_epochs",
        "#674 keeps both terms active from the first update; no epoch gate",
        f"epoch_1={epochs[1]} epoch_2={epochs[2]}",
        None, 0.0,
        "auxiliary_loss at epochs 1 and 2 on the same ids",
        extra={"measurement": epochs},
        ok=all(v > 0.0 for values in epochs.values()
               for v in (values["collab"], values["div"]))))

    before = measure_before()
    behaviours.append(behaviour(
        "pre_fix_regulariser_batch_was_not_the_training_batch",
        f"{BEFORE_COMMIT[:12]} LetterAux.step drew its own item batch once per epoch",
        f"before={before}",
        None, 0.0,
        "the pre-fix tree extracted from git: the aux draw overlaps but is not "
        "either training micro-batch, and its Eq. (3) matches neither reference",
        extra={"before": before},
        ok=(before["diff_A"] > 1e-3 and before["diff_B"] > 1e-3
            and "item_ids" not in before["step_signature"])))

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

    smoke = smoke_record()
    behaviours.append(behaviour(
        "real_entry_one_epoch_smoke",
        "the modified trainer with its real loader and exported SID",
        f"smoke={smoke}",
        None, 0.0,
        "one full epoch at the frozen hyper-parameters in a dedicated output dir",
        extra={"smoke": smoke},
        ok=(smoke.get("present") and smoke.get("epoch") is not None
            and smoke.get("exported_items") == 9922)))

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
                "Issue #674 keeps both terms active from the first update; #676 "
                "uses their fixed coefficients; #677 binds them to each real "
                "training micro-batch and its single RQ forward. The optimizer "
                "accumulation, global clipping and protocol are unchanged.",
            ],
        },
        "repair": {
            "issue": 677,
            "before_commit": BEFORE_COMMIT,
            "before_source_sha256": before_hashes,
            "after_source_sha256": after_hashes,
            "config_changed": False,
            "real_entry_smoke": smoke,
            "full_stage2_or_stage3_run": False,
        },
        "deviation": {},
        "gap": "",
        "checked_at": datetime.now(timezone.utc).isoformat(),
    }
    out_dir = audit_ten.evidence_dir(str(REPO), ARM, cfg)
    out_dir.mkdir(parents=True, exist_ok=True)
    name = (f"{current['commit'][:12]}__"
            f"{(current['config_sha256'] or 'noconfig')[:12]}__issue677.json")
    out_path = out_dir / name
    out_path.write_text(json.dumps(evidence, indent=2, ensure_ascii=False) + "\n",
                        encoding="utf-8")

    md = ["# LETTER per-batch regularisers (issue #677)", "",
          f"- candidate: `{current['tree']}` @ `{current['commit']}`",
          f"- before: `{BEFORE_COMMIT}`",
          f"- source digest: `{current['source_digest']}`",
          f"- config sha256: `{current['config_sha256']}`",
          f"- reference: {issue656.REFERENCE_ID}", f"- verdict: **{verdict}**", "",
          "| behaviour | passed |", "|---|---|"]
    for row in behaviours:
        md.append(f"| {row['name']} | {row['passed']} |")
    md.append("")
    (REPO / "results/research/issue677/letter_batch_binding.md").write_text(
        "\n".join(md), encoding="utf-8")

    print(f"evidence: {out_path.relative_to(REPO)}")
    print(f"verdict: {verdict}")
    return 0 if verdict == "ALIGNED" else 1


if __name__ == "__main__":
    raise SystemExit(main())
