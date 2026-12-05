"""Guided SID (group 5) alignment evidence.

Paper: arXiv:2609.22227v1 (md/05_GuidedSID.md).  No author repository is
registered; the auxiliary CAT-ID2 tree is only a category-tree reference and is
not used as the mechanism source.  Behaviours checked against the paper:

* the guided level takes the predefined attribute label instead of the nearest
  codeword, while its codebook vector keeps training through reconstruction;
* the remaining levels are standard residual quantization on the true residual;
* trie-merge: canonical paths, bottom-up merge of the two smallest siblings
  under the parent with the smallest child, exactly K buckets.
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
ARM = "TIGER_2018_guided_rq"
TREE = REPO / "stage2_RQ-VAE/reproduce" / ARM
SKILL = REPO / ".agent/skills/ten-mechanism-repro/scripts"
BUCKETS = REPO / "results/research/issue354/guided_sid_buckets.npz"
BUILDER = REPO / "results/research/issue601/build_buckets.py"
REFERENCE_ARTIFACTS = ("reprodce_data/md/05_GuidedSID.md",)
REFERENCE_ID = "arXiv:2609.22227v1"

sys.path.insert(0, str(TREE))
sys.path.insert(0, str(SKILL))

from model import RQVAE  # noqa: E402

spec = importlib.util.spec_from_file_location("audit_ten", SKILL / "audit_ten.py")
audit_ten = importlib.util.module_from_spec(spec)
spec.loader.exec_module(audit_ten)
bspec = importlib.util.spec_from_file_location("build_buckets", BUILDER)
builder = importlib.util.module_from_spec(bspec)
bspec.loader.exec_module(builder)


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
        "artifact": "results/research/guided_alignment/guided_alignment.md",
    }
    if extra:
        row.update(extra)
    print(f"[{'PASS' if passed else 'FAIL'}] {name}: max_abs_error={error:.3e} "
          f"threshold={threshold:.1e}")
    return row


def cfg():
    return SimpleNamespace(hidden_sizes=(16, 32), codebook_num=3,
                           codebook_size=(256, 16, 16), codebook_dim=32,
                           dropout=0.0, beta=0.25, vq_type="vq",
                           ema_decay=0.99, fix_code_embs=False,
                           sk_epsilon=0.003, sk_iters=50)


def paper_merge(leaves, budget):
    """Bottom-up: parent with the smallest smallest-child, merge its two smallest."""
    groups = {}
    for path, freq in leaves:
        parent = path[:-1]
        groups.setdefault(parent, []).append(
            {"members": frozenset([path]), "freq": freq})
    total = len(leaves)
    while total > budget:
        best = None
        for parent, kids in groups.items():
            if len(kids) < 2:
                continue
            ordered = sorted(kids, key=lambda k: (k["freq"], sorted(k["members"])[0]))
            score = (ordered[0]["freq"], parent)
            if best is None or score < best[0]:
                best = (score, parent, ordered)
        if best is None:
            break
        _, parent, ordered = best
        a, b = ordered[0], ordered[1]
        merged = {"members": a["members"] | b["members"],
                  "freq": a["freq"] + b["freq"]}
        groups[parent] = [k for k in groups[parent] if k is not a and k is not b]
        groups[parent].append(merged)
        total -= 1
    return {k["members"] for kids in groups.values() for k in kids}


def main() -> int:
    behaviours = []

    # 1. Trie-merge against the paper's rule on three parents and 300 leaves.
    leaves = []
    for p, name in enumerate(("A", "B", "C")):
        for i in range(100):
            leaves.append(((name, f"L{i:03d}"), 1 + i + 1000 * p))
    candidate_buckets = builder.merge_to_budget([
        {"pos": path[:-1], "path": path, "members": {path}, "freq": freq}
        for path, freq in leaves
    ])
    got = {frozenset(b["members"]) for b in candidate_buckets}
    ref = paper_merge(leaves, builder.BUDGET)
    behaviours.append(behaviour(
        "trie_merge_matches_the_paper_rule",
        "repeatedly merge the two smallest siblings under the parent whose "
        "smallest child has the fewest items, until exactly K buckets remain",
        f"buckets={len(got)} equal={got == ref}",
        None, 0.0,
        "300 canonical leaves under three parents, budget 255",
        extra={"buckets": len(got), "budget": builder.BUDGET,
               "partition_equal": got == ref},
        ok=(len(got) == builder.BUDGET and got == ref)))

    # 2. Bucket map: 255 fitted buckets + reserved 0, full coverage.
    data = np.load(BUCKETS, allow_pickle=True)
    buckets = data["buckets"]
    nonempty = int((buckets > 0).sum())
    behaviours.append(behaviour(
        "bucket_map_has_the_fixed_budget_and_full_coverage",
        "the guided level uses at most K=256 codes; index 0 is reserved for "
        "missing attributes, the fitted trie-merge fills 1..255",
        f"items={buckets.shape[0]} distinct={len(np.unique(buckets))} "
        f"missing={int((buckets == 0).sum())}",
        None, 0.0,
        "the frozen 2018 training-side bucket map",
        extra={"items": int(buckets.shape[0]),
               "distinct_codes": int(len(np.unique(buckets))),
               "fitted_buckets": int(len(data["codes"])),
               "missing_items": int((buckets == 0).sum()),
               "nonempty_items": nonempty},
        ok=(buckets.shape[0] == 9922 and int(buckets.min()) == 0
            and int(buckets.max()) == 255 and len(data["codes"]) == 255)))

    # 3. Forced first code, its reconstruction gradient, standard finer levels.
    torch.manual_seed(0)
    model = RQVAE(cfg(), in_dim=64)
    x = torch.randn(24, 64)
    first = torch.tensor([0, 3, 7, 11, 19, 23, 31, 47, 63, 91,
                          127, 150, 199, 200, 210, 220, 230, 240,
                          245, 250, 251, 253, 254, 255])
    z = model.encoder(x)
    q, parts, _, tokens = model.rq(z, first_codes=first)
    emb0 = model.rq.vq_layers[0].embed.weight
    q0 = emb0[first]
    loss = F.mse_loss(q, z)
    loss.backward()
    forced_grad = float(emb0.grad[first].abs().sum())
    zeros = q.detach() - q0.detach()
    # finer levels are standard residual quantisation on z - q0
    residual1 = (z - q0).detach()
    cost1 = model.rq.vq_layers[1]._distances(residual1)
    tok1_ref = cost1.argmin(-1)
    residual2 = residual1 - model.rq.vq_layers[1].embed.weight[tok1_ref]
    tok2_ref = model.rq.vq_layers[2]._distances(residual2).argmin(-1)
    behaviours.append(behaviour(
        "forced_first_code_trains_and_keeps_finer_levels_standard",
        "paper Sec. 3.2: c_0 = attribute label, the level-0 codebook vector "
        "keeps training; levels 1..L-1 remain nearest-codeword RQ",
        f"first_match={bool(torch.equal(tokens[:, 0], first))} "
        f"level1={bool(torch.equal(tokens[:, 1], tok1_ref))} "
        f"level2={bool(torch.equal(tokens[:, 2], tok2_ref))}",
        None, 0.0,
        "24 items, forced codes spread over the 256 codebook, real RQVAE",
        extra={"first_match": bool(torch.equal(tokens[:, 0], first)),
               "finer_level_1_match": bool(torch.equal(tokens[:, 1], tok1_ref)),
               "finer_level_2_match": bool(torch.equal(tokens[:, 2], tok2_ref)),
               "forced_grad_sum": forced_grad,
               "quantized_is_sum_of_picked": bool(
                   torch.allclose(q.sum(1), (q0 + model.rq.vq_layers[1].embed.weight[tokens[:, 1]]
                                             + model.rq.vq_layers[2].embed.weight[tokens[:, 2]]).sum(1),
                                  atol=1e-6)),
               "finer_residual_magnitude": float(zeros.norm(dim=-1).mean())},
        ok=(bool(torch.equal(tokens[:, 0], first))
            and bool(torch.equal(tokens[:, 1], tok1_ref))
            and bool(torch.equal(tokens[:, 2], tok2_ref))
            and forced_grad > 0)))

    # 4. Bucket initialisation uses the training-side encoded means.
    torch.manual_seed(1)
    model2 = RQVAE(cfg(), in_dim=64)
    emb = torch.randn(400, 64)
    bucket_train = torch.arange(400) % 8
    model2.init_codebook(emb, bucket_train)
    encoded = model2.encoder(emb).detach()
    mean_errors = []
    for b in torch.unique(bucket_train).tolist():
        want = encoded[bucket_train == b].mean(0)
        got = model2.rq.vq_layers[0].embed.weight[b].detach()
        mean_errors.append(float((got - want).abs().max()))
    behaviours.append(behaviour(
        "bucket_means_initialise_the_guided_level",
        "the guided codebook vector is the training-side encoded mean of its "
        "attribute bucket; the finer levels start from the true residual",
        f"max error={max(mean_errors):.3e}",
        None, 0.0,
        "400 items, eight buckets, 256-codeword first level",
        extra={"max_mean_error": max(mean_errors),
               "buckets": 8},
        ok=max(mean_errors) <= 1e-6))

    # 5. Export path and checkpoint reload carry the forced map.
    torch.manual_seed(2)
    batch = torch.randn(64, 64)
    first_all = torch.from_numpy(buckets[:64].astype(np.int64))
    model2.eval()
    with torch.no_grad():
        t1 = model2.get_indices(batch, first_codes=first_all)
    clone = RQVAE(cfg(), in_dim=64)
    clone.load_state_dict(model2.state_dict())
    clone.eval()
    with torch.no_grad():
        t2 = clone.get_indices(batch, first_codes=first_all)
    behaviours.append(behaviour(
        "export_and_reload_keep_the_guided_first_code",
        "get_indices(first_codes=bucket_map) writes the attribute code and a "
        "reloaded checkpoint exports the same SID bitwise",
        f"first_match={bool(torch.equal(t1[:, 0], first_all))} "
        f"reload_equal={bool(torch.equal(t1, t2))}",
        None, 0.0,
        "64 items from the frozen map, real export path",
        extra={"first_match": bool(torch.equal(t1[:, 0], first_all)),
               "reload_equal": bool(torch.equal(t1, t2))},
        ok=(bool(torch.equal(t1[:, 0], first_all)) and bool(torch.equal(t1, t2)))))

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
                "The paper's guided level is a 256-code country attribute with "
                "no missing values.  Our 2018 category paths include missing "
                "items, so index 0 is reserved for them and the fitted trie "
                "uses 255 buckets; the guided code is still the deterministic "
                "attribute label, not a nearest-codeword choice.",
                "The guided level's residual is detached before the finer "
                "levels (issue #481): the value is the standard RQ residual, "
                "and the level-0 codebook vector receives the reconstruction "
                "gradient directly.  This keeps the codebook trainable as the "
                "paper requires while avoiding a cancelling STE identity.",
                "The trie-merge implementation is frozen in "
                "results/research/issue601/build_buckets.py and the bucket map "
                "is a data artifact; the evidence checks the merge rule, the "
                "budget, and the forced-code path, not the file's provenance.",
            ],
        },
        "deviation": {},
        "gap": "",
        "checked_at": datetime.now(timezone.utc).isoformat(),
    }
    out_dir = audit_ten.evidence_dir(str(REPO), ARM, cfg_audit)
    out_dir.mkdir(parents=True, exist_ok=True)
    name = (f"{current['commit'][:12]}__"
            f"{(current['config_sha256'] or 'noconfig')[:12]}__guided.json")
    out_path = out_dir / name
    out_path.write_text(json.dumps(evidence, indent=2, ensure_ascii=False) + "\n",
                        encoding="utf-8")

    md = ["# Guided SID alignment (group 5)", "",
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
    (REPO / "results/research/guided_alignment/guided_alignment.md").write_text(
        "\n".join(md), encoding="utf-8")

    print(f"evidence: {out_path.relative_to(REPO)}")
    print(f"verdict: {verdict}")
    return 0 if verdict == "ALIGNED" else 1


if __name__ == "__main__":
    raise SystemExit(main())
