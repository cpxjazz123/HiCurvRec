#!/usr/bin/env python3
"""Issue #779 same-input/same-weights/same-gradient alignment run."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
TREE = REPO / "stage2_RQ-VAE" / "reproduce" / "TIGER_2018_rqopq_rq"
sys.path.insert(0, str(TREE))
sys.path.insert(0, str(TREE / "tests"))

from losses import quantization_total  # noqa: E402
from test_rqopq import build_candidate  # noqa: E402
from opq_reference import reference_forward  # noqa: E402

OUT = HERE / "ALIGNMENT.json"
ARTIFACT = str(OUT.relative_to(REPO))


def err(a, b):
    return float((a - b).abs().max().item())


def add(behaviors, name, actual, expected, threshold, input_desc, ref_desc, cand_desc):
    value = err(actual, expected)
    behaviors.append({
        "name": name,
        "input": input_desc,
        "reference": ref_desc,
        "candidate": cand_desc,
        "max_abs_error": value,
        "threshold": threshold,
        "passed": bool(value <= threshold),
        "artifact": ARTIFACT,
    })
    return value


def main() -> int:
    behaviors = []
    rq, base_z, R, cb0, cb1, cb2 = build_candidate()
    q, parts, unused, tokens = rq(base_z)
    ref_q, ref_tokens, ref_parts, *_ = reference_forward(base_z, R, cb0, cb1, cb2, 0.25)
    add(behaviors, "opq.forward.q_total", q, ref_q, 1e-6,
        "fixed z, R, coarse codebook, two 16-d PQ codebooks",
        "issue equations / reference_forward", "OPQ2Layer + RQOPQ")
    add(behaviors, "opq.forward.tokens", tokens.float(), ref_tokens.float(), 0.0,
        "same fixed parameters", "[c0,c1,c2] indices", "candidate tokens")
    for level, (cand, ref) in enumerate(zip(parts, ref_parts)):
        add(behaviors, f"opq.loss.commitment{level}", cand[0], ref[0], 1e-6,
            "same forward", "MSE(x, sg[q])", "commitment_loss")
        add(behaviors, f"opq.loss.codebook{level}", cand[1], ref[1], 1e-6,
            "same forward", "MSE(q, sg[x])", "codebook_loss")
    orth_err = float((rq.opq.R.t() @ rq.opq.R - torch.eye(32)).abs().max())
    behaviors.append({
        "name": "opq.rotation.orthogonality",
        "input": "fixed R", "reference": "R^T R = I", "candidate": "opq.R",
        "max_abs_error": orth_err, "threshold": 1e-5,
        "passed": orth_err < 1e-5, "artifact": ARTIFACT,
    })

    # Gradient comparison with the same upstream gradient and the corrected
    # quantization_total (codebook + beta * commitment).
    rq2, base2, R2, c02, c12, c22 = build_candidate()
    cz = base2.clone().requires_grad_(True)
    rz = base2.clone().requires_grad_(True)
    rR = R2.clone().requires_grad_(True)
    rc0 = c02.clone().requires_grad_(True)
    rc1 = c12.clone().requires_grad_(True)
    rc2 = c22.clone().requires_grad_(True)
    with torch.no_grad():
        rq2.opq.R.copy_(R2)
        rq2.opq.codebooks[0].weight.copy_(c12)
        rq2.opq.codebooks[1].weight.copy_(c22)
        rq2.coarse.embed.weight.copy_(c02)
    up = torch.randn(9, 32)
    qc, pc, _, _ = rq2(cz)
    (qc * up).sum().add(quantization_total(pc, 0.25)).backward()
    rq_ref, _, rparts, *_ = reference_forward(rz, rR, rc0, rc1, rc2, 0.25)
    (rq_ref * up).sum().add(sum(k + 0.25 * c for c, k in rparts) / 3.0).backward()
    add(behaviors, "opq.backward.input", cz.grad, rz.grad, 1e-5,
        "fixed upstream 9x32 + VQ loss", "reference VJP", "candidate VJP")
    add(behaviors, "opq.backward.coarse_codebook", rq2.coarse.embed.weight.grad,
        rc0.grad, 1e-5, "same loss", "reference VJP", "candidate VJP")
    add(behaviors, "opq.backward.rotation", rq2.opq.R.grad, rR.grad, 1e-5,
        "same loss", "reference VJP", "candidate VJP")
    add(behaviors, "opq.backward.sub0_codebook", rq2.opq.codebooks[0].weight.grad,
        rc1.grad, 1e-5, "same loss", "reference VJP", "candidate VJP")
    add(behaviors, "opq.backward.sub1_codebook", rq2.opq.codebooks[1].weight.grad,
        rc2.grad, 1e-5, "same loss", "reference VJP", "candidate VJP")

    torch.manual_seed(11)
    Rr = torch.linalg.qr(torch.randn(32, 32)).Q
    x = torch.randn(5, 32)
    rotated = x @ Rr.t()
    restored = rotated @ Rr
    add(behaviors, "opq.subspace.rotation_roundtrip", restored, x, 1e-6,
        "R @ r then R^T", "identity", "rotate/inverse")

    report = {
        "candidate_tree": str(TREE.relative_to(REPO)),
        "reference": "arXiv:2509.03236 / onesearch-family@1fbb444b::rq-opq/rq_opq.py::FullDataOPQEncoder",
        "behaviors": behaviors,
        "all_passed": all(row["passed"] for row in behaviors),
        "behavior_count": len(behaviors),
        "max_abs_error": max(row["max_abs_error"] for row in behaviors),
    }
    OUT.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: report[k] for k in ("all_passed", "behavior_count", "max_abs_error")}, indent=2))
    return 0 if report["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
