"""Record the current MISALIGNED verdicts for the three remaining groups.

This is deliberately evidence-only: R3-VAE, GRIT-VQ and QINCo still differ from
their papers on specified formula/architecture points, so the audit must not
report ALIGNED.  Each JSON carries a concrete candidate file, a mechanical
deviation and the check that exposes it; the fixes are tracked by the linked
issues.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

REPO = next(p for p in Path(__file__).resolve().parents
            if (p / "stage2_RQ-VAE/reproduce").is_dir())
SKILL = REPO / ".agent/skills/ten-mechanism-repro/scripts"
spec = importlib.util.spec_from_file_location("audit_ten", SKILL / "audit_ten.py")
audit_ten = importlib.util.module_from_spec(spec)
spec.loader.exec_module(audit_ten)


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


CASES = {
    "TIGER_2018_r3_rq": {
        "reference": "arXiv:2604.11440v3",
        "artifacts": ("reprodce_data/md/07_R3-VAE.md",),
        "candidate_file": "stage2_RQ-VAE/reproduce/TIGER_2018_r3_rq/model/layers.py",
        "candidate_lines": "300-330",
        "deviation": (
            "The paper projects x by the learnable reference vector "
            "alpha=<x,r>/||r||^2 and starts from e0=x-alpha r, then scores "
            "codewords with the normalised dot product and a full softmax; "
            "candidate R3VQLayer uses a per-dimension reference-weighted "
            "squared Euclidean score, a top-K softmax with temperature, and "
            "has no alpha/e0 projection. The paper's SC/PD metrics and "
            "L_metric=-SC+PD are not implemented."
        ),
        "check": (
            "On a fixed latent/codebook, compute the paper's e0 and "
            "s_k=<e,c>/(||e|| ||c||) and the candidate's score "
            "-(latent-emb)^2*ref; the argmax and weights differ. grep for "
            "'SC('/'PD('/'metric' finds no implementation."
        ),
    },
    "TIGER_2018_grit3_rq": {
        "reference": "arXiv:2602.01140",
        "artifacts": ("reprodce_data/md/08_GRIT-VQ.md",),
        "candidate_file": "stage2_RQ-VAE/reproduce/TIGER_2018_grit3_rq/model/layers.py",
        "candidate_lines": "160-190",
        "deviation": (
            "The paper's default integrated transform is E'=row_normalise("
            "M E W) with M=A B^T of small rank r and a spectral clipping of "
            "W. GritVQLayer implements only E W (M=I) and applies neither "
            "the row-wise L2 normalisation nor the spectral constraint."
        ),
        "check": (
            "Set a nontrivial low-rank M and compare get_code_embs() with "
            "row_normalise(M @ E @ W); the candidate returns E @ W. The "
            "candidate has no M/row-normalisation/spectral-clip parameters."
        ),
    },
    "TIGER_2018_qinco3_rq": {
        "reference": "arXiv:2401.14732 + facebookresearch/Qinco@5a324954",
        "artifacts": ("reprodce_data/md/10_QINCo.md",
                      "reprodce_data/code/Qinco/README.md"),
        "candidate_file": "stage2_RQ-VAE/reproduce/TIGER_2018_qinco3_rq/model/qinco.py",
        "candidate_lines": "22-45",
        "deviation": (
            "The paper's f first applies an affine 2D->D projection and then "
            "L=4 residual blocks (each D->h->D with an input-output residual "
            "connection), with f_1=identity and base codebooks initialised "
            "from a pre-trained conventional RQ. QincoLayer uses one "
            "2D->h->D MLP added to the base codeword and initialises the base "
            "codebooks by per-level residual KMeans."
        ),
        "check": (
            "Inspect candidate_vectors and count the residual blocks (one MLP, "
            "no block loop); inspect RQLayer.init_codebook, which runs KMeans "
            "per level instead of loading a pre-trained RQ base."
        ),
    },
}


def main() -> int:
    cfg = audit_ten.load_settings(str(REPO))
    written = []
    for arm, case in CASES.items():
        current = audit_ten.candidate_info(str(REPO), arm, cfg)
        if current is None:
            raise SystemExit(f"candidate tree not found for {arm}")
        artifacts = [{"path": p, "sha256": sha256_file(REPO / p)}
                     for p in case["artifacts"]]
        evidence = {
            "candidate": current,
            "reference": {"id": case["reference"], "artifacts": artifacts},
            "verdict": "MISALIGNED",
            "alignment": {
                "path": "paper",
                "behaviors": [],
                "findings": [case["deviation"]],
            },
            "deviation": {
                "candidate_file": case["candidate_file"],
                "candidate_lines": case["candidate_lines"],
                "deviation": case["deviation"],
                "check": case["check"],
            },
            "gap": "",
            "checked_at": datetime.now(timezone.utc).isoformat(),
        }
        out_dir = audit_ten.evidence_dir(str(REPO), arm, cfg)
        out_dir.mkdir(parents=True, exist_ok=True)
        name = (f"{current['commit'][:12]}__"
                f"{(current['config_sha256'] or 'noconfig')[:12]}__misaligned.json")
        path = out_dir / name
        path.write_text(json.dumps(evidence, indent=2, ensure_ascii=False) + "\n",
                        encoding="utf-8")
        written.append(str(path.relative_to(REPO)))
        print("wrote", path.relative_to(REPO))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
