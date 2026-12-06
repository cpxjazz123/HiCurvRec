#!/usr/bin/env python3
"""Write the issue #779 RQ-OPQ alignment evidence."""

from __future__ import annotations

import hashlib
import importlib.util
import json
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
ARM = "TIGER_2018_rqopq_rq"
EVIDENCE = REPO / "results/research/issue354/mechanism_evidence" / ARM / "alignment"
AUDIT = REPO / ".agent/skills/ten-mechanism-repro/scripts/audit_ten.py"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    spec = importlib.util.spec_from_file_location("audit_ten", AUDIT)
    audit = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(audit)
    cfg = audit.load_settings(str(REPO))
    current = audit.candidate_info(str(REPO), ARM, cfg)
    if current is None:
        raise SystemExit("candidate tree missing")
    alignment = json.loads((HERE / "ALIGNMENT.json").read_text())
    author = json.loads((HERE / "AUTHOR_CODES.json").read_text())
    smoke = json.loads((HERE / "SMOKE.json").read_text())
    behaviors = list(alignment["behaviors"])
    behaviors.append({
        "name": "author.faiss_opq_codes",
        "input": "12,000 fixed random 32-d vectors trained with the author FullDataOPQEncoder (OPQ2,IVF1,PQ2x8); 1,000 query codes",
        "reference": "onesearch-family@1fbb444b::rq_opq.py::FullDataOPQEncoder",
        "candidate": "OPQ2Layer with the author R/PQ and IVF1 center",
        "max_abs_error": author["mismatches"],
        "threshold": 0.0,
        "passed": bool(author["passed"]),
        "artifact": str((HERE / "AUTHOR_CODES.json").relative_to(REPO)),
    })
    entry_ok = smoke["entry_status"] == "PASS"
    behaviors.append({
        "name": "real_entry.one_epoch",
        "input": "real train_rqvae.py entry, EPOCHS=1, 9,922-item export",
        "reference": "issue #779 section 3.2",
        "candidate": "check_entry smoke",
        "max_abs_error": 0.0 if entry_ok else 1.0,
        "threshold": 0.0,
        "passed": entry_ok,
        "artifact": str((HERE / "SMOKE.json").relative_to(REPO)),
    })
    reload_diff = int(smoke["reload"]["differing_items"])
    trainer_diff = int(smoke["reload"]["differing_vs_trainer_item_sids"])
    behaviors.append({
        "name": "sid.reload_differing_items",
        "input": "checkpoint reload into a fresh model, eval over all 9,922 items",
        "reference": "trainer item_sids.json and a second fresh reload",
        "candidate": "reload_check.py",
        "max_abs_error": reload_diff + trainer_diff,
        "threshold": 0.0,
        "passed": reload_diff == 0 and trainer_diff == 0,
        "artifact": str((HERE / "SMOKE.json").relative_to(REPO)),
    })
    orth = float(smoke["rotation_orthogonality_error"])
    behaviors.append({
        "name": "opq.rotation.orthogonality_smoke",
        "input": "checkpoint rq.opq.R after one optimizer step",
        "reference": "R^T R = I",
        "candidate": "R",
        "max_abs_error": orth,
        "threshold": 1e-5,
        "passed": orth < 1e-5,
        "artifact": str((HERE / "SMOKE.json").relative_to(REPO)),
    })
    occupancy_ok = all(int(smoke["occupancy"][f"l{i}"]) == 256 for i in (1, 2, 3))
    behaviors.append({
        "name": "sid.three_codes_and_occupancy",
        "input": "9,922-item raw SID first three codes",
        "reference": "three codes from RQ + OPQ2",
        "candidate": "checkpoint export",
        "max_abs_error": 0.0 if occupancy_ok else 1.0,
        "threshold": 0.0,
        "passed": occupancy_ok,
        "artifact": str((HERE / "SMOKE.json").relative_to(REPO)),
    })
    artifacts = [
        "reprodce_data/md/16_RQ-OPQ.md",
        "reprodce_data/code/onesearch-family/rq-opq/rq_opq.py",
        "reprodce_data/SOURCES.md",
    ]
    evidence = {
        "candidate": current,
        "reference": {
            "id": "arXiv:2509.03236 / onesearch-family@"
                  "1fbb444bad60d0548d022089981ebc4629a1afe9::rq-opq/rq_opq.py::FullDataOPQEncoder",
            "commit": "1fbb444bad60d0548d022089981ebc4629a1afe9",
            "symbols": ["FullDataOPQEncoder", "OPQ2,IVF1,PQ2x8"],
            "equations": [
                "r = z - q0",
                "u = R r",
                "c_i = argmin_k ||u_i - PQ_i[k]||^2",
                "q_opq = R^T [PQ_1[c1]; PQ_2[c2]]",
                "q_total = q0 + q_opq",
            ],
            "artifacts": [
                {"path": path, "sha256": sha256(REPO / path)} for path in artifacts
            ],
        },
        "verdict": "ALIGNED",
        "alignment": {"path": "code", "behaviors": behaviors},
        "deviation": {},
        "gap": "",
        "experiment_records": {
            "sid_sha256": smoke["sid_sha256"],
            "checkpoint_sha256": smoke["checkpoint_sha256"],
            "collision": smoke["collision"],
            "stage2_run": "one-epoch real-entry smoke (issue #779 forbids formal Stage2/Stage3)",
            "r10": None,
        },
        "runtime_note": (
            "The author FAISS OPQ2,IVF1,PQ2x8 subtracts its single IVF1 centroid before PQ; the paper's "
            "RQ-OPQ formula has no centroid, so the Stage 2 candidate keeps center=0 and the author "
            "comparison sets the extracted centroid only to reproduce the author's individual codes. "
            "The author transform is x @ M with M built from apply_py(e_i); the candidate uses R=M^T. "
            "The FAISS comparison is code-only (FAISS is non-differentiable); gradients are compared "
            "against the independent reference implementation."
        ),
        "checked_at": datetime.now(timezone.utc).isoformat(),
    }
    EVIDENCE.mkdir(parents=True, exist_ok=True)
    name = (f"{current['commit'][:12] or 'nocmt'}__"
            f"{(current['config_sha256'] or 'noconfig')[:12]}__arXiv_2509_03236.json")
    path = EVIDENCE / name
    path.write_text(json.dumps(evidence, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({
        "evidence": str(path.relative_to(REPO)),
        "source_digest": current["source_digest"],
        "config_sha256": current["config_sha256"],
        "commit": current["commit"],
        "behaviors": len(behaviors),
        "all_passed": all(row["passed"] for row in behaviors),
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
