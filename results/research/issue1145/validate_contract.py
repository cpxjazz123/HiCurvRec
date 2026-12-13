"""Issue #1145: static machine check of the retrieval-rerank contract."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

ROOT = next(p for p in Path(__file__).resolve().parents if (p / "stage2_RQ-VAE").is_dir() and (p / "results").is_dir())
OUT = Path(__file__).resolve().parent


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    c = json.loads((OUT / "CONTRACT.json").read_text())
    failures = []
    total = 0

    def check(name, ok, detail):
        nonlocal total
        total += 1
        if not ok:
            failures.append({"name": name, "detail": detail})

    check("schema", c.get("schema") == "genrec.issue1145.retrieval_rerank_contract/1", c.get("schema"))
    check("issue", c.get("issue") == 1145, c.get("issue"))
    check("status", c.get("status") == "AWAITING_AUTHORIZATION", c.get("status"))
    check("mode", c.get("mode") == "DOCUMENTATION_ONLY", c.get("mode"))
    frozen = c["frozen"]
    entries = (("graph", "path", "sha256"), ("phase1_stage3", "checkpoint_path", "checkpoint_sha256"),
               ("phase1_sid", "path", "sha256"))
    for name, path_key, hash_key in entries:
        path = ROOT / frozen[name][path_key]
        check(f"{name}.exists", path.is_file(), str(path))
        if path.is_file():
            check(f"{name}.sha256", sha(path) == frozen[name][hash_key], [sha(path), frozen[name][hash_key]])
    tf = ROOT / frozen["phase1_stage3"]["test_final_path"]
    if tf.is_file():
        data = json.loads(tf.read_text())
        full = round(float(data["test_recall@10"]) * int(data["n_eval"]))
        check("test_final.full_hits", full == 2136, full)
        check("test_final.n_eval", int(data["n_eval"]) == 24772, data["n_eval"])
        check("test_final.sid_sha256", data["sid_sha256"] == frozen["phase1_sid"]["sha256"], data["sid_sha256"])
        check("test_final.checkpoint_sha256", data["stage3_checkpoint_sha256"] == frozen["phase1_stage3"]["checkpoint_sha256"], data["stage3_checkpoint_sha256"])
    ceil = c["ceiling_precheck"]
    check("ceiling.min_headroom", ceil["min_headroom_hits"] == 300, ceil["min_headroom_hits"])
    check("ceiling.min_hits20", ceil["min_hits_at_20_exclusive"] == 2136, ceil["min_hits_at_20_exclusive"])
    check("ceiling.not_exported", ceil["candidate_dump_status"] == "NOT_EXPORTED" and ceil["candidate_dump_sha256"] is None, ceil)
    check("ceiling.no_training", ceil["no_training"] is True, ceil["no_training"])
    rerank = c["rerank"]
    check("rerank.no_absF", "|F|" in rerank["prior_policy"] and "no |F|" in rerank["prior_policy"], rerank["prior_policy"])
    check("rerank.no_signed_exp", "signed exponential" in rerank["prior_policy"], rerank["prior_policy"])
    check("rerank.no_scan", rerank["no_threshold_scan"] is True, rerank["no_threshold_scan"])
    check("rerank.min_margin", rerank["min_margin_hits"] == 8, rerank["min_margin_hits"])
    check("rerank.p_threshold", rerank["p_threshold"] == 0.05, rerank["p_threshold"])
    auth = c["authorization"]
    check("auth.pending", auth["state"] == "PENDING", auth["state"])
    for key in ("no_stage2_stage3_training", "no_target_or_sid_change", "no_replay"):
        check(f"auth.{key}", auth[key] is True, auth[key])
    meta = c["metadata_correction"]
    check("metadata.known", meta["observed_issue_field"] == 1143 and meta["expected_issue_field"] == 1144 and meta["action"] == "documented_not_mutated", meta)
    payload = {"schema": "genrec.issue1145.contract_check/1", "issue": 1145,
               "pass": not failures, "checks": total, "failures": failures}
    (OUT / "CONTRACT_CHECK.json").write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps({"pass": not failures, "failures": failures}, indent=2))
    return 0 if not failures else 1


if __name__ == "__main__":
    raise SystemExit(main())
