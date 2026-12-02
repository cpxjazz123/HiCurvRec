"""Issue #416/#417: the ten-group completion gate with evidence-content checks.

Only a complete, same-run, hash-consistent receipt can mark a row verified; a missing or
invalid receipt, a refused admission, a wrong trainer, mixed runs or a non-finite metric all
keep the task in_progress. A single group's success never closes the task.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

BASELINE_R10 = 0.0845
COLLISION_GATE = 0.4
FROZEN_TRAINER = "a0780aa6892b694538de2265172e0691fe48cb425c2f2757d4d21c1b1f9ecd96"

GROUPS = [
    {"id": "1-letter", "mechanism": "letter-eq4-clean", "mis": False},
    {"id": "2-cost", "mechanism": "cost-eq4-5", "mis": False},
    {"id": "3-quasid", "mechanism": "quasid", "mis": False},
    {"id": "4-hgrec", "mechanism": "hgrec-hyperbolic", "mis": False},
    {"id": "5-guided", "mechanism": "guided-category-buckets", "mis": False},
    {"id": "6-drq", "mechanism": "drq-continuous-kmeans", "mis": False},
    {"id": "7-r3", "mechanism": "r3-full-softmax", "mis": False},
    {"id": "8-grit", "mechanism": "grit-vq", "mis": False},
    {"id": "9-rotation", "mechanism": "rotation-trick", "mis": False},
    {"id": "10-qinco", "mechanism": "qinco-shared-shift", "mis": True},
]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load(path: Path):
    try:
        return json.loads(path.read_text())
    except (OSError, json.JSONDecodeError):
        return None


def evaluate(repo: Path | str) -> dict:
    repo = Path(repo)
    reg = _load(repo / "results" / "research" / "issue354" / "ten_group_evidence.json") or {}
    groups = reg.get("groups", {})
    ledger = _load(repo / "results" / "research" / "issue139" / "r2_ledger.json") or {}
    r2_by_arm = {str(e.get("arm")): num for num, e in ledger.items() if isinstance(e, dict)}
    rows = []
    for group in GROUPS:
        gid = group["id"]
        entry = groups.get(gid) or {}
        row = {"id": gid, "arm": entry.get("arm"), "mechanism": group["mechanism"],
               "status": "pending", "raw_r10": None, "verified": False,
               "missing": [], "conflicts": [], "reason": ""}
        for key in ("arm", "stage2_run", "generation", "trainer_sha256", "r2"):
            if not entry.get(key):
                row["missing"].append(key)
        if entry.get("trainer_sha256") and entry["trainer_sha256"] != FROZEN_TRAINER:
            row["conflicts"].append("trainer-not-frozen")
        arm = entry.get("arm") or group.get("arm")
        run = entry.get("stage2_run")
        gen = entry.get("generation")
        if run and arm:
            result = repo / "results" / "stage2_RQ-VAE" / "_runs" / run / arm / "result"
            sid, ckpt = result / "item_sids.json", result / "rqvae_best.pth"
            if not sid.is_file() or not ckpt.is_file():
                row["missing"].append("stage2-artifacts")
        if gen and arm:
            final = repo / "results" / "stage3_T5Train" / arm / "logs" / gen / "test_final.json"
            trace = final.parent / "decode_trace.npz"
            preds = final.parent / "predictions"
            if not final.is_file():
                row["missing"].append("test_final")
            if not trace.is_file():
                row["missing"].append("decode-trace")
            if not preds.is_dir():
                row["missing"].append("predictions")
            payload = _load(final) or {}
            raw = payload.get("test_recall@10")
            row["raw_r10"] = raw
            if raw is None or not isinstance(raw, (int, float)) or not math.isfinite(float(raw)):
                row["conflicts"].append("raw-recall-not-finite")
            elif float(raw) <= BASELINE_R10:
                row["conflicts"].append("recall-below-baseline")
        # The independent receipt validates content and same-run binding.
        receipt_path = repo / "results" / "research" / "issue354" / "verified" / f"{arm}.json"
        receipt = _load(receipt_path)
        if not receipt or receipt.get("verified") is not True:
            row["missing"].append("verified-receipt")
        else:
            checks = receipt.get("checks") or {}
            if not all(bool(v) for v in checks.values()):
                row["conflicts"].append("receipt-checks")
            if receipt.get("stage2_run") != run or receipt.get("stage3_generation") != gen:
                row["conflicts"].append("receipt-run-mismatch")
            if run and arm:
                sid = repo / "results" / "stage2_RQ-VAE" / "_runs" / run / arm / "result" / "item_sids.json"
                ckpt = sid.parent / "rqvae_best.pth"
                if sid.is_file() and receipt.get("sid_sha256") != sha256(sid):
                    row["conflicts"].append("sid-hash-mismatch")
                if ckpt.is_file() and receipt.get("checkpoint_sha256") != sha256(ckpt):
                    row["conflicts"].append("checkpoint-hash-mismatch")
            if not checks.get("sid_collision_below_gate", False):
                row["conflicts"].append("admission-not-allowed")
        # Mechanism verification receipt (the tests actually passed for the registered arm).
        mech = _load(repo / "results" / "research" / "issue354" / "mechanism" / f"{arm}.json")
        if not mech or mech.get("verified") is not True:
            row["missing"].append("mechanism-receipt")
        elif group["mis"]:
            row["conflicts"].append("mechanism-adaptation")
        # R2 binding.
        if entry.get("r2"):
            if r2_by_arm.get(arm) != entry["r2"]:
                row["conflicts"].append("r2-entry-mismatch")
        if group["mis"]:
            row["conflicts"].append("mechanism-adaptation")
        refusal_path = repo / "results" / "research" / "issue354" / "refusals" / f"{arm}.json"
        refusal = _load(refusal_path)
        refused = False
        if refusal and refusal.get("admission", {}).get("allow") is False:
            artifact_dir = refusal.get("artifact_dir")
            if artifact_dir:
                sid_candidates = [repo / artifact_dir / "item_sids.json"]
            else:
                sid_candidates = [
                    repo / "results" / "stage2_RQ-VAE" / "_runs" / str(run or "") / arm / "result" / "item_sids.json",
                ]
            sid_path = next((p for p in sid_candidates if p.is_file()), None)
            actual_sid = sha256(sid_path) if sid_path is not None else None
            if refusal.get("arm") != arm:
                row["conflicts"].append("refusal-arm-mismatch")
            elif refusal.get("run") != run:
                row["conflicts"].append("refusal-run-mismatch")
            elif actual_sid is None or refusal.get("sid_sha256") is None:
                row["conflicts"].append("refusal-unverifiable")
            elif refusal.get("sid_sha256") != actual_sid:
                row["conflicts"].append("refusal-sid-mismatch")
            else:
                refused = True
                row["refusal"] = {"arm": arm, "run": refusal.get("run"),
                                  "sid_sha256": refusal.get("sid_sha256")}
        if row["conflicts"]:
            row["status"] = "fail"
            row["reason"] = ",".join(sorted(set(row["conflicts"])))
        elif refused:
            row["status"] = "refused"
            row["verified"] = False
            row["reason"] = "stage2-refused: " + str(refusal["admission"].get("reason"))[:120]
        elif row["missing"]:
            row["status"] = "pending"
            row["reason"] = "missing: " + ",".join(sorted(set(row["missing"])))
        else:
            row["verified"] = True
            row["status"] = "success"
            row["reason"] = "verified same-run receipt"
        rows.append(row)
    success = sum(1 for r in rows if r["status"] == "success")
    verified = sum(1 for r in rows if r["verified"])
    closeable = success == len(rows) and verified == len(rows)
    return {"groups": rows, "success": success, "verified": verified,
            "total": len(rows), "closeable": closeable,
            "verdict": "completed" if closeable else "in_progress"}


def main() -> None:
    repo = Path(__file__).resolve().parents[3]
    result = evaluate(repo)
    (repo / "results" / "research" / "issue354" / "TEN_GROUP_STATUS.json").write_text(
        json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
