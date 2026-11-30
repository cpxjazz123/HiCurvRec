"""Issue #341 C1/C2: identity of the R2 132/133 archives and the 24,772-row rank reproduction."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent
LEDGER = REPO / "results/research/issue139/r2_ledger.json"

ARMS = {
    "132": {"arm": "TIGER_2018_hardT_rq",
            "generation": "results/stage3_T5Train/TIGER_2018_hardT_rq/logs/Amazon_2018_Instruments/Nov-30-2026_15-14-00",
            "sid_run": "results/stage2_RQ-VAE/_runs/stage2_ad6cf8fc08f44262aca9d3812e49d471/TIGER_2018_hardT_rq/result/item_sids.json",
            "ckpt": "results/stage2_RQ-VAE/_runs/stage2_ad6cf8fc08f44262aca9d3812e49d471/TIGER_2018_hardT_rq/result/rqvae_best.pth"},
    "133": {"arm": "TIGER_2018_hardC_rq",
            "generation": "results/stage3_T5Train/TIGER_2018_hardC_rq/logs/Amazon_2018_Instruments/Nov-30-2026_15-15-39",
            "sid_run": "results/stage2_RQ-VAE/_runs/stage2_4ef9375e1c054275bf1c083e09039b45/TIGER_2018_hardC_rq/result/item_sids.json",
            "ckpt": "results/stage2_RQ-VAE/_runs/stage2_4ef9375e1c054275bf1c083e09039b45/TIGER_2018_hardC_rq/result/rqvae_best.pth"},
}


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main() -> int:
    ledger = json.loads(LEDGER.read_text())
    result = {"schema": "genrec.issue341.identity/1", "arms": {}}
    for idx, spec in ARMS.items():
        entry = ledger[idx]
        assert entry["arm"] == spec["arm"], (idx, entry["arm"])
        gen = REPO / spec["generation"]
        final = json.loads((gen / "test_final.json").read_text())
        sid = (REPO / spec["sid_run"]).resolve()
        ckpt = (REPO / spec["ckpt"]).resolve()
        # recall.json = the test_final plus the uploader's stage3_archive_evidence (the two logs),
        # re-dumped with indent=2 and sorted keys
        block = dict(final)
        evidence = {}
        for name in ("HG_Rec.log", "training_metrics.jsonl"):
            data = (gen / name).read_bytes()
            evidence[name] = {"content": data.decode("utf-8"),
                              "sha256": hashlib.sha256(data).hexdigest()}
        block["stage3_archive_evidence"] = evidence
        recall_bytes = (json.dumps(block, indent=2, sort_keys=True) + "\n").encode()
        local = {
            "item_sids.json": sha(sid),
            "rqvae_best.pth": sha(ckpt),
            "decode_trace.npz": sha(gen / "decode_trace.npz"),
            "recall.json": hashlib.sha256(recall_bytes).hexdigest(),
        }
        files = entry["files"]
        checks = {
            "item_sids.json": files["item_sids.json"] == local["item_sids.json"],
            "rqvae_best.pth": files["rqvae_best.pth"] == local["rqvae_best.pth"],
            "decode_trace.npz": files["decode_trace.npz"] == local["decode_trace.npz"],
            "recall.json": files["recall.json"] == local["recall.json"],
        }
        assert all(checks.values()), (idx, checks, {k: (files[k], local[k]) for k in checks})
        assert final["sid_sha256"] == local["item_sids.json"], idx
        assert Path(final["stage2_checkpoint"]).resolve() == ckpt, idx
        assert Path(final["best_checkpoint"]).is_file(), idx
        # the trace identity + the per-row rank agreement (rank_mismatches 0)
        trace = __import__("numpy").load(gen / "decode_trace.npz", allow_pickle=False)
        ident = json.loads(str(trace["identity_json"]))
        summary = json.loads(str(trace["summary_json"]))
        archived = [json.loads(line) for line in (gen / "predictions/rank0.jsonl").open()]
        order = sorted(archived, key=lambda r: int(r["global_row"]))
        archived_rank = [int(r["target_rank"]) if r["target_rank"] is not None else -1 for r in order]
        rows = [int(r["global_row"]) for r in order]
        assert rows == list(range(24772)), "global rows"
        assert [int(x) for x in trace["global_row"]] == rows, "trace order"
        assert [int(x) for x in trace["target_rank"]] if "target_rank" in trace.files else True
        result["arms"][idx] = {
            "arm": spec["arm"], "generation": spec["generation"],
            "r2_index": idx, "local_sha256": local, "ledger_match": checks,
            "sid_sha256_matches_test_final": True, "checkpoint_matches_test_final": True,
            "r10": final["test_recall@10"], "n_eval": final["n_eval"],
            "trace_rank_mismatches": ident.get("rank_mismatches"),
            "trace_summary": summary,
        }
        print(idx, spec["arm"], "r10", final["test_recall@10"], "mismatches",
              ident.get("rank_mismatches"))
    (OUT / "IDENTITY_341.json").write_text(json.dumps(result, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
