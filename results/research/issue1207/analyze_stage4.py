#!/usr/bin/env python3
"""Issue 1207: collect G_direct_uniform Stage4 results and dynamic-vocab controls."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
import sys

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

HERE = Path(__file__).resolve().parent
ARM = "TIGER_2018_motifgraphsid_G_direct_uniform_rq"
CONTROLS = {
    "G_uniform": {
        "arm": "TIGER_2018_motifgraphsid_G_uniform_rq",
        "sid_prefix": "7a67459e",
        "vocab_size": 791,
        "eos_token_id": 790,
    },
    "G_full": {
        "arm": "TIGER_2018_motifgraphsid_G_full_rq",
        "sid_prefix": "0ffca231",
        "vocab_size": 790,
        "eos_token_id": 789,
    },
    "G": {
        "arm": "TIGER_2018_motifgraphsid_G_continuous_rq",
        "sid_prefix": "f76f28a1",
        "vocab_size": 784,
        "eos_token_id": 783,
    },
    "G9": {
        "arm": "TIGER_2018_motifgraphsid_G9_attention_kl_anchor_rq",
        "sid_prefix": "72e633b5",
        "vocab_size": 789,
        "eos_token_id": 788,
    },
}
METRIC_KEYS = (
    "test_recall@5",
    "test_recall@10",
    "test_ndcg@5",
    "test_ndcg@10",
    "n_eval",
    "layer_hits",
    "stage3_checkpoint_sha256",
)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def find_test_final(arm: str, *, sid_prefix: str | None = None, vocab_size: int | None = None, eos_token_id: int | None = None) -> tuple[Path, dict]:
    candidates = []
    root = ROOT / "results/stage3_T5Train" / arm / "logs/Amazon_2018_Instruments"
    for path in root.glob("*/test_final.json"):
        data = json.loads(path.read_text(encoding="utf-8"))
        cfg = data.get("stage3_input_config") or {}
        sid = str(data.get("sid_sha256") or "")
        if sid_prefix and not sid.startswith(sid_prefix):
            continue
        if vocab_size is not None and int(cfg.get("vocab_size", -1)) != int(vocab_size):
            continue
        if eos_token_id is not None and int(cfg.get("eos_token_id", -1)) != int(eos_token_id):
            continue
        candidates.append((path.stat().st_mtime, path, data))
    if not candidates:
        raise FileNotFoundError(
            f"test_final missing for {arm} filters sid={sid_prefix} vocab={vocab_size} eos={eos_token_id}"
        )
    _, path, data = sorted(candidates, key=lambda item: item[0])[-1]
    return path, data


def pack_arm(arm: str, path: Path, data: dict) -> dict:
    cfg = data.get("stage3_input_config") or {}
    return {
        "arm": arm,
        "test_final": str(path.relative_to(ROOT)),
        "test_final_sha256": sha256(path),
        "metrics": {key: data.get(key) for key in METRIC_KEYS if key in data},
        "layout": {
            "vocab_size": cfg.get("vocab_size"),
            "eos_token_id": cfg.get("eos_token_id"),
        },
        "sid_sha256": data.get("sid_sha256"),
        "count_only": bool(data.get("stage3_count_only")),
        "checkpoint_sha256": data.get("stage3_checkpoint_sha256"),
    }


def main() -> None:
    direct_path, direct_tf = find_test_final(ARM)
    direct = pack_arm(ARM, direct_path, direct_tf)
    controls = {}
    for name, spec in CONTROLS.items():
        path, data = find_test_final(
            spec["arm"],
            sid_prefix=spec["sid_prefix"],
            vocab_size=spec["vocab_size"],
            eos_token_id=spec["eos_token_id"],
        )
        controls[name] = pack_arm(spec["arm"], path, data)
    deltas = {}
    for name, control in controls.items():
        deltas[f"G_direct_uniform_minus_{name}"] = {
            key: 100.0 * (float(direct["metrics"][key]) - float(control["metrics"][key]))
            for key in ("test_recall@5", "test_recall@10", "test_ndcg@5", "test_ndcg@10")
        }
    per_sample = {
        "available": False,
        "reason": "Stage4 MCP enforces GENREC_COUNT_ONLY=1; test_final has no predictions/rank0.jsonl or trace artifacts, so candidate per-sample test Top-10 hit vectors are not emitted by policy.",
        "controls_per_sample": {
            name: f"results/research/rq2_continuous_fusion/per_sample/{name}_top10_hits.npz"
            for name in ("G_full", "G_uniform", "G")
        },
        "paired_test_deltas": "NOT_AVAILABLE for candidate vs controls (candidate per-sample vector missing); aggregate test delta reported above; validation per-event paired McNemar/bootstrap reported via Stage5 collect.",
    }
    stage5 = None
    stage5_file = HERE / "stage5_collect.json"
    if stage5_file.is_file():
        stage5 = json.loads(stage5_file.read_text(encoding="utf-8"))
    result = {
        "schema": "genrec.issue1207.stage4/1",
        "issue": 1207,
        "candidate": direct,
        "controls": controls,
        "aggregate_deltas_pp": deltas,
        "per_sample": per_sample,
        "stage5_collect": stage5,
    }
    out = HERE / "stage4_results.json"
    out.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({
        "candidate": {
            "r5": direct["metrics"]["test_recall@5"],
            "r10": direct["metrics"]["test_recall@10"],
            "ndcg5": direct["metrics"]["test_ndcg@5"],
            "ndcg10": direct["metrics"]["test_ndcg@10"],
            "layout": direct["layout"],
            "layer_hits": direct["metrics"].get("layer_hits"),
        },
        "deltas_pp": deltas,
    }, indent=2))


if __name__ == "__main__":
    main()
