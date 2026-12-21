#!/usr/bin/env python3
"""Record one Stage4 T5 test_final into the stable result JSON schema."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]


def _sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--arm", required=True)
    parser.add_argument("--label", required=True)
    parser.add_argument("--test-final", required=True)
    parser.add_argument("--sid-sha256", required=True)
    parser.add_argument("--stage2-run-id", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--unified-vocab", action="store_true")
    args = parser.parse_args()
    test_final = Path(args.test_final)
    if not test_final.is_absolute():
        test_final = REPO / test_final
    payload = json.loads(test_final.read_text(encoding="utf-8"))
    config = payload.get("stage3_input_config") or {}
    layer_hits = payload.get("layer_hits") or {}
    result = {
        "schema": "genrec.motifgraphsid.stage4_result/1",
        "arm": args.arm,
        "label": args.label,
        "variant": args.arm,
        "test_final_path": str(test_final.relative_to(REPO))
        if test_final.is_relative_to(REPO) else str(test_final),
        "test_final_sha256": _sha256(test_final),
        "n_eval": int(payload.get("n_eval")),
        "metrics": {
            key: float(payload[key])
            for key in (
                "test_recall@5",
                "test_recall@10",
                "test_ndcg@5",
                "test_ndcg@10",
            )
        },
        "layer_hits": layer_hits,
        "sid_sha256": str(payload.get("sid_sha256") or args.sid_sha256),
        "stage2_run_id": args.stage2_run_id,
        "stage3_checkpoint_sha256": payload.get("stage3_checkpoint_sha256"),
        "stage3_input_config": {
            key: config.get(key)
            for key in (
                "vocab_size",
                "eos_token_id",
                "pad_token_id",
                "num_epochs",
                "beam_size",
                "seed",
                "deterministic",
            )
        },
        "stage3_input_config_full": config,
        "stage3_trainer_sha256": payload.get("stage3_trainer_sha256"),
        "stage3_world_size": payload.get("stage3_world_size"),
        "stage3_count_only": payload.get("stage3_count_only"),
        "archive_binding_sha256": payload.get("archive_binding_sha256"),
    }
    if args.unified_vocab:
        result["unified_vocab_layout"] = {
            "semantic_vocab_size": 786,
            "base_user_token": 787,
            "eos_token_id": 788,
            "vocab_size": 789,
        }
    out = Path(args.out)
    if not out.is_absolute():
        out = REPO / out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps(result, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
