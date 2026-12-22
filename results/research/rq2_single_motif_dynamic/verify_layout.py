#!/usr/bin/env python3
"""Issue 1208: verify native dynamic token layout and legality for three single-motif arms."""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "stage3_T5Train") not in sys.path:
    sys.path.insert(0, str(ROOT / "stage3_T5Train"))

from data.dataset import item2code  # noqa: E402

HERE = Path(__file__).resolve().parent
SPLITS = {
    "train": ROOT / "results/stage0_build_parquet_2018/train.parquet",
    "valid": ROOT / "results/stage0_build_parquet_2018/valid.parquet",
    "test": ROOT / "results/stage0_build_parquet_2018/test.parquet",
}
ARMS = {
    "p4": {
        "arm": "TIGER_2018_motifgraphsid_G_p4_rq",
        "group": "p4",
        "metrics": "results/stage2_RQ-VAE/TIGER_2018_motifgraphsid_G_p4_rq/stage2_metrics/9824d5f9a64a2c7ba4b2b8fe069f26d8874cdcd9f93c3f27686865e9805f39a7.json",
        "fixed_vocab": 791,
        "fixed_eos": 790,
    },
    "k13": {
        "arm": "TIGER_2018_motifgraphsid_G_k13_rq",
        "group": "k13",
        "metrics": "results/stage2_RQ-VAE/TIGER_2018_motifgraphsid_G_k13_rq/stage2_metrics/a7d464cf9354cc1eef6059573a1a5f449256e7488bcdea2cfaedd51773b3ec63.json",
        "fixed_vocab": 791,
        "fixed_eos": 790,
    },
    "c4": {
        "arm": "TIGER_2018_motifgraphsid_G_c4_rq",
        "group": "c4",
        "metrics": "results/stage2_RQ-VAE/TIGER_2018_motifgraphsid_G_c4_rq/stage2_metrics/5676c2bb91c6bab2bb8bb6135754502367fef6324cd82991b6acfbc405ca0b6c.json",
        "fixed_vocab": 791,
        "fixed_eos": 790,
    },
}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    historical = json.loads((ROOT / "results/research/rq2_continuous/official_results.json").read_text())
    hist_groups = historical["groups"]
    split_item_ids = {}
    split_columns = {}
    for split, path in SPLITS.items():
        frame = pd.read_parquet(path)
        cols = ["history", "target"]
        if "seen_history" in frame.columns:
            cols.append("seen_history")
        ids = set()
        for col in cols:
            for value in frame[col]:
                if col == "target":
                    ids.add(int(value))
                else:
                    ids.update(int(x) for x in value)
        split_item_ids[split] = ids
        split_columns[split] = cols

    result = {}
    for name, cfg in ARMS.items():
        metrics = json.loads((ROOT / cfg["metrics"]).read_text())
        sid_path = Path(metrics["sid_path"])
        if not sid_path.is_file():
            raise FileNotFoundError(sid_path)
        sid_sha = sha256(sid_path)
        if sid_sha != metrics["sid_sha256"]:
            raise RuntimeError(f"{name}: SID hash disagrees with Stage2 metrics")
        hist = hist_groups[cfg["group"]]["formal"]
        if sid_sha != hist["sid_sha256"]:
            raise RuntimeError(f"{name}: SID hash disagrees with historical fixed-vocab result")
        payload = json.loads(sid_path.read_text(encoding="utf-8"))
        rows = [payload[str(i)] for i in range(len(payload))]
        raw = pd.DataFrame(rows, dtype="int64")
        raw_max_by_col = raw.max(axis=0).astype(int).tolist()
        item_to_code, code_to_item, max_sid_token, n_digit = item2code(sid_path, [256, 256, 256, 1])
        if len(item_to_code) != len(payload) or len(code_to_item) != len(payload):
            raise RuntimeError(f"{name}: SID codec size mismatch")
        if max_sid_token != int(max(max(row) for row in rows) + 1):
            raise RuntimeError(f"{name}: max_sid_token is not max(raw)+1")
        semantic = int(max_sid_token)
        base_user = semantic + 1
        user_max = base_user
        eos = base_user + 1
        vocab = eos + 1
        if not (0 < semantic < base_user <= user_max < eos < vocab):
            raise RuntimeError(f"{name}: token namespace conflict")
        if semantic != hist.get("token_layout", {}).get("semantic_vocab_size", semantic):
            if "semantic_vocab_size" in hist.get("token_layout", {}):
                raise RuntimeError(f"{name}: semantic vocab disagrees with historical layout")
        # Raw SID tokens are shifted by +1; all must fall inside semantic namespace.
        semantic_tokens = [t for row in item_to_code.values() for t in row]
        if min(semantic_tokens) < 1 or max(semantic_tokens) > semantic:
            raise RuntimeError(f"{name}: semantic token outside namespace")
        split_summary = {}
        for split, ids in split_item_ids.items():
            missing = sorted(i for i in ids if i not in item_to_code)
            if missing:
                raise RuntimeError(f"{name}/{split}: missing item ids {missing[:5]}")
            max_token = max(
                max(item_to_code[i]) for i in ids
            ) if ids else 0
            if max_token > semantic:
                raise RuntimeError(f"{name}/{split}: token exceeds semantic vocab")
            split_summary[split] = {
                "n_unique_item_ids": len(ids),
                "max_item_token": int(max_token),
                "all_items_in_sid": True,
                "columns_checked": split_columns[split],
            }
        result[name] = {
            "arm": cfg["arm"],
            "group": cfg["group"],
            "stage2_run_id": metrics["run_id"],
            "sid_path": str(sid_path),
            "sid_sha256": sid_sha,
            "sid_matches_historical_fixed": True,
            "stage3_checkpoint_sha256": hist["stage3_checkpoint_sha256"],
            "raw_sid_max_by_col": raw_max_by_col,
            "max_raw_token": int(max(max(row) for row in rows)),
            "n_digit": int(n_digit),
            "n_items": int(len(rows)),
            "max_sid_token": semantic,
            "token_layout": {
                "fixed_vocab_size": cfg["fixed_vocab"],
                "fixed_eos_token_id": cfg["fixed_eos"],
                "n_user_tokens": 1,
                "semantic_vocab_size": semantic,
                "base_user_token": base_user,
                "user_token_max": user_max,
                "eos_token_id": eos,
                "vocab_size": vocab,
                "pad_token_id": 0,
                "dynamic_equals_fixed": bool(vocab == cfg["fixed_vocab"] and eos == cfg["fixed_eos"]),
            },
            "split_checks": split_summary,
        }
        print(name, result[name]["token_layout"], "split_ok", list(split_summary))
    out = HERE / "layout_verification.json"
    out.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
