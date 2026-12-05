#!/usr/bin/env python3
"""Issue #695: test-only evaluation with the 9956a50d Stage3 snapshot.

Loads the already-trained Dec-06-2026_06-58-13 checkpoint and the aligned
Stage2 SID.  No training, no checkpoint update, no optimizer step.  The
snapshot trainer and its sid_beam_search are imported from the materialised
9956a50d tree, and their hashes are verified before use.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import logging
import os
import subprocess
import sys
import tarfile
import time
from pathlib import Path

import torch

REPO = Path(__file__).resolve().parents[3]
ARM = "TIGER_2018_quasid2_rq"
SNAP = REPO / "results/research/issue695/snapshot/stage3_T5Train"
TRAINER = SNAP / "train_HG-Rec.py"
BEAM = SNAP / "sid_beam_search.py"
FROZEN_TRAINER_SHA = "a0780aa6892b694538de2265172e0691fe48cb425c2f2757d4d21c1b1f9ecd96"
FROZEN_BEAM_SHA = "22632b0cf42d4cd4c43ca089ab4b5a77e5472aaf00c308d4e87c8449106a8df6"
SNAPSHOT_COMMIT = "9956a50d6d8dc8f9af4ec979250c6e892f02f33e"
SOURCE_GENERATION = "Dec-06-2026_06-58-13"


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _ensure_snapshot() -> None:
    """Materialise the exact 9956a50d Stage3 tree from git when absent."""
    if TRAINER.is_file():
        return
    SNAP.parent.mkdir(parents=True, exist_ok=True)
    archive = subprocess.check_output(
        ["git", "-C", str(REPO), "archive", SNAPSHOT_COMMIT, "stage3_T5Train"])
    with tarfile.open(fileobj=io.BytesIO(archive)) as tar:
        tar.extractall(SNAP.parent)
    results_link = SNAP.parent / "results"
    if not results_link.exists():
        results_link.symlink_to(REPO / "results")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sid", required=True)
    ap.add_argument("--checkpoint", required=True)
    args = ap.parse_args()
    _ensure_snapshot()
    sid = Path(args.sid).resolve()
    checkpoint = Path(args.checkpoint).resolve()
    if _sha(TRAINER) != FROZEN_TRAINER_SHA:
        raise SystemExit("trainer hash mismatch: " + _sha(TRAINER))
    if _sha(BEAM) != FROZEN_BEAM_SHA:
        raise SystemExit("beam hash mismatch: " + _sha(BEAM))
    if _sha(sid) != "b710becdd84b49430e21eb2f468ac58c13f38d58ac81f89bf0a7e9560afe2fe3":
        raise SystemExit("SID hash mismatch: " + _sha(sid))
    if _sha(checkpoint) != "9b2efcbd8236ea09aa8b82d99ff38e9a68a46c396b0762a705943083f9dc73a2":
        raise SystemExit("checkpoint hash mismatch: " + _sha(checkpoint))

    if str(SNAP) not in sys.path:
        sys.path.insert(0, str(SNAP))
    import importlib.util
    spec = importlib.util.spec_from_file_location("snapshot_stage3_trainer", str(TRAINER))
    if spec is None or spec.loader is None:
        raise SystemExit("cannot load the snapshot trainer")
    trainer = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(trainer)
    trainer.CODE_PATH = str(sid)
    trainer.RQVAE_VARIANT = ARM
    trainer.LOG_PATH = str(REPO / "results/stage3_T5Train" / ARM / "logs") + os.sep
    trainer.SAVE_PATH = str(REPO / "results/stage3_T5Train" / ARM / "ckpt") + os.sep
    trainer.PER_USER_DUMP = True

    config = {
        "batch_size": 4096,
        "infer_size": 512,
        "num_epochs": 150,
        "eval_interval": trainer.EVAL_INTERVAL,
        "eval_start_epoch": trainer.EVAL_START_EPOCH,
        "early_eval_epochs": trainer.EARLY_EVAL_EPOCHS,
        "fast": True,
        "bf16": True,
        "use_lr_scheduler": trainer.USE_LR_SCHEDULER,
        "lr_warmup_pct": trainer.LR_WARMUP_PCT,
        "lr_min_factor": trainer.LR_MIN_FACTOR,
        "compile": False,
        "compile_mode": trainer.COMPILE_MODE,
        "num_layers": trainer.NUM_LAYERS,
        "num_decoder_layers": trainer.NUM_DECODER_LAYERS,
        "d_model": trainer.D_MODEL,
        "d_ff": trainer.D_FF,
        "num_heads": trainer.NUM_HEADS,
        "d_kv": trainer.D_KV,
        "dropout_rate": trainer.DROPOUT_RATE,
        "activation_function": trainer.ACTIVATION_FUNCTION,
        "feed_forward_proj": trainer.FEED_FORWARD_PROJ,
        "device": "cuda:0",
        "lr": trainer.LR,
        "weight_decay": trainer.WEIGHT_DECAY,
        "vocab_size": trainer.VOCAB_SIZE,
        "eos_token_id": trainer.EOS_TOKEN_ID,
        "pad_token_id": trainer.PAD_TOKEN_ID,
        "n_user_tokens": trainer.N_USER_TOKENS,
        "max_len": trainer.MAX_LEN,
        "dataset_name": trainer.DATASET_NAME,
        "dataset_path": str(REPO / "results/stage0_build_parquet_2018"),
        "codebook_size": [256, 256, 256, 1],
        "code_path": str(sid),
        "train_file": "train.parquet",
        "valid_file": "valid.parquet",
        "test_file": "test.parquet",
        "log_path": str(REPO / "results/stage3_T5Train" / ARM / "logs") + os.sep,
        "save_path": str(REPO / "results/stage3_T5Train" / ARM / "ckpt") + os.sep,
        "seed": 42,
        "topk_list": [5, 10],
        "beam_size": 20,
        "no_eval": True,
        "skip_test": False,
        "screen_baseline_log": "",
        "screen_start_epoch": trainer.SCREEN_START_EPOCH,
        "screen_window": trainer.SCREEN_WINDOW,
        "screen_min_ndcg_gain": trainer.SCREEN_MIN_NDCG_GAIN,
        "screen_min_recall_gain": trainer.SCREEN_MIN_RECALL_GAIN,
        "num_workers": 4,
        "prefetch_factor": 8,
        "exclude_history": True,
        "no_exclude_history": False,
        "pin_memory": True,
        "no_pin_memory": False,
    }
    torch.use_deterministic_algorithms(False)
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark = True
    trainer.set_seed(config["seed"])
    device = torch.device("cuda:0")

    dataset_dir = Path(config["dataset_path"])
    code_file = trainer._resolve_code_file(dataset_dir, config["code_path"])
    input_provenance = trainer._stage2_input_provenance(code_file)
    trainer_sha = trainer._sha256_file(Path(trainer.__file__).resolve())
    train_dataset = trainer._build_dataset(config, config["train_file"], "train", code_file)
    test_dataset = trainer._build_dataset(config, config["test_file"], "evaluation", code_file)
    if _sha(code_file) != input_provenance["sid_sha256"]:
        raise SystemExit("SID changed while building the test dataset")
    config["vocab_size"] = train_dataset.vocab_size
    config["eos_token_id"] = train_dataset.eos_token
    config["pad_token_id"] = 0
    config["sid_length"] = train_dataset.n_digit
    config["max_token_seq_len"] = train_dataset.max_token_seq_len
    config["decoder_start_token_id"] = config["pad_token_id"]
    config["exclude_history"] = True
    config["pin_memory"] = True

    cur_time = trainer.get_local_time()
    log_path = Path(config["log_path"]) / config["dataset_name"] / cur_time
    pred_dir = log_path / "predictions"
    pred_dir.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        filename=str(log_path / "HG_Rec.log"),
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(message)s",
    )
    logging.info("test-only snapshot evaluation: %s", config)
    print(f"[test-only] generation={cur_time} snapshot={SNAPSHOT_COMMIT}", flush=True)

    model = trainer.HG_Rec(config).to(device)
    state = torch.load(checkpoint, map_location=device)
    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]
    model.load_state_dict(state)
    model.eval()

    collator = trainer.make_sample_collator(test_dataset, include_eval_metadata=True)
    loader = trainer.GenRecDataLoader(
        test_dataset,
        batch_size=config["infer_size"],
        shuffle=False,
        sampler=None,
        sample_collator=collator,
        max_token_seq_len=test_dataset.max_token_seq_len,
        include_seen=True,
        **trainer._loader_options(config),
    )
    pred_path = pred_dir / "rank0.jsonl"
    started = time.time()
    evaluation = trainer.evaluate(
        model,
        loader,
        test_dataset,
        config["topk_list"],
        config["beam_size"],
        device,
        exclude_history=True,
        use_bf16=True,
        sid_dump_path=str(pred_path),
        sid_dump_rank=0,
        sid_dump_world=1,
    )
    elapsed = round(time.time() - started, 3)
    recalls, ndcgs, n_eval, per_user = evaluation
    recalls, ndcgs, n_eval = trainer.reduce_metric_sums([(recalls, ndcgs, n_eval)])
    test_result = {
        "best_checkpoint": str(checkpoint),
        "predictions": str(pred_path),
        "n_eval": int(n_eval),
        **{f"test_{key}": value for key, value in recalls.items()},
        **{f"test_{key}": value for key, value in ndcgs.items()},
        **input_provenance,
        "stage3_run_id": str(log_path.resolve()),
        "stage3_input_config": config,
        "stage3_world_size": 1,
        "stage3_completed_epochs": 150,
        "stage3_trainer_sha256": trainer_sha,
        "stage3_beam_search_sha256": _sha(BEAM),
        "stage3_snapshot_commit": SNAPSHOT_COMMIT,
        "source_generation": SOURCE_GENERATION,
        "evaluation_only": True,
        "evaluation_elapsed_s": elapsed,
        "checkpoint_sha256": _sha(checkpoint),
        "sid_sha256": _sha(code_file),
        "per_user_rows": len(per_user) if per_user is not None else 0,
    }
    (log_path / "test_final.json").write_text(
        json.dumps(test_result, indent=2), encoding="utf-8")
    with (log_path / "test_eval_metrics.jsonl").open("w", encoding="utf-8") as handle:
        handle.write(json.dumps({"event": "test", **test_result}) + "\n")
    print(json.dumps({k: test_result[k] for k in (
        "n_eval", "test_recall@5", "test_recall@10",
        "test_ndcg@5", "test_ndcg@10", "stage3_run_id",
        "checkpoint_sha256", "sid_sha256")}, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
