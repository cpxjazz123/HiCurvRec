import sys
from pathlib import Path
REPO = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(REPO / "stage3_T5Train"))
from trace_identity import trace_identity, validate_frozen_batch, trace_manifest


def test_rank1_identity_uses_shared_generation_and_per_rank_batch(tmp_path):
    config = {"log_path": str(tmp_path), "dataset_name": "Amazon_2018_Instruments",
              "batch_size": 1024, "num_epochs": 150, "seed": 42, "beam_size": 20}
    ident = trace_identity(config, 1, 4, "Dec-02-2026_00-00-00",
                               "ckpt", "sid", "shard", 1)
    assert ident["run_id"] == str((Path(tmp_path) / "Amazon_2018_Instruments" /
                                   "Dec-02-2026_00-00-00").resolve())
    assert ident["batch_size_per_rank"] == 1024
    assert ident["global_batch_size"] == 4096
    assert ident["world_size"] == 4 and ident["gradient_accumulation"] == 1


def test_manifest_uses_same_batch_semantics_and_rejects_bad_config(tmp_path):
    config = {"log_path": str(tmp_path), "dataset_name": "Amazon_2018_Instruments",
              "batch_size": 1024, "num_epochs": 150, "seed": 42, "beam_size": 20,
              "gradient_accumulation_steps": 1}
    manifest = trace_manifest(config, 4, tmp_path / "gen", "sid", "ckpt",
                              {f"rank{i}.npz": str(i) for i in range(4)})
    assert manifest["batch_size_per_rank"] == 1024
    assert manifest["global_batch_size"] == 4096
    validate_frozen_batch(config, 4)
    bad = dict(config, batch_size=4096)
    try:
        validate_frozen_batch(bad, 4)
    except ValueError:
        pass
    else:
        raise AssertionError("bad four-rank batch was accepted")


def test_trainer_wiring_references_production_helpers():
    text = (REPO / "stage3_T5Train" / "train_HG-Rec.py").read_text()
    assert "from trace_identity import trace_identity, validate_frozen_batch, trace_manifest" in text
    assert "BATCH_SIZE       = 1024" in text
    assert "RECORD_DECODE_TRACE = True" in text
    assert "resolve_test_checkpoint" in text
    assert "merge_existing_trace.py" in text
    assert "_identity = trace_identity(" in text
    assert "_manifest = trace_manifest(" in text


def test_barrier_precedes_test_checkpoint_load_and_sha_is_recorded():
    text = (REPO / "stage3_T5Train" / "train_HG-Rec.py").read_text()
    raw_model = text.index("raw_model = model.module if hasattr(model, \"module\") else model",
                           text.index("test_dataset = _build_dataset"))
    barrier = text.index("dist.barrier()", raw_model)
    load = text.index("raw_model.load_state_dict", barrier)
    assert barrier < load, "ranks must wait for rank 0's best-checkpoint write"
    assert '"stage3_checkpoint_sha256": _checkpoint_sha256' in text
