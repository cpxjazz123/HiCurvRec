import sys
from pathlib import Path
REPO = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(REPO / "stage3_T5Train"))
from trace_identity import trace_identity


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
