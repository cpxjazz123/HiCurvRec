import hashlib, json, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[3]
TREE = ROOT / "stage2_RQ-VAE/TIGER_2018_graphrecip_v40_l1cap_rq"
sys.path.insert(0, str(TREE)); sys.path.insert(0, str(Path(__file__).resolve().parent))
import l1_guard_capacity as G
import stage2_layers as S


def test_v40_metrics_payload_carries_512_and_guard_accepts():
    tokens = np.asarray([[i % 500, i % 7, i % 3] for i in range(1000)], dtype=np.int64)
    record = S.build_record(tokens, {"arm": "v40"}, "/tmp/x.json", "0" * 64, 512, "stage2_x")
    assert record["l1_codebook_size"] == 512
    assert record["l1_unique"] == 500
    assert record["l1_collision"] == 0.5
    verdict = G.classify(record)
    assert verdict["k"] == 512 and verdict["n"] == 1000
    assert verdict["l1_collision"] == 0.5
    assert verdict["l1_collapse"] is False


def test_guard_rejects_missing_size_when_unique_exceeds_256():
    try:
        G.classify({"l1_collision": 0.5, "l1_unique": 300, "items": 1000})
    except ValueError as exc:
        assert "outside [0, k]" in str(exc)
    else:
        raise AssertionError("missing l1_codebook_size must fail closed for unique>256")
