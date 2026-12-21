from __future__ import annotations

import math

import numpy as np

from tools.research import continuous_relation_supervision as C


def test_base2_js_similarity_matches_hand_definition_and_bounds() -> None:
    probabilities = np.asarray(
        [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.5, 0.5, 0.0, 0.0],
            [0.5, 0.5, 0.0, 0.0],
        ],
        dtype=np.float32,
    )
    similarity = C.continuous_similarity_from_probabilities(probabilities)
    assert similarity.shape == (4, 4)
    assert similarity.dtype == np.float32
    assert np.allclose(np.diag(similarity), 1.0, atol=1e-6, rtol=0.0)
    assert np.array_equal(similarity, similarity.T)
    assert float(similarity.min()) >= 0.0
    assert float(similarity.max()) <= 1.0
    assert float(similarity[0, 1]) == 0.0
    assert float(similarity[2, 3]) == 1.0
    # Direct JS_2(P_0, P_2): 0.5*KL(P0||M) + 0.5*KL(P2||M),
    # with M=(0.75,0.25,0,0).
    kl_0 = math.log2(1.0 / 0.75)
    kl_2 = 0.5 * math.log2(0.5 / 0.75) + 0.5 * math.log2(0.5 / 0.25)
    js_direct = 0.5 * kl_0 + 0.5 * kl_2
    assert abs(float(similarity[0, 2]) - (1.0 - js_direct)) <= 2e-6


def test_continuous_supervision_builder_is_deterministic(tmp_path) -> None:
    probabilities = np.asarray(
        [
            [0.8, 0.2, 0.0, 0.0],
            [0.6, 0.4, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
        ],
        dtype=np.float32,
    )
    first = C.continuous_similarity_from_probabilities(probabilities)
    second = C.continuous_similarity_from_probabilities(probabilities.copy())
    assert np.array_equal(first.view(np.uint32), second.view(np.uint32))
    payload = C.continuous_supervision_payload(
        item_ids=np.asarray([3, 7, 9], dtype=np.int64),
        similarity=first,
        source_split="train",
        source_path=tmp_path / "train.parquet",
        source_sha256="a" * 64,
        support_min=10,
    )
    assert payload["metadata"]["schema"] == C.SCHEMA
    assert payload["metadata"]["source_split"] == "train"
    assert payload["metadata"]["n_items"] == 3
    assert payload["metadata"]["support_min"] == 10
    assert payload["arrays"]["item_ids"].dtype == np.int64
    assert payload["arrays"]["similarity"].dtype == np.float32
