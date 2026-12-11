"""Issue #1042: shared core has no prior mechanism or graph-curvature code."""
import sys
from pathlib import Path

TREE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TREE))
import trcbt  # noqa: E402


def test_rule_id_and_no_graph_curvature_tokens():
    source = (TREE / "trcbt.py").read_text().lower()
    assert trcbt.RULE_ID == "curvature_block_temperature.trcbt.v1"
    for token in ("v23", "u1", "u2", "forman", "ollivier", "ricci", "jaccard", "motif"):
        assert token not in source, token
