"""Issue #1039: the shared core has no v23/U1 code or graph-curvature keywords."""
import sys
from pathlib import Path

TREE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TREE))
import calk  # noqa: E402


def test_rule_id_and_no_rejected_tokens():
    source = (TREE / "calk.py").read_text().lower()
    assert calk.RULE_ID == "curvature_alignment.calk.v1"
    for token in ("v23", "u1", "geokernel", "motif", "forman", "ollivier",
                  "ricci", "jaccard", "graph_sha256"):
        assert token not in source, token
