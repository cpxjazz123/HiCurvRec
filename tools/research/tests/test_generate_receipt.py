import json
from pathlib import Path
from tools.research import generate_receipt as G


def test_parse_passes_and_duration():
    p = Path("/tmp") / "receipt_gate_test.txt"
    p.write_text("3 passed, 1 warning in 0.42s\n", encoding="utf-8")
    assert G.parse(p) == {"passed": 3, "failed": 0, "duration_s": 0.42}
    p.unlink()
