from __future__ import annotations
import hashlib, json
from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent
d = json.loads((OUT / "EVIDENCE.json").read_text())
bad = []
for p, want in d["source_hashes"].items():
    q = ROOT / p
    if not q.is_file() or hashlib.sha256(q.read_bytes()).hexdigest() != want:
        bad.append(p)
print("files", len(d["source_hashes"]), "bad", bad)
raise SystemExit(1 if bad else 0)
