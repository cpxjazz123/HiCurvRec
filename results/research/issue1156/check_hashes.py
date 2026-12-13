from __future__ import annotations
import hashlib,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3]; OUT=Path(__file__).resolve().parent
d=json.loads((OUT/'MODULE_CHECKS.json').read_text()); bad=[]
for p,w in d['files'].items():
    q=Path(p); q=q if q.is_absolute() else ROOT/q
    if not q.is_file() or hashlib.sha256(q.read_bytes()).hexdigest()!=w: bad.append(p)
print('files',len(d['files']),'bad',bad); raise SystemExit(1 if bad else 0)
