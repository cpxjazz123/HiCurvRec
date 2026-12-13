"""Issue #1155: fail-fast SHA audit for the v60f evidence bundle."""
from __future__ import annotations
import hashlib, json
from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent
def h(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
d = json.loads((OUT / 'MODULE_CHECKS.json').read_text())
bad = []
for path, want in d['files'].items():
    p = Path(path)
    if not p.is_absolute(): p = ROOT / p
    if not p.is_file() or h(p) != want: bad.append(str(path))
manifest = OUT / 'export_probe/STAGE2_MANIFEST.json'
if h(manifest) != d['stage2_manifest_sha256']: bad.append(str(manifest))
if d['stage2_manifest']['stage2_changed'] != 0: bad.append('stage2_changed')
if len(d['stage2_manifest']['model_files']) != 4: bad.append('model_files')
if d['stage2_manifest']['frozen_l1']['l1_mismatches'] != 0: bad.append('frozen_l1')
print('files', len(d['files']), 'bad', bad)
raise SystemExit(1 if bad else 0)
