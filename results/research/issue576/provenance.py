from __future__ import annotations
import hashlib, json, subprocess
from pathlib import Path
ROOT = next(p for p in Path(__file__).resolve().parents if (p / 'tools/research/stage2/contract.py').is_file())

def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()

def manifest(tree: Path) -> dict:
    out = {}
    for p in sorted(tree.rglob('*')):
        if p.is_file() and '__pycache__' not in p.parts:
            out[str(p.relative_to(tree))] = sha(p)
    return out

head = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip()
payload = {
    'schema': 'genrec.issue576.provenance/1',
    'head': head,
    'bases': {
        'wedge': 'stage2_RQ-VAE/graphcoord/TIGER_2018_graphwedge_rq',
        'm3': 'stage2_RQ-VAE/graphcoord/TIGER_2018_graphm3_rq',
    },
    'candidates': {
        'wedge': manifest(ROOT / 'stage2_RQ-VAE/TIGER_2018_graphwedge_deflatedricci_rq'),
        'm3': manifest(ROOT / 'stage2_RQ-VAE/TIGER_2018_graphm3_deflatedricci_rq'),
    },
    'baseline_manifests': {
        'wedge': manifest(ROOT / 'stage2_RQ-VAE/graphcoord/TIGER_2018_graphwedge_rq'),
        'm3': manifest(ROOT / 'stage2_RQ-VAE/graphcoord/TIGER_2018_graphm3_rq'),
    },
    'targets': {
        'wedge': {'path': 'results/research/issue576/graphwedge_deflatedricci_coords.npz', 'sha256': sha(ROOT / 'results/research/issue576/graphwedge_deflatedricci_coords.npz')},
        'm3': {'path': 'results/research/issue576/graphm3_deflatedricci_coords.npz', 'sha256': sha(ROOT / 'results/research/issue576/graphm3_deflatedricci_coords.npz')},
    },
    'inputs': {
        'graph': {'path': 'assets/behavior_graph_2018/undirected.npz', 'sha256': sha(ROOT / 'assets/behavior_graph_2018/undirected.npz')},
        'items': {'path': 'assets/behavior_graph_2018/item_ids.npy', 'sha256': sha(ROOT / 'assets/behavior_graph_2018/item_ids.npy')},
        'train': {'path': 'results/stage0_build_parquet_2018/train.parquet', 'sha256': sha(ROOT / 'results/stage0_build_parquet_2018/train.parquet')},
    },
    'calibrations': {
        'wedge': {'path': 'results/research/issue572/motif_wedge_curvdiff_coords.npz', 'sha256': sha(ROOT / 'results/research/issue572/motif_wedge_curvdiff_coords.npz')},
        'm3': {'path': 'results/research/issue572/motif_tri_curvdiff2_coords.npz', 'sha256': sha(ROOT / 'results/research/issue572/motif_tri_curvdiff2_coords.npz')},
    },
}
(ROOT / 'results/research/issue576/PROVENANCE.json').write_text(json.dumps(payload, indent=2) + '\n')
print(json.dumps({'head': head, 'wedge_target': payload['targets']['wedge']['sha256'], 'm3_target': payload['targets']['m3']['sha256']}, indent=2))
