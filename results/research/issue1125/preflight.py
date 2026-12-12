from __future__ import annotations
import hashlib, json, sys
from pathlib import Path
import numpy as np
ROOT = Path('.').resolve()
TREE = ROOT / 'stage2_RQ-VAE/TIGER_2018_graphrecip_v51b_zeromode_rq'
BASE = ROOT / 'stage2_RQ-VAE/euclidean_5motif/TIGER_2018_graphrecip_k64_base_rq'
TARGET = ROOT / 'results/research/issue1123b/target/motif_recip_zeromode_coords.npz'
IDENTITY = ROOT / 'results/research/issue1123b/TARGET_IDENTITY.json'
GRAPH = ROOT / 'assets/behavior_graph_2018/undirected.npz'
sys.path.insert(0, str(TREE))
import train_rqvae as trainer

def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
identity = json.loads(IDENTITY.read_text())
with np.load(TARGET, allow_pickle=False) as data:
    digest = str(np.asarray(data['content_digest']).item())
    valid = int(np.asarray(data['valid']).sum())
    rank = int(np.asarray(data['rank']).item())
checks = {
    'target_sha_match': sha(TARGET) == 'a89e8ef2a8999dcaf651e245f6193a83f48b5918b08784a622e0963fdeb296a5' == identity['target_sha256'],
    'target_digest_match': digest == '4e7792eeed276bf4a2e77fd0c957b160b6804535306ed1622a768bdcdf7cba30' == identity['target_digest'],
    'target_valid': valid == 2052,
    'target_rank': rank == 32,
    'identity_components': identity['components'] == 235,
    'p0_error': identity['zero_mode_projection_error'] < 1e-10,
    'p0_after': identity['zero_mode_projection_error_after_standardize'] < 1e-10,
    'graph_sha': sha(GRAPH) == '21307d052cf828eb9d26bfaa17da8eae885781f70723191c522986e2db5d6b3b',
    'target_path': Path(identity['target_path']).resolve() == TARGET.resolve(),
    'trainer_target': Path(trainer.MOTIF_TARGET).resolve() == TARGET.resolve(),
    'codebook': tuple(trainer.CODEBOOK_SIZE) == (256,256,256),
    'model_4of4': all(sha(TREE/'model'/n) == sha(BASE/'model'/n) for n in ('__init__.py','layers.py','model.py','utils.py')),
}
print(json.dumps({'schema':'genrec.issue1125.preflight/1','checks':checks,'passed':all(checks.values()),'target_sha':sha(TARGET),'target_digest':digest,'graph_sha':sha(GRAPH),'model_sha':{n:sha(TREE/'model'/n) for n in ('__init__.py','layers.py','model.py','utils.py')}},indent=2))
raise SystemExit(0 if all(checks.values()) else 1)
