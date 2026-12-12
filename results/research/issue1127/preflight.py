from __future__ import annotations
import hashlib, json, sys
from pathlib import Path
import numpy as np
ROOT=Path('.').resolve(); TREE=ROOT/'stage2_RQ-VAE/TIGER_2018_graphrecip_v52_nestedgate_rq'; BASE=ROOT/'stage2_RQ-VAE/euclidean_5motif/TIGER_2018_graphrecip_k64_base_rq'
TARGET=ROOT/'results/research/issue1126/target/motif_recip_nestedgate.npz'; IDENTITY=ROOT/'results/research/issue1126/TARGET_IDENTITY.json'; GRAPH=ROOT/'assets/behavior_graph_2018/undirected.npz'
sys.path.insert(0,str(TREE)); import train_rqvae as trainer; import nestedgate as NG
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
identity=json.loads(IDENTITY.read_text()); target=NG.NestedGraphTarget(TARGET)
checks={
 'target_sha': sha(TARGET)=='04fb320f8b1a2e456089fc363cec484e268285146f91c5bfde08c0bea689e4b0'==identity['target_sha256'],
 'target_digest': target.digest=='0b1c9092a192fa82cd9e9c4bb21b5a4a1a7b5fb75414ae81029a9738455ec3b6'==identity['target_digest'],
 'valid': int(target.valid.sum())==2052, 'rank': target.rank==32, 'beta_rows': target.beta_rows==1563,
 'p0_z1': identity['zero_mode_projection_error_z1']<1e-10, 'p0_z2': identity['zero_mode_projection_error_z2']<1e-10,
 'graph_sha': sha(GRAPH)=='21307d052cf828eb9d26bfaa17da8eae885781f70723191c522986e2db5d6b3b',
 'target_path': Path(identity['target_path']).resolve()==TARGET.resolve(),
 'trainer_target': Path(trainer.MOTIF_TARGET).resolve()==TARGET.resolve(),
 'trainer_identity': Path(trainer.MOTIF_IDENTITY).resolve()==IDENTITY.resolve(),
 'codebook': tuple(trainer.CODEBOOK_SIZE)==(256,256,256),
 'model_4of4': all(sha(TREE/'model'/n)==sha(BASE/'model'/n) for n in ('__init__.py','layers.py','model.py','utils.py')),
}
print(json.dumps({'schema':'genrec.issue1127.preflight/1','checks':checks,'passed':all(checks.values()),'target_sha':sha(TARGET),'target_digest':target.digest,'beta_rows':target.beta_rows,'valid':int(target.valid.sum())},indent=2)); raise SystemExit(0 if all(checks.values()) else 1)
