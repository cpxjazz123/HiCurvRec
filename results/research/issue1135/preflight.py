from __future__ import annotations
import hashlib, json, sys
from pathlib import Path
import numpy as np
ROOT=Path('.').resolve(); TREE=ROOT/'stage2_RQ-VAE/TIGER_2018_graphrecip_v56_formannorm_rq'; BASE=ROOT/'stage2_RQ-VAE/euclidean_5motif/TIGER_2018_graphrecip_k64_base_rq'
TARGET=ROOT/'results/research/issue1134/target/motif_recip_formannorm_coords.npz'; IDENTITY=ROOT/'results/research/issue1134/target/target_identity.json'; GRAPH=ROOT/'assets/behavior_graph_2018/undirected.npz'
sys.path.insert(0,str(TREE)); import train_rqvae as trainer
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
identity=json.loads(IDENTITY.read_text())
with np.load(TARGET,allow_pickle=False) as z:
 coords=np.asarray(z['coords'],dtype=np.float64); valid=np.asarray(z['valid']).astype(bool); digest=str(np.asarray(z['content_digest']).item())
checks={'target_sha':sha(TARGET)=='135f99cc3eeddbb35524741c69087e8579d01d51b227912c7c4775f0fa740748'==identity['target_sha256'],'target_digest':digest=='da66ce92372d297143063ade4227c1f7c13d99703297f133e18dd2072f1d63ee'==identity['target_digest'],'valid':int(valid.sum())==2052,'rank':int(np.linalg.matrix_rank(coords[valid]))==32,'components':identity['components']==235,'p0':identity['zero_mode_projection_error']<1e-10,'p0_after':identity['zero_mode_projection_error_after_standardize']<1e-10,'heat_time':abs(identity['heat_time']-0.36787944117144233)<1e-12,'scale':abs(identity['mean_abs_edge_curvature']-1.0)<1e-12,'graph_sha':sha(GRAPH)=='21307d052cf828eb9d26bfaa17da8eae885781f70723191c522986e2db5d6b3b','target_path':Path(identity['target_path']).resolve()==TARGET.resolve(),'trainer_target':Path(trainer.MOTIF_TARGET).resolve()==TARGET.resolve(),'trainer_identity':Path(trainer.MOTIF_IDENTITY).resolve()==IDENTITY.resolve(),'codebook':tuple(trainer.CODEBOOK_SIZE)==(256,256,256),'model_4of4':all(sha(TREE/'model'/n)==sha(BASE/'model'/n) for n in ('__init__.py','layers.py','model.py','utils.py'))}
print(json.dumps({'schema':'genrec.issue1135.preflight/1','checks':checks,'passed':all(checks.values()),'target_sha':sha(TARGET),'target_digest':digest,'valid':int(valid.sum()),'identity':identity['zero_mode_anchor']},indent=2)); raise SystemExit(0 if all(checks.values()) else 1)
