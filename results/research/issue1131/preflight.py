from __future__ import annotations
import hashlib, json, sys
from pathlib import Path
import numpy as np
ROOT=Path('.').resolve(); TREE=ROOT/'stage2_RQ-VAE/TIGER_2018_graphrecip_v54_combheat_rq'; BASE=ROOT/'stage2_RQ-VAE/euclidean_5motif/TIGER_2018_graphrecip_k64_base_rq'
TARGET=ROOT/'results/research/issue1130/target/motif_recip_combheat_coords.npz'; IDENTITY=ROOT/'results/research/issue1130/target/target_identity.json'; GRAPH=ROOT/'assets/behavior_graph_2018/undirected.npz'
sys.path.insert(0,str(TREE)); import train_rqvae as trainer; import combheat as CH
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
identity=json.loads(IDENTITY.read_text()); target=CH.GraphTarget(TARGET) if hasattr(CH,'GraphTarget') else None
sys.path.insert(0,str(TREE)); import graphcoord as GC
with np.load(TARGET,allow_pickle=False) as z:
 coords=np.asarray(z['coords'],dtype=np.float64); valid=np.asarray(z['valid']).astype(bool); digest=str(np.asarray(z['content_digest']).item())
checks={'target_sha':sha(TARGET)=='b781a7435b01b56bf606132aa04661d2f9dbab9d6c88d2cf3294e6b4db85d98b'==identity['target_sha256'],'target_digest':digest=='fd618d431036ff55e8b879f03f701d253fde3cd4f4939fb820cbe0a699a6a1e6'==identity['target_digest'],'valid':int(valid.sum())==2052,'rank':int(np.linalg.matrix_rank(coords[valid]))==32,'components':identity['components']==235,'p0':identity['zero_mode_projection_error']<1e-10,'p0_after':identity['zero_mode_projection_error_after_standardize']<1e-10,'graph_sha':sha(GRAPH)=='21307d052cf828eb9d26bfaa17da8eae885781f70723191c522986e2db5d6b3b','target_path':Path(identity['target_path']).resolve()==TARGET.resolve(),'trainer_target':Path(trainer.MOTIF_TARGET).resolve()==TARGET.resolve(),'trainer_identity':Path(trainer.MOTIF_IDENTITY).resolve()==IDENTITY.resolve(),'codebook':tuple(trainer.CODEBOOK_SIZE)==(256,256,256),'model_4of4':all(sha(TREE/'model'/n)==sha(BASE/'model'/n) for n in ('__init__.py','layers.py','model.py','utils.py'))}
print(json.dumps({'schema':'genrec.issue1131.preflight/1','checks':checks,'passed':all(checks.values()),'target_sha':sha(TARGET),'target_digest':digest,'valid':int(valid.sum()),'identity':identity['zero_mode_anchor']},indent=2)); raise SystemExit(0 if all(checks.values()) else 1)
