"""Issue #773: directed stable-SVD K_geo v9 kernel for graphffl."""
from __future__ import annotations
import hashlib, json
from pathlib import Path
import numpy as np
from scipy import sparse
import curvdiff_ffl as CD
import graphcoord as GC
import graphffl as GF

RANK=32; SEED=42; SECOND_ORDER=0.5; NORM_WEIGHT=0.5
NORM_WEIGHT=0.5
CALIBRATION_REL=("results","research","issue600","motif_ffl_curvdiff_coords.npz")
CALIBRATION_STATS_REL=("results","research","issue600","curvdiff_stats_ffl.json")
TARGET_REL=("results","research","issue773","graphffl_geokernel_coords.npz")
IDENTITY_REL=("results","research","issue773","graphffl_geokernel_identity.json")
TARGET_SCHEMA="genrec.issue773.graphffl_geokernel_coords/1"
TARGET_RULE_ID="curvature_gain.geo_kernel.signed_curvature_tanh.v9.ffl.directed"

def repo_root() -> Path:
    here=Path(__file__).resolve()
    for candidate in (here,*here.parents):
        if ((candidate/"stage2_RQ-VAE"/"baseline").is_dir() and (candidate/"results").is_dir()
                and (candidate/"stage1_GeneEmbedding"/"output_2018"/"sentence_t5.npy").is_file()):
            return candidate
    raise FileNotFoundError("repository root not found")

ROOT=repo_root()

def _sha256(path: Path) -> str:
    h=hashlib.sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda: f.read(1<<20), b""): h.update(b)
    return h.hexdigest()

def _load_gain() -> float:
    p=json.loads(ROOT.joinpath(*CALIBRATION_STATS_REL).read_text()); a=p["audit"]["audits"]
    zero=float(a["zero_curvature"]["raw"]["log_distortion"]); adaptive=float(a["adaptive"]["raw"]["log_distortion"])
    return max(0.0,(zero-adaptive)/zero) if zero>0 else 0.0

def load_calibration(path=None) -> dict:
    path=Path(path) if path is not None else ROOT.joinpath(*CALIBRATION_REL)
    if not path.is_file(): raise FileNotFoundError("missing ffl calibration: "+str(path))
    with np.load(path,allow_pickle=False) as d:
        raw=np.asarray(d["raw"],dtype=np.float64); valid=np.asarray(d["valid"],dtype=bool)
        ids=np.asarray(d["item_ids"],dtype=np.int64); c=np.asarray(d["curvatures"],dtype=np.float64)
        scales=np.asarray(d["block_scales"],dtype=np.float64); digest=str(d["content_digest"].item())
    if raw.shape!=(len(ids),CD.RANK) or c.shape!=(CD.BLOCKS,) or scales.shape!=(CD.BLOCKS,):
        raise ValueError("ffl calibration shape mismatch")
    return {"path":path,"sha256":_sha256(path),"raw":raw,"valid":valid,"item_ids":ids,
            "curvatures":c,"block_scales":scales,"content_digest":digest,"gain":_load_gain()}

def _directed_edge_distances(w,cal):
    import torch
    rows=np.repeat(np.arange(w.shape[0],dtype=np.int64),np.diff(w.indptr)); cols=np.asarray(w.indices,dtype=np.int64)
    c=np.asarray(cal["curvatures"],dtype=np.float64); scales=np.asarray(cal["block_scales"],dtype=np.float64)
    with torch.no_grad():
        yu=torch.as_tensor(cal["raw"][rows],dtype=torch.float64); yv=torch.as_tensor(cal["raw"][cols],dtype=torch.float64)
        tv=torch.as_tensor(c,dtype=torch.float64); ts=torch.as_tensor(scales,dtype=torch.float64)
        blocks=[]
        for k in range(CD.BLOCKS):
            sl=slice(k*CD.BLOCK_DIM,(k+1)*CD.BLOCK_DIM)
            blocks.append(CD.block_distance(yu[:,sl],yv[:,sl],tv[k],ts[k]).cpu().numpy())
    return rows,cols,np.stack(blocks,axis=1)

def kernel_value(blocks,sigmas,curvatures,gain:float,lam:float=0.2) -> np.ndarray:
    b=np.asarray(blocks,dtype=np.float64); s=np.asarray(sigmas,dtype=np.float64); c=np.asarray(curvatures,dtype=np.float64)
    if b.ndim!=2 or b.shape[1]!=CD.BLOCKS or s.shape!=(CD.BLOCKS,) or c.shape!=(CD.BLOCKS,): raise ValueError("four blocks required")
    if gain==0.0 or np.all(c==0.0): return np.ones(b.shape[0])
    r=(b/s.reshape(1,-1))**2; snorm=1.0-r.mean(axis=1)
    w=c/(np.abs(c).sum()+1e-30)
    z=(w.reshape(1,-1)*(1.0-r)).sum(axis=1)+NORM_WEIGHT*snorm
    return np.exp(np.clip(float(gain)*np.tanh(z),-50.0,50.0))

def directed_kernel_adjacency(graph,calibration:dict,gain:float|None=None):
    a,w=GF.ffl_adjacency(graph)
    if gain is None: gain=float(calibration["gain"])
    if gain==0.0 or np.all(np.asarray(calibration["curvatures"])==0.0):
        return w.copy(), np.ones(w.nnz), tuple(1.0 for _ in range(CD.BLOCKS))
    rows,cols,blocks=_directed_edge_distances(w,calibration)
    sigmas=tuple(float(np.quantile(blocks[:,k],0.5)) for k in range(CD.BLOCKS))
    weights=kernel_value(blocks,sigmas,calibration["curvatures"],gain)
    out=w.copy(); out.data=np.asarray(out.data,dtype=np.float64)*weights; out.setdiag(0.0); out.eliminate_zeros()
    if not np.isfinite(out.data).all() or np.any(out.data<=0):
        raise ValueError("invalid directed K_geo adjacency")
    return out,weights,sigmas

def build_target(graph,item_ids,*,calibration:dict,seed:int=SEED,rank:int=RANK,gain:float|None=None):
    item_ids=np.asarray(item_ids,dtype=np.int64); n=int(graph.shape[0])
    if calibration["item_ids"].shape!=(n,) or not np.array_equal(calibration["item_ids"],item_ids): raise ValueError("calibration mapping")
    if gain is None: gain=float(calibration["gain"])
    if gain==0.0 or np.all(np.asarray(calibration["curvatures"])==0.0):
        arrays=GF.build_arrays(graph,item_ids,seed=seed,rank=rank)
        identity={"schema":TARGET_SCHEMA,"rule_id":TARGET_RULE_ID+".zero_curvature","target_path":str(ROOT.joinpath(*TARGET_REL)),"gain":0.0,"directed":True,"asymmetric_edges":0}
        return arrays,identity
    out,weights,sigmas=directed_kernel_adjacency(graph,calibration,gain=gain)
    degree=np.asarray(out.sum(axis=1)).ravel(); valid=degree>0
    inv=np.zeros_like(degree); inv[valid]=1.0/np.sqrt(degree[valid]); scale=sparse.diags(inv,format="csr")
    s=(scale@out).tocsr(); g=(s+SECOND_ORDER*(s@s)).tocsr(); g.setdiag(0.0); g.eliminate_zeros()
    raw=GC.truncated_svd(g,rank=rank,seed=seed).astype(np.float64)
    coords,mu,sd=GC.standardize(raw,valid)
    arrays={"raw":raw.astype(np.float32),"coords":coords.astype(np.float32),"mu":mu.astype(np.float32),"sd":sd.astype(np.float32),
            "valid":valid.astype(np.uint8),"item_ids":item_ids.astype(np.int64)}
    scalars={"seed":int(seed),"rank":int(rank),"second_order":float(SECOND_ORDER),
             "graph_sha256":GF.FORWARD_SHA256,"train_sha256":GF.TRAIN_SHA256,
             "items_sha256":GF.ITEMS_SHA256,"metadata_sha256":GF.METADATA_SHA256}
    arrays["content_digest"]=np.asarray(GC._digest_arrays(arrays,scalars)); arrays.update(scalars)
    asym=int((out-out.T).nnz)
    identity={"schema":TARGET_SCHEMA,"rule_id":TARGET_RULE_ID,"target_path":str(ROOT.joinpath(*TARGET_REL)),
              "calibration_path":str(calibration["path"]),"calibration_sha256":calibration["sha256"],
              "curvatures":calibration["curvatures"].tolist(),"weights":(np.abs(calibration["curvatures"])/np.abs(calibration["curvatures"]).sum()).tolist(),
              "sigmas":list(sigmas),"gain":float(gain),"norm_weight":NORM_WEIGHT,"directed":True,
              "asymmetric_edges":asym,"kernel_min":float(weights.min()),"kernel_q25":float(np.quantile(weights,.25)),
              "kernel_q50":float(np.quantile(weights,.5)),"kernel_q75":float(np.quantile(weights,.75)),
              "kernel_max":float(weights.max()),"kernel_mean":float(weights.mean()),
              "enhanced_share":float((weights>1).mean()),"damped_share":float((weights<1).mean()),
              "motif_edges":int(out.nnz),"graph_sha256":GF.FORWARD_SHA256,"train_sha256":GF.TRAIN_SHA256,
              "items_sha256":GF.ITEMS_SHA256,"metadata_sha256":GF.METADATA_SHA256,
              "seed":int(seed),"rank":int(rank),"second_order":float(SECOND_ORDER),"target_digest":str(arrays["content_digest"])}
    return arrays,identity

def save_target(arrays,identity,target_path=None,identity_path=None):
    target_path=Path(target_path) if target_path is not None else ROOT.joinpath(*TARGET_REL)
    identity_path=Path(identity_path) if identity_path is not None else ROOT.joinpath(*IDENTITY_REL)
    target_path.parent.mkdir(parents=True,exist_ok=True); identity_path.parent.mkdir(parents=True,exist_ok=True)
    GC.save_arrays(target_path,arrays); identity=dict(identity); identity["target_path"]=str(target_path)
    identity["target_sha256"]=_sha256(target_path); identity_path.write_text(json.dumps(identity,indent=2)+"\n")
    return target_path,identity_path

def load_identity(path=None):
    path=Path(path) if path is not None else ROOT.joinpath(*IDENTITY_REL)
    return json.loads(Path(path).read_text())
