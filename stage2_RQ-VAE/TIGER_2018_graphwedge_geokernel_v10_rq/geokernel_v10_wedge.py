"""Issue #780: lookup-free analytic K_geo v10 for graphwedge.

The v9 kernel `exp(g*tanh(z))` is symmetrically bounded: with the #572 gain it cannot
damp below `exp(-g) = 0.667` and is nearly centred at one (mean 0.984). The v5 kernel
reached `[0.161, 1.227]` (mean 0.672) because a fitted 257-knot map supplied an
asymmetric dynamic range and because a joint absolute-distance term suppressed far
Block-0 anomalies. v10 keeps both ingredients without a table:

    r_k      = d_k / sigma_k                       (per-block normalised distance)
    s_abs    = 1 - (D_full / q25(D_full))**2       (joint geodesic scale, v5 form)
    s_global = 1 - mean_k r_k**2                   (v9 global term)
    s_block  = sum_k (c_k / sum|c|) (1 - r_k**2)   (v9 signed-curvature term)
    z        = 2.0 s_abs + 0.5 s_global + 1.0 s_block

The amplitude map is a bounded asymmetric logistic with `m(0) = 0`:

    m(z) = P - (P + Q) * sigmoid(-(z - z0)/tau),  z0 = tau * ln(P/Q)

so `m -> P` as `z -> +inf` and `m -> -Q` as `z -> -inf`, and `K = exp(g m)` lies in
`[exp(-g Q), exp(g P)]` = `[0.198, 1.225]` for `P=0.5`, `Q=4.0`, `tau=0.5` and the
frozen #572 gain. No lookup table, no motif branch, no binary switch.
"""
from __future__ import annotations
import hashlib, json
from pathlib import Path
import numpy as np
from scipy import sparse
import curvdiff_mixed as CD
import graphcoord as GC
import graphwedge as GW
import zero_diag as ZD

RANK=32; SEED=42; SECOND_ORDER=0.5; ALPHA=1.0; LAMBDA=0.2
ABS_WEIGHT=2.0
NORM_WEIGHT=0.5
BLOCK_WEIGHT=1.0
AMP_POS=0.5
AMP_NEG=4.0
AMP_TAU=3.0
AMP_CENTER=AMP_TAU*np.log(AMP_POS/AMP_NEG)
CALIBRATION_REL=("results","research","issue572","motif_wedge_curvdiff_coords.npz")
CALIBRATION_STATS_REL=("results","research","issue572","curvdiff_stats.json")
TARGET_REL=("results","research","issue780","graphwedge_geokernel_v10_coords.npz")
IDENTITY_REL=("results","research","issue780","graphwedge_geokernel_v10_identity.json")
TARGET_SCHEMA="genrec.issue780.graphwedge_geokernel_v10_coords/1"
TARGET_RULE_ID="curvature_gain.geo_kernel.asymmetric_logistic_analytic.v10.wedge"

def repo_root()->Path:
    here=Path(__file__).resolve()
    for candidate in (here,*here.parents):
        if ((candidate/"stage2_RQ-VAE"/"baseline").is_dir() and (candidate/"results").is_dir()
                and (candidate/"stage1_GeneEmbedding"/"output_2018"/"sentence_t5.npy").is_file()):
            return candidate
    raise FileNotFoundError("repo root not found")

ROOT=repo_root()

def _sha256(path:Path)->str:
    h=hashlib.sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda:f.read(1<<20),b""): h.update(b)
    return h.hexdigest()

def _load_gain()->float:
    p=json.loads(ROOT.joinpath(*CALIBRATION_STATS_REL).read_text()); a=p["audit"]["audits"]
    zero=float(a["zero_curvature"]["raw"]["log_distortion"]); adaptive=float(a["adaptive"]["raw"]["log_distortion"])
    return max(0.0,(zero-adaptive)/zero) if zero>0 else 0.0

def load_calibration(path=None)->dict:
    path=Path(path) if path is not None else ROOT.joinpath(*CALIBRATION_REL)
    if not path.is_file(): raise FileNotFoundError("missing wedge calibration: "+str(path))
    with np.load(path,allow_pickle=False) as d:
        raw=np.asarray(d["raw"],dtype=np.float64); valid=np.asarray(d["valid"],dtype=bool)
        ids=np.asarray(d["item_ids"],dtype=np.int64); c=np.asarray(d["curvatures"],dtype=np.float64)
        scales=np.asarray(d["block_scales"],dtype=np.float64); digest=str(d["content_digest"].item())
    if raw.shape!=(len(ids),CD.RANK) or c.shape!=(CD.BLOCKS,) or scales.shape!=(CD.BLOCKS,):
        raise ValueError("wedge calibration shape mismatch")
    if not np.isfinite(c).all() or not np.isfinite(scales).all() or np.any(scales<=0):
        raise ValueError("wedge calibration invalid")
    return {"path":path,"sha256":_sha256(path),"raw":raw,"valid":valid,"item_ids":ids,
            "curvatures":c,"block_scales":scales,"content_digest":digest,"gain":_load_gain()}

def _edge_block_distances(a,cal):
    import torch
    rows=np.repeat(np.arange(a.shape[0],dtype=np.int64),np.diff(a.indptr)); cols=np.asarray(a.indices,dtype=np.int64)
    c=np.asarray(cal["curvatures"],dtype=np.float64); scales=np.asarray(cal["block_scales"],dtype=np.float64)
    with torch.no_grad():
        yu=torch.as_tensor(cal["raw"][rows],dtype=torch.float64); yv=torch.as_tensor(cal["raw"][cols],dtype=torch.float64)
        tv=torch.as_tensor(c,dtype=torch.float64); ts=torch.as_tensor(scales,dtype=torch.float64)
        blocks=[]
        for k in range(CD.BLOCKS):
            sl=slice(k*CD.BLOCK_DIM,(k+1)*CD.BLOCK_DIM)
            blocks.append(CD.block_distance(yu[:,sl],yv[:,sl],tv[k],ts[k]).cpu().numpy())
    return rows,cols,np.stack(blocks,axis=1)

def amplitude(z):
    """Bounded asymmetric logistic with m(0)=0, m(+inf)=P, m(-inf)=-Q."""
    z=np.asarray(z,dtype=np.float64)
    sig=1.0/(1.0+np.exp(np.clip((z-AMP_CENTER)/AMP_TAU,-60.0,60.0)))
    return AMP_POS-(AMP_POS+AMP_NEG)*sig

def kernel_value(blocks,sigmas,curvatures,gain:float,lam:float=LAMBDA)->np.ndarray:
    b=np.asarray(blocks,dtype=np.float64); s=np.asarray(sigmas,dtype=np.float64); c=np.asarray(curvatures,dtype=np.float64)
    if b.ndim!=2 or b.shape[1]!=CD.BLOCKS: raise ValueError("blocks shape")
    if s.shape!=(CD.BLOCKS,) or c.shape!=(CD.BLOCKS,): raise ValueError("four blocks required")
    if not np.isfinite(b).all() or np.any(b<0) or not np.all(s>0): raise ValueError("invalid distances")
    if not np.isfinite(gain) or not 0.0<=gain<1.0: raise ValueError("gain")
    if not 0.0<=lam<=1.0: raise ValueError("lambda")
    if gain==0.0 or np.all(c==0.0): return np.ones(b.shape[0])
    r=(b/s.reshape(1,-1))**2
    d_full=np.sqrt((b*b).sum(axis=1)+1e-12)
    full_scale=float(np.quantile(d_full,0.25))
    if not np.isfinite(full_scale) or full_scale<=0.0: raise ValueError("invalid joint scale")
    s_abs=1.0-(d_full/full_scale)**2
    s_global=1.0-r.mean(axis=1)
    w=c/(np.abs(c).sum()+1e-30)
    s_block=(w.reshape(1,-1)*(1.0-r)).sum(axis=1)
    z=ABS_WEIGHT*s_abs+NORM_WEIGHT*s_global+BLOCK_WEIGHT*s_block
    return np.exp(np.clip(float(gain)*amplitude(z),-50.0,50.0))

def weighted_adjacency(adjacency,blocks,sigmas,curvatures,gain:float):
    """Apply the v10 kernel entry-wise, drop self-loops, symmetrise, and validate."""
    a=sparse.csr_matrix(adjacency).astype(np.float64).copy()
    a.sum_duplicates(); a.sort_indices()
    weights=kernel_value(blocks,sigmas,curvatures,gain)
    if a.nnz!=len(weights): raise ValueError("kernel rows disagree with adjacency entries")
    out=a.copy(); out.data=np.asarray(out.data,dtype=np.float64)*weights
    out.setdiag(0.0); out.eliminate_zeros()
    out=((out+out.T)*0.5).tocsr(); out.eliminate_zeros()
    if (out-out.T).nnz or np.any(out.data<=0): raise ValueError("invalid K_geo adjacency")
    return out,weights

def build_target(graph,item_ids,*,calibration:dict,seed:int=SEED,rank:int=RANK,gain:float|None=None):
    item_ids=np.asarray(item_ids,dtype=np.int64); n=int(graph.shape[0])
    if calibration["item_ids"].shape!=(n,) or not np.array_equal(calibration["item_ids"],item_ids): raise ValueError("calibration mapping")
    if gain is None: gain=float(calibration["gain"])
    if gain==0.0 or np.all(np.asarray(calibration["curvatures"])==0.0):
        # Strict zero-curvature branch: bit-identical to the frozen graphwedge target builder.
        arrays=GW.build_arrays(graph,item_ids,seed=seed,rank=rank)
        identity={"schema":TARGET_SCHEMA,"rule_id":TARGET_RULE_ID+".zero_curvature",
                  "target_path":str(ROOT.joinpath(*TARGET_REL)),"curvatures":[0.0]*CD.BLOCKS,
                  "gain":0.0,"kernel_weight_all_one":True,"kernel_active":False,
                  "seed":int(seed),"rank":int(rank),"second_order":float(SECOND_ORDER)}
        return arrays,identity
    a=GW.motif_matrix(graph)[0]; rows,cols,blocks=_edge_block_distances(a,calibration)
    sigmas=tuple(float(np.quantile(blocks[:,k],0.5)) for k in range(CD.BLOCKS))
    out,weights=weighted_adjacency(a,blocks,sigmas,calibration["curvatures"],gain)
    arrays,diag=ZD.build_arrays(out,item_ids,seed=seed,rank=rank)
    scalars={"seed":int(seed),"rank":int(rank),"second_order":float(SECOND_ORDER),
             "graph_sha256":GC.GRAPH_SHA256,"train_sha256":GC.TRAIN_SHA256,
             "items_sha256":GW.ITEMS_SHA256,"metadata_sha256":GW.METADATA_SHA256}
    arrays["content_digest"]=np.asarray(GC._digest_arrays(arrays,scalars)); arrays.update(scalars)
    cvec=np.asarray(calibration["curvatures"],dtype=np.float64)
    w=cvec/(np.abs(cvec).sum()+1e-30)
    identity={"schema":TARGET_SCHEMA,"rule_id":TARGET_RULE_ID,"target_path":str(ROOT.joinpath(*TARGET_REL)),
              "calibration_path":str(calibration["path"]),"calibration_sha256":calibration["sha256"],
              "curvatures":calibration["curvatures"].tolist(),"weights":w.tolist(),
              "abs_weights":(np.abs(w)/np.abs(w).sum()).tolist(),
              "sigmas":list(sigmas),"gain":float(gain),"gain_reference":"zero_curvature",
              "abs_weight":ABS_WEIGHT,"norm_weight":NORM_WEIGHT,"block_weight":BLOCK_WEIGHT,
              "amplitude_map":"bounded_asymmetric_logistic",
              "amp_pos":AMP_POS,"amp_neg":AMP_NEG,"amp_tau":AMP_TAU,"amp_center":float(AMP_CENTER),
              "kernel_min":float(weights.min()),"kernel_q25":float(np.quantile(weights,.25)),
              "kernel_q50":float(np.quantile(weights,.5)),"kernel_q75":float(np.quantile(weights,.75)),
              "kernel_max":float(weights.max()),"kernel_mean":float(weights.mean()),
              "enhanced_share":float((weights>1).mean()),"damped_share":float((weights<1).mean()),
              "kernel_active":bool(gain>0 and not np.all(weights==1)),"kernel_weight_all_one":bool(np.all(weights==1)),
              "motif_edges":int(a.nnz),"graph_sha256":GC.GRAPH_SHA256,"train_sha256":GC.TRAIN_SHA256,
              "items_sha256":GW.ITEMS_SHA256,"metadata_sha256":GW.METADATA_SHA256,
              "seed":int(seed),"rank":int(rank),"second_order":float(SECOND_ORDER),
              "target_digest":str(arrays["content_digest"]),"zero_diag":diag}
    return arrays,identity

def save_target(arrays,identity,target_path=None,identity_path=None):
    target_path=Path(target_path) if target_path is not None else ROOT.joinpath(*TARGET_REL)
    identity_path=Path(identity_path) if identity_path is not None else ROOT.joinpath(*IDENTITY_REL)
    target_path.parent.mkdir(parents=True,exist_ok=True); identity_path.parent.mkdir(parents=True,exist_ok=True)
    GC.save_arrays(target_path,arrays); identity=dict(identity); identity["target_path"]=str(target_path)
    identity["target_sha256"]=_sha256(target_path); identity["target_digest"]=str(arrays["content_digest"])
    identity_path.write_text(json.dumps(identity,indent=2)+"\n",encoding="utf-8"); return target_path,identity_path

def load_identity(path=None)->dict:
    path=Path(path) if path is not None else ROOT.joinpath(*IDENTITY_REL); i=json.loads(path.read_text())
    if _sha256(Path(i["target_path"]))!=i["target_sha256"]: raise ValueError("geokernel target sha mismatch")
    return i
