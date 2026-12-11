"""Issue #955: K_geo v36 keeps the v35 reciprocal kernel and reproduces the v23 k=64 target coordinates.

The frozen graphcoord/TIGER_2018_graphm3_rq build_arrays is kept byte-identically; this
module supplies only the curvature kernel (v20 shell + z_bal = z - alpha*q50(z)).

#838 ran v22 on graphm3 and lost 90 hits vs v13.  The v22 and v13 formulas differ on an
all-positive motif only by the balanced-branch score centering: v22 maps ``(z - q50(z))`` while
v13 maps ``z``.  v23 gates the centering with the manifold asymmetry::

    z_bal = z - alpha * q50(z)

At graphm3 ``alpha = 0`` this is exactly v13's uncentered balanced branch; at the wedge
``alpha = 1`` it is exactly v22's centred branch (unchanged); m4/recip take the ``w = 1`` tanh
branch where centering is irrelevant.

Original v22 docstring:

#832 measured v21 (signed local block weights, ``w = 0``, ``alpha = 1``) at 2,466 hits vs v11's
2,569: the only formula difference on the wedge is the local block weight sign (v11 uses
``|c_k|/sum|c|``, v21 uses ``c_k/sum|c|``).  The resulting 0.04347 Procrustes rotation costs
243 extra L1 first-losses (12,434 vs 12,191) while improving L3|L2 (0.7073 vs 0.6925).

v22 keeps the v20 shell and blends the local block weights with the manifold-derived
asymmetry ``alpha``::

    w = (1 - alpha) * c_k/sum|c| + alpha * |c_k|/sum|c|

At the wedge ``alpha = 1`` this is exactly v11's unsigned local score, so the v22 target is
bit-identical to the frozen #785 v11 target and the L1 regression is removed.  For the
all-positive motifs (m3/m4/ffl) ``alpha = 0``, so the v20 score is unchanged; recip has
``alpha ~ 7.6e-8``, i.e. a < 1e-7 weight perturbation.  No motif branch, no lookup, no
``K_- * K_+``: only the existing manifold asymmetry selects the sign convention.

Zero curvature and zero gain short-circuit to ``GM3.build_arrays`` bit-identically; ``c -> 0``
and ``g -> 0+`` converge to ``K = 1`` continuously; the weighted adjacency is explicitly
zero-diagonal and symmetric before the diffusion build.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
from scipy import sparse

import curvdiff_recip as CD
import graphcoord as GC
import graphrecip as GM3
import k64_coords as ZD

RANK=32; SEED=42; SECOND_ORDER=0.5; ALPHA=1.0; LAMBDA=0.2
ABS_WEIGHT=2.0
NORM_WEIGHT=0.5
LOCAL_WEIGHT=0.2
ROBUST_SCALE_QUANTILE=0.75
ASYMMETRY_REF=0.14184212840073654
AFFINE_INTERCEPT=-0.2781295756934051
AFFINE_SLOPE=0.26995379986688933
ENVELOPE_LO=-4.513937995365573
ENVELOPE_HI=0.505098691380538
WEDGE_GAIN_REF=0.40509366091111926
TRANSITION_LOW=0.265
TRANSITION_WIDTH=0.02
CALIBRATION_CURVATURES=(0.591745913028717,0.5432589650154114,0.5109094381332397,0.3813362121582031)
CURVATURE_REFERENCE_NORM=float(np.linalg.norm(CALIBRATION_CURVATURES))
CALIBRATION_REL=("results","research","issue729","motif_recip_mixed_coords.npz")
CALIBRATION_STATS_REL=("results","research","issue729","mixed_curvdiff_stats.json")
TARGET_REL=("results","research","issue955","graphrecip_geokernel_v36_coords.npz")
IDENTITY_REL=("results","research","issue955","graphrecip_geokernel_v36_identity.json")
TARGET_SCHEMA="genrec.issue955.graphrecip_geokernel_v36_coords/1"
TARGET_RULE_ID="curvature_gain.geo_kernel.alpha_gated_centering.v36.recip.k64"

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
    if not path.is_file(): raise FileNotFoundError("missing m3 calibration: "+str(path))
    with np.load(path,allow_pickle=False) as d:
        raw=np.asarray(d["raw"],dtype=np.float64); valid=np.asarray(d["valid"],dtype=bool)
        ids=np.asarray(d["item_ids"],dtype=np.int64); c=np.asarray(d["curvatures"],dtype=np.float64)
        scales=np.asarray(d["block_scales"],dtype=np.float64); digest=str(d["content_digest"].item())
    if raw.shape!=(len(ids),CD.RANK) or c.shape!=(CD.BLOCKS,) or scales.shape!=(CD.BLOCKS,):
        raise ValueError("m3 calibration shape mismatch")
    if not np.isfinite(c).all() or not np.isfinite(scales).all() or np.any(scales<=0):
        raise ValueError("m3 calibration invalid")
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

def negative_mass(curvatures)->float:
    c=np.asarray(curvatures,dtype=np.float64)
    if c.shape!=(CD.BLOCKS,): raise ValueError("four blocks required")
    if not np.isfinite(c).all(): raise ValueError("curvatures")
    return float(np.clip(-c,0.0,None).sum()/(np.abs(c).sum()+1e-30))

def asymmetry(curvatures)->float:
    rho=negative_mass(curvatures)/ASYMMETRY_REF
    if not np.isfinite(rho) or rho<0.0: raise ValueError("negative mass ratio")
    return float(np.clip(rho*np.exp(-(rho-1.0)*(rho-1.0)),0.0,1.0))

def signed_local_gate(rho:float)->float:
    if not np.isfinite(rho) or rho<0.0: raise ValueError("rho")
    excess=max(float(rho)-1.0,0.0)
    return float(1.0-np.exp(-excess*excess))

def effective_local_gate(curvatures)->float:
    return signed_local_gate(negative_mass(curvatures)/ASYMMETRY_REF)

def anisotropy(curvatures)->float:
    c=np.abs(np.asarray(curvatures,dtype=np.float64))
    if c.shape!=(CD.BLOCKS,) or not np.isfinite(c).all(): raise ValueError("curvatures")
    mean=float(c.mean())
    return 0.0 if mean<=0.0 else float(c.std()/mean)

def score_transition(curvatures)->float:
    a=anisotropy(curvatures)
    return float(np.clip((a-TRANSITION_LOW)/TRANSITION_WIDTH,0.0,1.0))

def curvature_gain(curvatures,gain:float)->float:
    if not np.isfinite(gain) or not 0.0<=gain<1.0: raise ValueError("gain")
    c=np.asarray(curvatures,dtype=np.float64)
    if not np.isfinite(c).all(): raise ValueError("curvatures")
    return float(gain)*float(np.clip(np.linalg.norm(c)/CURVATURE_REFERENCE_NORM,0.0,1.0))

def robust_scale(z)->float:
    z=np.asarray(z,dtype=np.float64)
    if z.ndim!=1 or z.size==0 or not np.isfinite(z).all(): raise ValueError("score vector")
    iqr=float(np.quantile(z,ROBUST_SCALE_QUANTILE)-np.quantile(z,1.0-ROBUST_SCALE_QUANTILE))
    return max(iqr/1.349,1e-6)

def balanced_cap(gain:float)->float:
    if not np.isfinite(gain) or not 0.0<gain<1.0: raise ValueError("gain")
    return float(WEDGE_GAIN_REF/gain)

def amplitude(z,curvatures,gain:float):
    z=np.asarray(z,dtype=np.float64)
    alpha=asymmetry(curvatures)
    gate=effective_local_gate(curvatures)
    w=score_transition(curvatures)
    z_bal=z-alpha*float(np.quantile(z,0.5))
    scale=robust_scale(z_bal)
    u=z_bal/scale
    cap=balanced_cap(gain)
    f_bal=cap*u/(cap+np.abs(u)+1e-30)
    f_blend=(1.0-w)*f_bal+w*np.tanh(z)
    amp_bal=(1.0-gate)*f_blend+gate*np.tanh(z)
    m_asym=np.clip(AFFINE_INTERCEPT+AFFINE_SLOPE*z,ENVELOPE_LO,ENVELOPE_HI)
    return (1.0-alpha)*amp_bal+alpha*m_asym

def effective_abs_weight(curvatures)->float:
    gate=effective_local_gate(curvatures); w=score_transition(curvatures)
    return float(ABS_WEIGHT*(1.0-gate)*(1.0-w))

def effective_norm_weight(curvatures)->float:
    return float(NORM_WEIGHT)

def effective_local_weight(curvatures)->float:
    gate=effective_local_gate(curvatures); w=score_transition(curvatures)
    return float((1.0-w)*(LOCAL_WEIGHT+(1.0-LOCAL_WEIGHT)*gate)+w*1.0)

def score(blocks,sigmas,curvatures,lam:float=LAMBDA)->np.ndarray:
    b=np.asarray(blocks,dtype=np.float64); s=np.asarray(sigmas,dtype=np.float64); c=np.asarray(curvatures,dtype=np.float64)
    if b.ndim!=2 or b.shape[1]!=CD.BLOCKS: raise ValueError("blocks shape")
    if s.shape!=(CD.BLOCKS,) or c.shape!=(CD.BLOCKS,): raise ValueError("four blocks required")
    if not np.isfinite(b).all() or np.any(b<0) or not np.all(s>0): raise ValueError("invalid distances")
    if not 0.0<=lam<=1.0: raise ValueError("lambda")
    if not np.isfinite(c).all() or float(np.abs(c).sum())<=0.0:
        raise ValueError("zero curvature has no score")
    alpha=asymmetry(c)
    r=(b/s.reshape(1,-1))**2
    d_full=np.sqrt((b*b).sum(axis=1)+1e-12)
    q25=float(np.quantile(d_full,0.25)); q50=float(np.quantile(d_full,0.50))
    scale=(1.0-alpha)*q50+alpha*q25
    if not np.isfinite(scale) or scale<=0.0: raise ValueError("invalid joint scale")
    s_abs=1.0-(d_full/(scale+1e-12))**2
    s_global=1.0-r.mean(axis=1)
    w_signed=c/(np.abs(c).sum()+1e-30)
    w_unsigned=np.abs(c)/(np.abs(c).sum()+1e-30)
    w=(1.0-alpha)*w_signed+alpha*w_unsigned
    s_local=(w.reshape(1,-1)*(1.0-r)).sum(axis=1)
    return effective_abs_weight(c)*s_abs+effective_norm_weight(c)*s_global+effective_local_weight(c)*s_local

def kernel_value(blocks,sigmas,curvatures,gain:float,lam:float=LAMBDA)->np.ndarray:
    b=np.asarray(blocks,dtype=np.float64)
    if not np.isfinite(gain) or not 0.0<=gain<1.0: raise ValueError("gain")
    if gain==0.0 or np.all(np.asarray(curvatures)==0.0): return np.ones(b.shape[0])
    z=score(b,np.asarray(sigmas,dtype=np.float64),np.asarray(curvatures,dtype=np.float64),lam)
    return np.exp(np.clip(curvature_gain(curvatures,gain)*amplitude(z,curvatures,gain),-50.0,50.0))

def weighted_adjacency(adjacency,blocks,sigmas,curvatures,gain:float):
    """Apply the v20 kernel entry-wise, drop self-loops, symmetrise, and validate.

    Weights are aligned with the stored CSR order of ``adjacency``; no re-sort happens
    here (the blocks were computed from this exact object).
    """
    a=sparse.csr_matrix(adjacency).astype(np.float64).copy()
    if a.nnz!=len(np.asarray(blocks)):
        raise ValueError("adjacency entries disagree with the block rows")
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
        arrays,_k64_diag=ZD.build_arrays(graph,item_ids,seed=seed,rank=rank)
        identity={"schema":TARGET_SCHEMA,"rule_id":TARGET_RULE_ID+".zero_curvature",
                  "target_path":str(ROOT.joinpath(*TARGET_REL)),"curvatures":[0.0]*CD.BLOCKS,
                  "gain":0.0,"kernel_weight_all_one":True,"kernel_active":False,
                  "seed":int(seed),"rank":int(rank),"second_order":float(SECOND_ORDER)}
        return arrays,identity
    a=GM3.reciprocal_adjacency(graph); rows,cols,blocks=_edge_block_distances(a,calibration)
    sigmas=tuple(float(np.quantile(blocks[:,k],0.5)) for k in range(CD.BLOCKS))
    out,weights=weighted_adjacency(a,blocks,sigmas,calibration["curvatures"],gain)
    arrays,diag=ZD.build_arrays(out,item_ids,seed=seed,rank=rank)
    scalars={"seed":int(seed),"rank":int(rank),"second_order":float(SECOND_ORDER),
             "graph_sha256":GC.GRAPH_SHA256,"train_sha256":GC.TRAIN_SHA256,
             "items_sha256":GC.ITEMS_SHA256,"metadata_sha256":GC.METADATA_SHA256}
    arrays["content_digest"]=np.asarray(GC._digest_arrays(arrays,scalars)); arrays.update(scalars)
    cvec=np.asarray(calibration["curvatures"],dtype=np.float64)
    wv=cvec/(np.abs(cvec).sum()+1e-30)
    identity={"schema":TARGET_SCHEMA,"rule_id":TARGET_RULE_ID,"target_path":str(ROOT.joinpath(*TARGET_REL)),
              "calibration_path":str(calibration["path"]),"calibration_sha256":calibration["sha256"],
              "curvatures":calibration["curvatures"].tolist(),"weights":wv.tolist(),
              "abs_weights":(np.abs(wv)/np.abs(wv).sum()).tolist(),
              "sigmas":list(sigmas),"gain":float(gain),"gain_reference":"zero_curvature",
              "curvature_gain":curvature_gain(calibration["curvatures"],gain),
              "curvature_reference_norm":CURVATURE_REFERENCE_NORM,
              "negative_mass":negative_mass(cvec),"asymmetry":asymmetry(cvec),
              "anisotropy":anisotropy(cvec),"score_transition":score_transition(cvec),
              "score_transition_rule":"clip((std(|c|)/mean(|c|)-TRANSITION_LOW)/TRANSITION_WIDTH,0,1)",
              "transition_low":TRANSITION_LOW,"transition_width":TRANSITION_WIDTH,
              "abs_weight":ABS_WEIGHT,"norm_weight":NORM_WEIGHT,"local_weight":LOCAL_WEIGHT,
              "abs_weight_effective":effective_abs_weight(cvec),
              "norm_weight_effective":effective_norm_weight(cvec),
              "local_weight_effective":effective_local_weight(cvec),
              "balanced_cap":balanced_cap(gain),"wedge_gain_ref":WEDGE_GAIN_REF,
              "robust_scale_quantile":ROBUST_SCALE_QUANTILE,
              "amplitude_map":"curvature_adaptive_gaussian_regime_tanh_v20",
              "amplitude_gate_rule":"amp_bal=(1-gate)*f_blend+gate*tanh(z)","centering_rule":"z_bal=z-alpha*q50(z)",
              "amplitude_balanced_blend":"w*tanh(z)+(1-w)*f_bal",
              "local_weight_rule":"w=(1-alpha)*c/Σ|c|+alpha*|c|/Σ|c|",
              "local_weight_unsigned_share":asymmetry(cvec),
              "affine_intercept":AFFINE_INTERCEPT,"affine_slope":AFFINE_SLOPE,
              "envelope_lo":ENVELOPE_LO,"envelope_hi":ENVELOPE_HI,
              "kernel_min":float(weights.min()),"kernel_q25":float(np.quantile(weights,.25)),
              "kernel_q50":float(np.quantile(weights,.5)),"kernel_q75":float(np.quantile(weights,.75)),
              "kernel_max":float(weights.max()),"kernel_mean":float(weights.mean()),
              "enhanced_share":float((weights>1).mean()),"damped_share":float((weights<1).mean()),
              "kernel_active":bool(gain>0 and not np.all(weights==1)),"kernel_weight_all_one":bool(np.all(weights==1)),
              "motif_edges":int(a.nnz),"graph_sha256":GC.GRAPH_SHA256,"train_sha256":GC.TRAIN_SHA256,
              "items_sha256":GC.ITEMS_SHA256,"metadata_sha256":GC.METADATA_SHA256,
              "valid":int(np.asarray(arrays["valid"]).sum()),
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
