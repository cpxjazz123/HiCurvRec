"""Build the issue #386 induced local-role targets (triangle/P4/star)."""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np
from scipy import sparse
REPO=Path(__file__).resolve().parents[3]; TREE=REPO/"stage2_RQ-VAE"/"TIGER_2018_graphrole_rq"
sys.path.insert(0,str(TREE))
import graphcoord as G

def induced_counts(A):
    n=A.shape[0]; csr=A.tocsr(); sets=[set(csr.indices[csr.indptr[i]:csr.indptr[i+1]].tolist())-{i} for i in range(n)]
    deg=np.array([len(s) for s in sets],dtype=np.int64)
    counts=np.zeros((n,5),dtype=np.float64)  # triangle, P4 end, P4 interior, star center, star leaf
    for v in range(n):
        nv=sets[v]; d=len(nv)
        if d==0: continue
        # triangles through v = edges inside N(v)
        m=0; W=0; sum_inside=0
        for u in nv:
            inter=sets[u]&nv
            m+=len(inter); sum_inside+=len(inter); W+=len(inter)*(len(inter)-1)//2
        m//=2
        tri_n=sum_inside//6
        counts[v,0]=m
        if d>=3:
            counts[v,3]=d*(d-1)*(d-2)/6 - m*(d-2) + W - tri_n
        # star leaf
        total=0
        for u in nv:
            S=sets[u]-nv-{v}
            k=len(S); e=0
            for x in S: e+=len(sets[x]&S)
            e//=2
            total+=k*(k-1)//2-e
        counts[v,4]=total
        # P4 endpoint
        ep=0
        for a in nv:
            for b in sets[a]-nv-{v}:
                ep+=len(sets[b]-nv-{a}-sets[a])
        counts[v,1]=ep
        # P4 interior
        inter=0
        nl=sorted(nv)
        for i,a in enumerate(nl):
            for b in nl[i+1:]:
                if b in sets[a]: continue
                inter+=len(sets[b]-nv-{a}-sets[a])+len(sets[a]-nv-{b}-sets[b])
        counts[v,2]=inter
    return counts,deg

def main():
    A=G.load_adjacency(REPO.joinpath(*G.GRAPH_REL))
    counts,deg=induced_counts(A)
    valid=deg>0; bucket=np.floor(np.log2(np.maximum(1,deg))).astype(np.int64)
    if not np.isfinite(counts).all() or (counts < 0).any():
        raise SystemExit("induced role counts contain negative/non-finite values")
    logc=np.log1p(counts)
    n=len(deg); k=counts.shape[1]; maxb=int(bucket.max())+1
    mu=np.zeros((maxb,k)); sd=np.zeros((maxb,k)); coords=np.zeros((n,k),dtype=np.float64)
    for b in range(maxb):
        rows=valid&(bucket==b)
        if rows.sum()==0: continue
        mu[b]=logc[rows].mean(0); sd[b]=logc[rows].std(0)
        good=sd[b]>0
        if rows.sum()>1 and good.any():
            coords[np.ix_(rows,np.where(good)[0])] = (logc[np.ix_(rows,np.where(good)[0])]-mu[b,good])/sd[b,good]
    arrays={"coords":coords.astype(np.float32),"log_counts":logc.astype(np.float32),
            "counts":counts.astype(np.int32),"bucket":bucket.astype(np.int32),
            "bucket_mu":mu.astype(np.float32),"bucket_sd":sd.astype(np.float32),
            "valid":valid.astype(np.uint8),"item_ids":np.arange(n,dtype=np.int64)}
    scalars={"seed":42,"roles":5,"graph_sha256":G.GRAPH_SHA256,"train_sha256":G.TRAIN_SHA256,
             "items_sha256":G.ITEMS_SHA256,"metadata_sha256":G.METADATA_SHA256}
    import hashlib
    dig=hashlib.sha256()
    for key in ("coords","log_counts","counts","bucket","bucket_mu","bucket_sd","valid","item_ids"):
        arr=np.ascontiguousarray(np.asarray(arrays[key])); dig.update(key.encode()); dig.update(str(arr.dtype).encode()); dig.update(str(arr.shape).encode()); dig.update(arr.tobytes())
    for key in sorted(scalars): dig.update(key.encode()); dig.update(str(scalars[key]).encode())
    arrays["content_digest"]=np.asarray(dig.hexdigest())
    target=REPO/"results/research/issue386/role_targets.npz"; G.save_arrays(target,{**arrays,**scalars})
    meta={"schema":"genrec.issue386.role_targets/1","target":str(target.relative_to(REPO)),
          "target_sha256":G._sha256(target),"digest":str(arrays["content_digest"]),
          "roles":["triangle_vertex","p4_endpoint","p4_interior","star_center","star_leaf"],
          "valid":int(valid.sum()),"isolated":int((~valid).sum()),"coverage":float(valid.mean()),
          "bucket_stats":{str(b):{"rows":int((valid&(bucket==b)).sum()),"zero_sd_columns":int((sd[b]<=0).sum())} for b in range(maxb)}}
    (REPO/"results/research/issue386/role_targets_meta.json").write_text(json.dumps(meta,indent=1)+"\n")
    print(json.dumps(meta,indent=1))
if __name__=="__main__": main()
