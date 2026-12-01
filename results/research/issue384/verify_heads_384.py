"""Reload-verify the two issue #384 readouts."""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np, pandas as pd, torch
REPO=Path(__file__).resolve().parents[3]; TREE=REPO/"stage2_RQ-VAE"/"TIGER_2018_graphdiff_rq"
sys.path.insert(0,str(TREE))
import graphcoord as G
import train_rqvae as T
from model import RQVAE
def main():
    result=Path(sys.argv[1]); meta=json.loads((result/"graphcoord_heads.json").read_text())
    for key in ("final","diff"):
        if meta[key]["sha256"]!=T._sha256_file(result/Path(meta[key]["path"]).name): raise SystemExit(key+" hash")
    target=G.GraphTarget(meta["target_path"]); diff=G.GraphTarget(meta["diff_target_path"])
    if target.digest!=meta["target_digest"] or diff.digest!=meta["diff_target_digest"]: raise SystemExit("target binding")
    state=torch.load(result/"rqvae_best.pth",map_location="cpu",weights_only=False); state=state.get("state_dict",state)
    if T._state_dict_sha256(state)!=meta["rqvae_state_dict_sha256"]: raise SystemExit("checkpoint")
    emb=T.load_embeddings(T.EMBEDDING_FILE); ids=np.unique(pd.read_parquet(T.TRAIN_FILE)["target"].to_numpy(dtype=np.int64))
    dev=torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model=RQVAE(T._tokenizer_config(),in_dim=emb.shape[1]).to(dev); model.load_state_dict(state); model.eval()
    heads={}
    for key,dim in (("final",T.GRAPH_COORD_DIM),("diff",T.DIFF_COORD_DIM)):
        heads[key]=G.build_readout(T.CODEBOOK_DIM,dim).to(dev); heads[key].load_state_dict(torch.load(result/Path(meta[key]["path"]).name,map_location="cpu",weights_only=False)["state_dict"]); heads[key].eval()
    all_emb=torch.from_numpy(emb); it=torch.from_numpy(ids.astype(np.int64)).to(dev); batch=all_emb[it.cpu()].to(dev)
    c,v=target.tensors(dev); dc,dv=diff.tensors(dev)
    with torch.no_grad():
        _,_,_,_,q=model(batch,return_quantized=True)
        fl=G.graph_coordinate_loss(heads["final"],q,c[it],v[it]); dl=G.graph_coordinate_loss(heads["diff"],q,dc[it],dv[it])
        sw=dc[it].clone(); sw[0]+=1.0; ds=G.graph_coordinate_loss(heads["diff"],q,sw,dv[it])
        sf=c[it].clone(); sf[0]+=1.0; fs=G.graph_coordinate_loss(heads["final"],q,sf,v[it])
    rep={"final_head_sha256":meta["final"]["sha256"],"diff_head_sha256":meta["diff"]["sha256"],
         "rqvae_state_dict_sha256":meta["rqvae_state_dict_sha256"],"target_digest":target.digest,"diff_target_digest":diff.digest,
         "recorded":{"audit_final_loss":meta["audit_final_loss"],"audit_diff_loss":meta["audit_diff_loss"],"audit_final_swap_delta":meta["audit_final_swap_delta"],"audit_diff_swap_delta":meta["audit_diff_swap_delta"]},
         "recomputed":{"audit_final_loss":float(fl),"audit_diff_loss":float(dl),"audit_final_swap_delta":float(fs-fl),"audit_diff_swap_delta":float(ds-dl)}}
    rep["abs_diff"]={k:abs(rep["recomputed"][k]-rep["recorded"][k]) for k in rep["recorded"]}
    rep["status"]="PASS" if max(rep["abs_diff"].values())<=1e-5 else "FAIL"
    (Path(__file__).resolve().parent/"HEADS_VERIFY.json").write_text(json.dumps(rep,indent=1)+"\n")
    print(json.dumps(rep,indent=1))
    if rep["status"]!="PASS": raise SystemExit("verify failed")
if __name__=="__main__": main()
