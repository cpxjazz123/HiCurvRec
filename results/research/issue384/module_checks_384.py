"""Issue #384 real-data checks for the diffusion-difference head."""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np, pandas as pd, torch
REPO=Path(__file__).resolve().parents[3]; TREE=REPO/"stage2_RQ-VAE"/"TIGER_2018_graphdiff_rq"
sys.path.insert(0,str(TREE))
import graphcoord as G
import train_rqvae as T
from model import RQVAE
OUT=Path(__file__).resolve().parent/"MODULE_CHECKS.json"; DEV=torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
def nz(t):
    if t is None: return False,0.0
    return bool(torch.isfinite(t).all()), float(t.abs().sum())
def main():
    T.set_seed(T.SEED); emb=T.load_embeddings(T.EMBEDDING_FILE); ids=np.unique(pd.read_parquet(T.TRAIN_FILE)["target"].to_numpy(dtype=np.int64))
    all_emb=torch.from_numpy(emb); model=RQVAE(T._tokenizer_config(),in_dim=emb.shape[1]).to(DEV); T.initialize_tiger_weights(model)
    with torch.no_grad(): model.init_codebook(all_emb[torch.from_numpy(ids)].to(DEV))
    target=G.GraphTarget(); coords,valid=target.tensors(DEV)
    diff=G.GraphTarget(REPO/"results"/"research"/"issue384"/"diff_coords.npz"); dc,dv=diff.tensors(DEV)
    hf=G.build_readout(T.CODEBOOK_DIM,T.GRAPH_COORD_DIM).to(DEV); hd=G.build_readout(T.CODEBOOK_DIM,T.DIFF_COORD_DIM).to(DEV)
    bid=torch.from_numpy(ids[:T.BATCH_SIZE_PER_RANK]).to(DEV); batch=all_emb[bid.cpu()].to(DEV)
    _,_,_,_,q=model(batch,return_quantized=True)
    lf=G.graph_coordinate_loss(hf,q,coords[bid],valid[bid]); ld=G.graph_coordinate_loss(hd,q,dc[bid],dv[bid]); (lf+ld).backward()
    fok,fsum=nz(hf.weight.grad); dok,dsum=nz(hd.weight.grad); eok,esum=nz(next(model.encoder.parameters()).grad)
    sw=dc[bid].clone(); sw[0]+=1.0
    lf2=G.graph_coordinate_loss(hf,q,coords[bid],valid[bid]); ld2=G.graph_coordinate_loss(hd,q,sw,dv[bid])
    iso=torch.from_numpy(np.where(~target.valid)[0].astype(np.int64)).to(DEV)
    model.zero_grad(set_to_none=True); hf.zero_grad(set_to_none=True); hd.zero_grad(set_to_none=True)
    _,_,_,_,iq=model(all_emb[iso.cpu()].to(DEV),return_quantized=True); il=G.graph_coordinate_loss(hf,iq,coords[iso],valid[iso]); il.backward(); iok,isum=nz(next(model.encoder.parameters()).grad)
    model.eval()
    with torch.no_grad(): tok=model.get_indices(all_emb.to(DEV),infer_use_sk=False).cpu().numpy()
    payload={"issue":384,"target_digest":target.digest,"diff_target_digest":diff.digest,"checks":{
      "final_head_grad":"PASS" if fok and fsum>0 else "FAIL","diff_head_grad":"PASS" if dok and dsum>0 else "FAIL",
      "encoder_grad":"PASS" if eok and esum>0 else "FAIL","swap_isolated":"PASS" if torch.equal(lf,lf2) and not torch.equal(ld,ld2) else "FAIL",
      "isolated_zero":"PASS" if iok and isum==0 else "FAIL"},
      "values":{"final":fsum,"diff":dsum,"encoder":esum},"occupancy":T.level_occupancy(tok)}
    OUT.write_text(json.dumps(payload,indent=1)); print(json.dumps(payload["checks"],indent=1))
    if any(v!="PASS" for v in payload["checks"].values()): raise SystemExit("failed")
if __name__=="__main__": main()
