import hashlib,json,subprocess,sys
from pathlib import Path
import numpy as np,pandas as pd,torch
REPO=Path('.').resolve(); ARM='TIGER_2018_grisrq_rq'; SNAP=REPO/'results/stage2_RQ-VAE/_runs/stage2_7c35c1aff8d04c139f628e22bfb5364e'/ARM
RUN=SNAP/'result'; SID=RUN/'item_sids.json'; TRAIN=REPO/'results/stage0_build_parquet_2018/train.parquet'
sys.path.insert(0,str(SNAP/'src'))
import diagnostics,train_rqvae as t
from model.model import RQVAE
e=t.load_embeddings(t.EMBEDDING_FILE); dev=torch.device('cuda:0')
m=RQVAE(t._tokenizer_config(),in_dim=e.shape[1]).to(dev); m.load_state_dict(torch.load(RUN/'rqvae_best.pth',map_location=dev)['state_dict']); m.eval()
with torch.no_grad(): live=diagnostics.codebook_diagnostics(m,torch.from_numpy(e))
payload=json.loads(SID.read_text()); codes=np.asarray([payload[str(i)][:3] for i in range(len(payload))])
def H(c):
    _,n=np.unique(c,return_counts=True); p=n/n.sum(); return float(-(p*np.log2(p)).sum())
def C(ch,pa):
    n=len(ch); return float(sum((pa==k).sum()/n*H(ch[pa==k]) for k in np.unique(pa)))
h1,h2,h3=(H(codes[:,i]) for i in range(3)); h32=C(codes[:,2],codes[:,1]); triples=len(np.unique(codes,axis=0)); digest=hashlib.sha256(SID.read_bytes()).hexdigest()
q=json.loads(subprocess.run([sys.executable,'-m','tools.research.stage2.sid_quality',str(SID)],cwd=str(REPO),capture_output=True,text=True,check=True,env={'PYTHONPATH':str(REPO)}).stdout.strip().splitlines()[-1])
rec={'schema':'genrec.sid_layers/1','arm':ARM,'run_id':'stage2_7c35c1aff8d04c139f628e22bfb5364e','sid':{'path':str(SID),'sha256':digest},'sid_path':str(SID),'sid_sha256':digest,'train_input':str(TRAIN),'train_input_sha256':hashlib.sha256(TRAIN.read_bytes()).hexdigest(),'items':len(codes),'pairs':int(len(pd.read_parquet(TRAIN))),'l1_hard_er':1.0-float(np.bincount(codes[:,0]).max()/len(codes)),'l1_distinct':int(np.unique(codes[:,0]).size),'distinct_l2_prefixes':int(len(np.unique(codes[:,:2],axis=0))),'distinct_trigrams':int(triples),'distinct_full':int(len(np.unique(np.asarray([payload[str(i)] for i in range(len(codes))]),axis=0))),'l3_collision':float(1-triples/len(codes)),'l4_collision':0.0,'l1_pos_prefix_hit':None,'l1_neg_prefix_hit':None,'l3_refinement_gain_bits':float(h3-h32),'conditional_g3_bits':h32,'entropy_bits':{'L1':h1,'L2':h2,'L3':h3},'sid_quality':q,'codebook_diagnostics':live,'notes':'issue970 manual layer record; official checkpoint-exported SID'}
out=REPO/'results/stage2_RQ-VAE'/ARM/'stage2_metrics'; out.mkdir(parents=True,exist_ok=True); (out/(digest+'.json')).write_text(json.dumps(rec,indent=2,ensure_ascii=False)+"\n")
print(json.dumps({'sid_sha256':digest,'l3_collision':rec['l3_collision'],'l1_distinct':rec['l1_distinct'],'l2':rec['distinct_l2_prefixes'],'sid_quality':{k:q[k] for k in ('collision','quant_error','effective_rank')},'active':live['active_codes'],'K_eff':live['K_eff']},indent=1))
