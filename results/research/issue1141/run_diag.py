from __future__ import annotations
import glob, hashlib, json, sys
from pathlib import Path
import numpy as np
import torch
from types import SimpleNamespace
ROOT = Path(__file__).resolve().parents[3]
TREE = ROOT / 'stage2_RQ-VAE' / 'TIGER_2018_graphrecip_v59_l1curv_rq'
sys.path.insert(0, str(TREE))
import l1curv as LC
from model import RQVAE

BASE = ROOT / 'results/stage2_RQ-VAE/TIGER_2018_graphrecip_k64_base_rq'
BASE_SID = BASE / 'item_sids.json'
TARGET = ROOT / 'results/research/issue956/graphrecip_k64_base_coords.npz'
EMB = ROOT / 'stage1_GeneEmbedding/output_2018/sentence_t5.npy'
GRAPH = ROOT.joinpath(*LC.GRAPH_REL)

def sha(p): 
 h=hashlib.sha256(); h.update(Path(p).read_bytes()); return h.hexdigest()

def extend(tokens, sizes):
 groups={}
 for item,row in enumerate(tokens.tolist()): groups.setdefault(tuple(int(v) for v in row),[]).append(item)
 offsets=np.cumsum([0,*sizes],dtype=np.int64); out=np.empty((len(tokens),tokens.shape[1]+1),dtype=np.int64)
 for row,items in groups.items():
  for occ,item in enumerate(items): out[item,:-1]=row; out[item,-1]=offsets[-1]+occ
 return out

def main():
 cfg=SimpleNamespace(hidden_sizes=(512,256,128),codebook_num=3,codebook_size=(256,256,256),codebook_dim=32,dropout=0.0,beta=0.25,vq_type='vq',ema_decay=0.99,fix_code_embs=False,sk_epsilon=0.003,sk_iters=50)
 emb=np.load(EMB).astype('float32')
 base_payload=json.loads(BASE_SID.read_text())
 base_l1=np.asarray([base_payload[str(i)][0] for i in range(len(base_payload))],dtype=np.int64)
 base_full=np.asarray([base_payload[str(i)] for i in range(len(base_payload))],dtype=np.int64)
 candidates=sorted(glob.glob(str(ROOT/'results/stage2_RQ-VAE/_runs/*/TIGER_2018_graphrecip_k64_base_rq/result/rqvae_best.pth')))
 chosen=None
 for p in candidates:
  d=torch.load(p,map_location='cpu',weights_only=False)
  m=RQVAE(cfg,in_dim=emb.shape[1]); m.load_state_dict(d['state_dict']); m.eval()
  with torch.no_grad():
   enc=m.encoder(torch.from_numpy(emb)).numpy()
   toks=m.get_indices(torch.from_numpy(emb),infer_use_sk=False).numpy()
  if np.array_equal(toks[:,0],base_l1):
   chosen=(p,d,m,enc,toks); break
 if chosen is None: raise SystemExit('no Phase1 checkpoint reproduces base L1 labels')
 p,d,m,enc,toks=chosen
 cent=m.rq.vq_layers[0].get_code_embs().detach().cpu().numpy()
 graph=LC.load_canonical_graph(ROOT); edges=LC.forman_edges(graph)
 diag=LC.diagnose(enc,cent,base_l1,edges,graph)
 # zero-curvature / eta=0 identity
 zero_edges=dict(edges); zero_edges['fhat']=np.zeros_like(edges['fhat']); zero_edges['affinity']=np.ones_like(edges['affinity']); zero_edges['cut_cost']=np.zeros_like(edges['cut_cost'])
 zero=LC.assign_l1(enc,cent,base_l1,zero_edges,eta=0.0)
 eta0=LC.assign_l1(enc,cent,base_l1,edges,eta=0.0)
 sid_zero=extend(np.column_stack([zero['labels'],toks[:,1],toks[:,2]]), [256,256,256])
 sid_eta0=extend(np.column_stack([eta0['labels'],toks[:,1],toks[:,2]]), [256,256,256])
 sid_new=extend(np.column_stack([diag['labels'],toks[:,1],toks[:,2]]), [256,256,256])
 out={
  'schema':'genrec.issue1141.l1curv_diagnostic/1',
  'graph_path':str(GRAPH.relative_to(ROOT)),'graph_sha256':sha(GRAPH),
  'target_path':str(TARGET.relative_to(ROOT)),'target_sha256':sha(TARGET),
  'base_sid_path':str(BASE_SID.relative_to(ROOT)),'base_sid_sha256':sha(BASE_SID),
  'checkpoint':str(Path(p).relative_to(ROOT)),'checkpoint_sha256':sha(p),
  'checkpoint_run_id':d.get('run_id'),
  'curvature':{'edges':edges['n_edges'],'scale':edges['scale'],'F_min':float(edges['curvature'].min()),'F_max':float(edges['curvature'].max()),'F_mean':float(edges['curvature'].mean()),'fhat_abs_mean':float(np.abs(edges['fhat']).mean()),'affinity_min':float(edges['affinity'].min()),'affinity_max':float(edges['affinity'].max()),'cut_cost_mean':float(edges['cut_cost'].mean())},
  'diagnostic':{k:v for k,v in diag.items() if k!='labels'},
  'zero_identity':{'eta0_array_equal':bool(np.array_equal(eta0['labels'],base_l1)),'all_zero_array_equal':bool(np.array_equal(zero['labels'],base_l1)),'sid_eta0_array_equal':bool(np.array_equal(sid_eta0,base_full)),'sid_zero_array_equal':bool(np.array_equal(sid_zero,base_full)),'new_sid_sha256':hashlib.sha256(sid_new.tobytes()).hexdigest()},
  'falsification':{'reassigned_gt_3pct':bool(diag['reassigned_fraction']>0.03),'cut_reduction_ge_5pct':bool(diag['cut_reduction']>=0.05)},
 }
 out['verdict']='WORTH_PILOT' if all(out['falsification'].values()) and diag['occupancy']['l1_unique']>=200 else 'NO_INFO'
 (ROOT/'results/research/issue1141/L1_CURV_DIAGNOSTIC.json').write_text(json.dumps(out,indent=2)+'\n')
 print(json.dumps({k:out[k] for k in ('curvature','diagnostic','falsification','verdict')},indent=2))
if __name__=='__main__': main()
