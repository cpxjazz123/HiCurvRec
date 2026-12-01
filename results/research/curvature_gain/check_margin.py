import sys
from pathlib import Path
from types import SimpleNamespace
import numpy as np, torch
REPO=Path('/fs04/ar57/wenyu/GeneRec')
tree=Path(sys.argv[1]); run=Path(sys.argv[2])
sys.path.insert(0,str(tree))
from model.model import RQVAE
import train_rqvae as T
emb=T.load_embeddings(T.EMBEDDING_FILE)
state=torch.load(run/'rqvae_best.pth',map_location='cpu',weights_only=False)['state_dict']
in_dim=state['encoder.mlp.1.weight'].shape[1]
if in_dim != emb.shape[1]:
    from curvature import CurvatureTarget
    emb=np.concatenate([emb, CurvatureTarget().features.astype(np.float32)],axis=1)
x=torch.from_numpy(emb)
model=RQVAE(SimpleNamespace(hidden_sizes=T.HIDDEN_SIZES,codebook_num=T.CODEBOOK_NUM,
 codebook_size=tuple(T.CODEBOOK_SIZE),codebook_dim=T.CODEBOOK_DIM,dropout=0.0,beta=T.BETA,
 vq_type=T.VQ_TYPE,ema_decay=T.EMA_DECAY,fix_code_embs=False,sk_epsilon=T.SK_EPSILON,
 sk_iters=T.SK_ITERS),in_dim=emb.shape[1])
model.load_state_dict(state); model.eval()
with torch.no_grad():
 enc=model.encoder(x); d=model.rq.vq_layers[0]._distances(enc)
 top=d.topk(2,dim=1,largest=False).values; m=(top[:,1]-top[:,0]).numpy()
 tokens=model.get_indices(x,infer_use_sk=False).numpy()
print({'l1_margin_mean':float(m.mean()),'l1_margin_median':float(np.median(m)),
 'l1_unique':int(len(set(tokens[:,0].tolist()))),
 'collision':float(1-len({tuple(r[:3]) for r in tokens})/len(tokens))})
