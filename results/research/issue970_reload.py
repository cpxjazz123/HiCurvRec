import json,sys
from pathlib import Path
import numpy as np,torch
REPO=Path('.').resolve(); SNAP=REPO/'results/stage2_RQ-VAE/_runs/stage2_1d5bdf6bb0834843851040d9709cfcda/TIGER_2018_grisrq_rq'
sys.path.insert(0,str(SNAP/'src'))
import diagnostics, train_rqvae as t
from model.model import RQVAE
e=t.load_embeddings(t.EMBEDDING_FILE); dev=torch.device('cuda:0')
m=RQVAE(t._tokenizer_config(),in_dim=e.shape[1]).to(dev); ck=torch.load(SNAP/'result/rqvae_best.pth',map_location=dev); m.load_state_dict(ck['state_dict']); m.eval()
with torch.no_grad():
    live=diagnostics.codebook_diagnostics(m,torch.from_numpy(e))
    tok=m.get_indices(torch.from_numpy(e).to(dev)).cpu().numpy()
p=json.loads((SNAP/'result/item_sids.json').read_text()); off=np.asarray([p[str(i)][:3] for i in range(len(p))])
print(json.dumps({'active':live['active_codes'],'perplexity':live['perplexity'],'K_eff':live['K_eff'],'collision':live['collision'],'reload':int((tok!=off).any(1).sum()),'trainer_collision':ck.get('collision')},indent=1))
