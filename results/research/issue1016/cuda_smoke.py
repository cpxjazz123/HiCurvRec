import sys
from pathlib import Path
from types import SimpleNamespace
import torch
TREE=Path(sys.argv[1]).resolve(); sys.path.insert(0,str(TREE))
from model import RQVAE
from graphcoord import build_readout, graph_coordinate_loss
assert torch.cuda.is_available()
dev=torch.device('cuda:0'); torch.manual_seed(42)
cfg=SimpleNamespace(hidden_sizes=(8,16),codebook_num=3,codebook_size=(8,8,8),codebook_dim=8,dropout=0.0,beta=0.25,vq_type='vq',ema_decay=0.99,fix_code_embs=False,sk_epsilon=0.003,sk_iters=50)
model=RQVAE(cfg,in_dim=8).to(dev); head=build_readout(8,8).to(dev)
x=torch.randn(32,8,generator=torch.Generator().manual_seed(42)).to(dev)
recon,quant,_,_,qz=model(x,return_quantized=True)
loss=recon.square().mean()+quant+graph_coordinate_loss(head,qz,torch.zeros(32,8,device=dev),torch.ones(32,dtype=torch.bool,device=dev),weight=0.02)
loss.backward()
assert any(p.grad is not None and torch.isfinite(p.grad).all() for p in head.parameters())
print('CUDA_SMOKE_OK')
