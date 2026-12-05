import os, sys, torch, torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8'); os.environ.setdefault('NCCL_ALGO','Ring'); os.environ.setdefault('NCCL_PROTO','Simple')
torch.use_deterministic_algorithms(True); torch.set_float32_matmul_precision('highest')
dist.init_process_group('nccl'); rank=dist.get_rank(); torch.cuda.set_device(int(os.environ.get('LOCAL_RANK',rank)))
torch.manual_seed(42+rank); torch.cuda.manual_seed_all(42+rank)
m=DDP(torch.nn.Linear(128,128).cuda()); opt=torch.optim.AdamW(m.parameters(),lr=0.1)
x=torch.arange(1,1025,dtype=torch.float32,device='cuda').reshape(8,128); y=(x*0.5).reshape(8,128)
for _ in range(3):
 opt.zero_grad(set_to_none=True); loss=(m(x)-y).pow(2).mean(); loss.backward(); opt.step()
if rank==0: torch.save(m.module.weight.detach().cpu(), sys.argv[1])
dist.destroy_process_group()
