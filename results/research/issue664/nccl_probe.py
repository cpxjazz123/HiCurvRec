import os, sys, torch, torch.distributed as dist
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
os.environ.setdefault('NCCL_ALGO','Ring'); os.environ.setdefault('NCCL_PROTO','Simple')

dist.init_process_group('nccl')
rank=dist.get_rank(); local=int(os.environ.get('LOCAL_RANK',rank)); torch.cuda.set_device(local); torch.manual_seed(42+rank); torch.cuda.manual_seed_all(42+rank)
x=torch.arange(1,1025,dtype=torch.float32,device='cuda')*(rank+1)
dist.all_reduce(x,op=dist.ReduceOp.SUM)
if rank==0:
 torch.save(x.cpu(), sys.argv[1])
dist.destroy_process_group()
