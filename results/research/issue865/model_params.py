"""Print the RQ-VAE parameter inventory for one tree (CPU only, no training)."""
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
TREE = Path(sys.argv[1]).resolve()
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(TREE))
import torch
import train_rqvae as T

model = T.RQVAE(T._tokenizer_config(), in_dim=768)
params = {name: list(p.shape) for name, p in model.named_parameters()}
total = sum(p.numel() for p in model.parameters())
x = torch.randn(4, 768)
with torch.no_grad():
    rec, qloss, unused, tokens = model(x)
print(json.dumps({"tree": str(TREE.relative_to(REPO)), "params": params, "total": total,
                  "forward": {"reconstructed": list(rec.shape), "tokens": list(tokens.shape)}}, indent=0))
