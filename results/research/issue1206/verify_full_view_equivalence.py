from pathlib import Path
import json
import sys
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from tools.research.motif_view_contract import verify_views_contract
from tools.stage5_runtime import target_worker as TW

cache = ROOT / "results/research/rq2_motif_predictive_value/rq2_dataset_cache.npz"
metadata = ROOT / "results/research/rq2_motif_predictive_value/rq2_dataset_metadata.json"
arrays, contract = verify_views_contract(cache, metadata)
views = [torch.as_tensor(np.asarray(arrays["view_full"], dtype=np.float32))]
valids = [torch.as_tensor(np.asarray(arrays["valid_full"], dtype=bool))]
torch.manual_seed(42)
plain = TW.Stage5ViewFusion(num_views=1, projection_normalize=False, residual_alpha=None)
normed = TW.Stage5ViewFusion(num_views=1, projection_normalize=True, residual_alpha=None)
normed.load_state_dict(plain.state_dict())
with torch.no_grad():
    y_plain, m_plain = plain(views, valids)
    y_norm, m_norm = normed(views, valids)
delta = (y_plain - y_norm).abs()
valid = m_plain.detach().numpy() & m_norm.detach().numpy()
dot = (y_plain[valid] * y_norm[valid]).sum(dim=-1)
cos = dot / ((y_plain[valid].norm(dim=-1) * y_norm[valid].norm(dim=-1)).clamp_min(1e-12))
report = {
    "schema": "genrec.issue1206.full_view_projection_normalization_equivalence/1",
    "canonical_cache": str(cache.relative_to(ROOT)),
    "canonical_cache_sha256": contract.get("cache_file_sha256"),
    "full_view_shape": list(arrays["view_full"].shape),
    "valid_rows": int(valid.sum()),
    "same_valid_mask": bool(torch.equal(m_plain, m_norm)),
    "max_abs_diff": float(delta.max().item()),
    "mean_abs_diff": float(delta[valid].mean().item()),
    "min_cosine": float(cos.min().item()),
    "mean_cosine": float(cos.mean().item()),
    "bitwise_equal": bool(torch.equal(y_plain, y_norm)),
    "note": "Single-view final unit normalization makes post-projection normalization mathematically equivalent for nonzero projected vectors; differences are floating normalization roundoff only.",
}
out = ROOT / "results/research/issue1206/full_view_equivalence.json"
out.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
print(json.dumps(report, indent=2, sort_keys=True))
