"""Path-A parity: CARD transform vs the author nu_rqvae.py functions."""
from __future__ import annotations

import importlib.util
import json
import sys
import types
from pathlib import Path

import torch
import torch.nn as nn

REPO = Path(__file__).resolve().parents[3]
TREE = REPO / "stage2_RQ-VAE/reproduce/TIGER_2018_card_rq"
AUTHOR = REPO / "reprodce_data/code/CARD/nu-rq-vae/models/nu_rqvae.py"
sys.path.insert(0, str(TREE))

from card import NonUniformTransform  # noqa: E402


class _StubLayer(nn.Module):
    def forward(self, x):
        return x


# The author file imports a package layout the uploaded CARD snapshot does not
# contain (rqvae4.models.*); only the transform methods are under test.
pkg = types.ModuleType("rqvae4")
models = types.ModuleType("rqvae4.models")
layers_mod = types.ModuleType("rqvae4.models.layers")
layers_mod.MLPLayers = lambda *a, **k: _StubLayer()
rq_mod = types.ModuleType("rqvae4.models.rq")
rq_mod.ResidualVectorQuantizer = lambda *a, **k: _StubLayer()
sys.modules.update({"rqvae4": pkg, "rqvae4.models": models,
                    "rqvae4.models.layers": layers_mod,
                    "rqvae4.models.rq": rq_mod})

spec = importlib.util.spec_from_file_location("author_nu_rqvae", AUTHOR)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
author = module.NURQVAE(in_dim=8, num_emb_list=[8, 8], e_dim=4, layers=[8],
                        kmeans_init=False)

torch.manual_seed(961)
ours = NonUniformTransform(4)
with torch.no_grad():
    ours.a_raw.uniform_(-0.5, 0.5)
    ours.b_raw.uniform_(-0.5, 0.5)
    author.a_raw.copy_(ours.a_raw)
    author.b_raw.copy_(ours.b_raw)
z = torch.randn(512, 4) * 1.3

with torch.no_grad():
    y_ours = ours(z)
    y_author = author._kuma_h(z)
    inv_ours = ours.inverse(y_ours)
    inv_author = author._kuma_h_inv(y_author)

# gradients through the transform parameters
a = ours.a_raw.clone().requires_grad_(True)
b = ours.b_raw.clone().requires_grad_(True)
ours.a_raw, ours.b_raw = nn.Parameter(a), nn.Parameter(b)
loss_ours = ours(z).sum()
g_ours = torch.autograd.grad(loss_ours, [ours.a_raw, ours.b_raw])

author.a_raw = nn.Parameter(a.detach().clone().requires_grad_(True))
author.b_raw = nn.Parameter(b.detach().clone().requires_grad_(True))
loss_author = author._kuma_h(z).sum()
g_author = torch.autograd.grad(loss_author, [author.a_raw, author.b_raw])

result = {
    "author_file": str(AUTHOR.relative_to(REPO)),
    "inputs": {"rows": int(z.shape[0]), "dim": int(z.shape[1]), "seed": 961},
    "forward_max_abs_error": float((y_ours - y_author).abs().max()),
    "inverse_max_abs_error": float((inv_ours - inv_author).abs().max()),
    "roundtrip_ours_max_abs_error": float((inv_ours - z).abs().max()),
    "roundtrip_author_max_abs_error": float((inv_author - z).abs().max()),
    "grad_a_max_abs_error": float((g_ours[0] - g_author[0]).abs().max()),
    "grad_b_max_abs_error": float((g_ours[1] - g_author[1]).abs().max()),
    "threshold": 1e-7,
}
result["passed"] = all(result[key] <= 1e-7 for key in
                       ("forward_max_abs_error", "inverse_max_abs_error",
                        "grad_a_max_abs_error", "grad_b_max_abs_error"))
out = REPO / "results/research/issue961/author_parity.json"
out.write_text(json.dumps(result, indent=2) + "\n")
print(json.dumps(result, indent=2))
if not result["passed"]:
    raise SystemExit(1)
