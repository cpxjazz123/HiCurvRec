"""Issue #632 mechanism alignment: the reconstruction rotation's VJP.

Checks, on the real tree code, that
  (a) RotationSTE.backward equals the autograd VJP of the author's expression
      e - 2(e.w)w + 2(e.u)qn, scaled by ||q||/(||e||+1e-6);
  (b) the hybrid decoder input keeps the exact hard Q value;
  (c) the per-level hard codes are untouched by the reconstruction change.
Writes a short report to the path given as argv[1].
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import torch

TREE = Path("stage2_RQ-VAE/reproduce/TIGER_2018_rot2_rq")
sys.path.insert(0, str(TREE))
from model.model import RQVAE  # noqa: E402
from model.rot import RotationSTE  # noqa: E402
import train_rqvae as entry  # noqa: E402


def author_vjp(e, q, grad):
    eps = 1e-6
    ed, qd = e.detach(), q.detach()
    ne, nq = ed.norm(dim=-1, keepdim=True), qd.norm(dim=-1, keepdim=True)
    u = ed / (ne + eps)
    qn = qd / (nq + eps)
    s = u + qn
    w = (s / s.norm(dim=-1, keepdim=True).clamp_min(torch.finfo(s.dtype).tiny)).detach()
    scale = nq / (ne + eps)
    g = grad - 2 * (grad * w).sum(-1, keepdim=True) * w
    g = g + 2 * (grad * qn).sum(-1, keepdim=True) * u
    return scale * g


def main() -> int:
    out = Path(sys.argv[1])
    torch.manual_seed(0)
    lines = ["# Issue #632 alignment: reconstruction rotation VJP", ""]

    # (a) custom VJP vs the author's expression
    e = torch.randn(4, 8, requires_grad=True)
    q = torch.randn(4, 8)
    grad = torch.randn(4, 8)
    RotationSTE.apply(e, q).backward(grad)
    custom = e.grad.clone()
    ref = author_vjp(e, q, grad)
    err = (custom - ref).abs().max().item()
    lines.append(f"- VJP vs author expression: max |diff| = {err:.3e} (pass={err < 1e-5})")

    # (b)/(c) real model: value identity and untouched hard codes
    config = entry._tokenizer_config()
    model = RQVAE(config, in_dim=768)
    entry.initialize_tiger_weights(model)
    x = torch.randn(16, 768)
    with torch.no_grad():
        encoded = model.encoder(x)
        quantized, _, _, tokens = model.rq(encoded)
        expected = model.decoder(quantized)
        reconstructed, _, _, tokens2 = model(x)
    value_err = (reconstructed - expected).abs().max().item()
    single = RotationSTE.apply(encoded, quantized.detach())
    term_err = (single + (quantized - quantized.detach()) - quantized).abs().max().item()
    lines.append(f"- decoder value == decoder(Q): max |diff| = {value_err:.3e} (pass={value_err < 1e-6})")
    lines.append(f"- zero-valued chain term keeps Q: max |diff| = {term_err:.3e} (pass={term_err < 1e-6})")
    lines.append(f"- hard codes unchanged by the reconstruction path: {torch.equal(tokens, tokens2)}")

    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    ok = err < 1e-5 and value_err < 1e-6 and term_err < 1e-6 and torch.equal(tokens, tokens2)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
