"""Issue #769 alignment evidence: candidate SimRQ layer vs author SimVQ."""
from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import torch
import torch.nn as nn

REPO = Path(__file__).resolve().parents[3]
TREE = REPO / "stage2_RQ-VAE/reproduce/TIGER_2018_simrq_rq"
REF = REPO / "reprodce_data/code/SimVQ/taming/modules/vqvae/quantize.py"
OUT = REPO / "results/research/issue769"
EVIDENCE = REPO / "results/research/issue354/mechanism_evidence/TIGER_2018_simrq_rq/alignment"
OUT.mkdir(parents=True, exist_ok=True)
EVIDENCE.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(TREE))

from model.layers import RQLayer, SimVQLayer  # noqa: E402
from model.model import RQVAE  # noqa: E402
from losses.quantization import quantization_total  # noqa: E402


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def source_digest(tree: Path) -> str:
    digest = hashlib.sha256()
    files = sorted(p for p in tree.rglob("*.py")
                   if "__pycache__" not in p.parts and "tests" not in p.parts)
    config = tree / "config/train_config.json"
    if config.is_file():
        files.append(config)
    for p in files:
        digest.update(str(p.relative_to(tree)).encode()); digest.update(b"\0")
        digest.update(bytes.fromhex(sha(p)))
    return digest.hexdigest()


def err(a, b):
    return float((a.detach() - b.detach()).abs().max())


def behavior(name, reference, candidate, error, threshold=1e-6, passed=None):
    return {"name": name, "input": "same tensors, base, projection and upstream gradient",
            "reference": reference, "candidate": candidate,
            "max_abs_error": error, "threshold": threshold,
            "passed": bool(error <= threshold if passed is None else passed),
            "artifact": "results/research/issue769/alignment.npz"}


def main() -> int:
    torch.manual_seed(769)
    dim, K, B = 8, 8, 6
    spec = importlib.util.spec_from_file_location("author_simvq", REF)
    refmod = importlib.util.module_from_spec(spec); spec.loader.exec_module(refmod)
    ref = refmod.SimVQ(K, dim, beta=0.25, legacy=False)
    cand = SimVQLayer(K, dim, beta=0.25, sk_epsilon=-1.0, sk_iters=0)
    with torch.no_grad():
        base = torch.randn(K, dim) * dim ** -0.5
        proj_w = torch.randn(dim, dim) * 0.2
        proj_b = torch.randn(dim) * 0.1
        ref.embedding.weight.copy_(base)
        ref.embedding_proj.weight.copy_(proj_w)
        ref.embedding_proj.bias.copy_(proj_b)
        cand.embed.weight.copy_(base)
        cand.embed_proj.weight.copy_(proj_w)
        cand.embed_proj.bias.copy_(proj_b)
    behaviors, arrays = [], {}

    # Effective codebook.
    e = err(cand.get_code_embs(), ref.embedding_proj(ref.embedding.weight))
    behaviors.append(behavior("effective_codebook", "SimVQ.embedding_proj(embedding.weight)",
                              "SimVQLayer.get_code_embs", e))

    z = torch.randn(B, dim, requires_grad=True)
    zr = z.detach().clone().requires_grad_(True)
    q, parts, _, ids = cand(z)
    (rq, _, rids), breakdown = ref(zr.unsqueeze(-1).unsqueeze(-1))
    rq = rq.squeeze(-1).squeeze(-1)
    e = err(q, rq)
    arrays["zq_candidate"] = q.detach().numpy(); arrays["zq_reference"] = rq.detach().numpy()
    behaviors.append(behavior("ste_output", "SimVQ.forward z_q", "SimVQLayer.forward z_q", e))
    e = err(ids, rids.reshape(B))
    behaviors.append(behavior("selected_indices", "SimVQ.forward indices", "SimVQLayer.forward indices", e))
    total = quantization_total([parts], 0.25)
    loss_ref = breakdown.commitment
    e = err(total, loss_ref)
    arrays["loss_candidate"] = total.detach().numpy(); arrays["loss_reference"] = loss_ref.detach().numpy()
    behaviors.append(behavior("quantisation_loss_legacy_false", "SimVQ LossBreakdown.commitment",
                              "losses.quantization_total", e))

    up = torch.randn_like(q)
    (q * up).sum().add(total).backward()
    (rq * up).sum().add(loss_ref).backward()
    e = err(z.grad, zr.grad)
    arrays["z_grad_candidate"] = z.grad.detach().numpy(); arrays["z_grad_reference"] = zr.grad.detach().numpy()
    behaviors.append(behavior("input_vjp", "SimVQ backward", "SimVQLayer backward", e))
    e = err(cand.embed_proj.weight.grad, ref.embedding_proj.weight.grad)
    arrays["proj_w_grad_candidate"] = cand.embed_proj.weight.grad.detach().numpy()
    arrays["proj_w_grad_reference"] = ref.embedding_proj.weight.grad.detach().numpy()
    behaviors.append(behavior("projection_weight_grad", "SimVQ embedding_proj.weight.grad",
                              "SimVQLayer embed_proj.weight.grad", e))
    e = err(cand.embed_proj.bias.grad, ref.embedding_proj.bias.grad)
    arrays["proj_b_grad_candidate"] = cand.embed_proj.bias.grad.detach().numpy()
    arrays["proj_b_grad_reference"] = ref.embedding_proj.bias.grad.detach().numpy()
    behaviors.append(behavior("projection_bias_grad", "SimVQ embedding_proj.bias.grad",
                              "SimVQLayer embed_proj.bias.grad", e))
    no_grad = cand.embed.weight.grad is None and ref.embedding.weight.grad is None
    behaviors.append(behavior("frozen_base_grad_absent", "SimVQ frozen embedding",
                              "SimVQLayer frozen embed", 0.0, 0.0, passed=bool(no_grad)))

    # Three residual layers: candidate RQLayer vs three author SimVQ layers with
    # the same frozen bases and projections, hard argmin selection.
    torch.manual_seed(770)
    cfg = type("C", (), {})()
    cfg.codebook_num = 3; cfg.codebook_size = (K, K, K); cfg.codebook_dim = dim
    cfg.vq_type = "simrq"; cfg.beta = 0.25; cfg.sk_epsilon = 0.0; cfg.sk_iters = 0
    cfg.fix_code_embs = False
    rql = RQLayer(cfg)
    refs = [refmod.SimVQ(K, dim, beta=0.25, legacy=False) for _ in range(3)]
    for layer, r in zip(rql.vq_layers, refs):
        with torch.no_grad():
            r.embedding.weight.copy_(layer.embed.weight)
            r.embedding_proj.weight.copy_(layer.embed_proj.weight)
            r.embedding_proj.bias.copy_(layer.embed_proj.bias)
    z3 = torch.randn(B, dim, requires_grad=True)
    z3r = z3.detach().clone().requires_grad_(True)
    q3, parts3, _, ids3 = rql(z3)
    rres = z3r
    rsum = torch.zeros_like(z3r); rids = []
    for r in refs:
        (xq, _, ii), _ = r(rres.unsqueeze(-1).unsqueeze(-1))
        xq = xq.squeeze(-1).squeeze(-1)
        rsum = rsum + xq
        rres = rres - xq
        rids.append(ii.reshape(B))
    e = err(q3, rsum)
    arrays["three_layer_candidate"] = q3.detach().numpy()
    arrays["three_layer_reference"] = rsum.detach().numpy()
    behaviors.append(behavior("three_layer_residual_forward", "3x SimVQ residual loop",
                              "RQLayer simrq", e))
    e = err(ids3, torch.stack(rids, dim=-1))
    behaviors.append(behavior("three_layer_indices", "3x SimVQ indices", "RQLayer simrq", e))
    (q3 * up).sum().backward()
    (rsum * up).sum().backward()
    e = err(z3.grad, z3r.grad)
    behaviors.append(behavior("three_layer_input_vjp", "3x SimVQ backward", "RQLayer simrq backward", e))
    frozen_ok = all(layer.embed.weight.grad is None for layer in rql.vq_layers)
    behaviors.append(behavior("three_layer_frozen_base", "frozen base remains unchanged",
                              "RQLayer simrq", 0.0, 0.0, passed=bool(frozen_ok)))

    # Real model path.
    from types import SimpleNamespace
    mcfg = SimpleNamespace(hidden_sizes=(32, 16), codebook_num=3, codebook_size=(8, 8, 8),
                           codebook_dim=8, dropout=0.0, beta=0.25, vq_type="simrq",
                           ema_decay=0.99, sk_epsilon=0.003, sk_iters=5, fix_code_embs=False)
    model = RQVAE(mcfg, in_dim=16); model.train()
    emb = torch.randn(9, 16)
    out, parts_m, _, tok = model(emb)
    (out.square().mean() + quantization_total(parts_m, 0.25)).backward()
    real_ok = bool(torch.isfinite(out).all() and model.rq.vq_layers[0].embed.weight.grad is None)
    behaviors.append(behavior("real_model_forward_backward", "RQVAE decoder + SimVQ",
                              "model/model.py", 0.0, 0.0, passed=real_ok))
    model.eval()
    with torch.no_grad(): before = model.get_indices(emb)
    state = {k: v.clone() for k, v in model.state_dict().items()}
    other = RQVAE(mcfg, in_dim=16); other.load_state_dict(state); other.eval()
    with torch.no_grad(): after = other.get_indices(emb)
    e = float((before != after).sum())
    behaviors.append(behavior("real_reload_indices_identical", "state_dict reload -> get_indices",
                              "candidate get_indices", e, 0.0, passed=bool(e == 0)))

    np = __import__("numpy")
    np.savez_compressed(OUT / "alignment.npz", **arrays)
    evidence = {
        "candidate": {
            "tree": str(TREE.relative_to(REPO)),
            "commit": _git_head(TREE),
            "source_digest": source_digest(TREE),
            "config_sha256": sha(TREE / "config/train_config.json"),
            "config": json.loads((TREE / "config/train_config.json").read_text()),
        },
        "reference": {
            "id": "arXiv:2411.02038 / youngsheen/SimVQ@d8bd94d9::taming/modules/vqvae/quantize.py::SimVQ",
            "commit": "d8bd94d9ca30273c8bab1b4194d8e1dc0b9d3f70",
            "symbols": ["SimVQ", "embedding", "embedding_proj", "forward"],
            "artifacts": [
                {"path": "reprodce_data/code/SimVQ/taming/modules/vqvae/quantize.py",
                 "sha256": sha(REF)},
                {"path": "reprodce_data/md/14_SimVQ.md",
                 "sha256": sha(REPO / "reprodce_data/md/14_SimVQ.md")},
            ],
        },
        "verdict": "ALIGNED" if all(b["passed"] for b in behaviors) else "MISALIGNED",
        "alignment": {"path": "code", "behaviors": behaviors},
        "experiment_records": {},
        "checked_at": datetime.now(timezone.utc).isoformat(),
    }
    output = EVIDENCE / (f"{_git_head(TREE)[:12]}__{evidence['candidate']['config_sha256'][:12]}__d8bd94d9.json")
    output.write_text(json.dumps(evidence, indent=2) + "\n", encoding="utf-8")
    failed = [b["name"] for b in behaviors if not b["passed"]]
    print(json.dumps({"evidence": str(output), "verdict": evidence["verdict"],
                      "failures": failed, "behaviors": len(behaviors)}, indent=2))
    return 0 if not failed else 1


def _git_head(tree: Path) -> str:
    import subprocess
    try:
        return subprocess.check_output(["git", "-C", str(tree), "log", "-1", "--format=%H", "--", "."],
                                       text=True, stderr=subprocess.DEVNULL).strip() or _repo_head()
    except Exception:
        return _repo_head()


def _repo_head() -> str:
    import subprocess
    try:
        return subprocess.check_output(["git", "-C", str(REPO), "rev-parse", "HEAD"],
                                       text=True, stderr=subprocess.DEVNULL).strip()
    except Exception:
        return ""


if __name__ == "__main__":
    raise SystemExit(main())
