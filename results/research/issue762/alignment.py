"""Issue #762 alignment evidence: candidate SDQ vs author quantizer.py."""
from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
import types
from datetime import datetime, timezone
from pathlib import Path

import torch
import torch.nn as nn

REPO = Path(__file__).resolve().parents[3]
TREE = REPO / "stage2_RQ-VAE/reproduce/TIGER_2018_sdq_rq"
REF_ROOT = REPO / "reprodce_data/code/SDQ"
OUT = REPO / "results/research/issue762"
EVIDENCE = REPO / "results/research/issue354/mechanism_evidence/TIGER_2018_sdq_rq/alignment"
OUT.mkdir(parents=True, exist_ok=True)
EVIDENCE.mkdir(parents=True, exist_ok=True)

# Stub the freerec package used only for author type annotations / graph helpers.
fre = types.ModuleType("freerec"); sys.modules["freerec"] = fre
data = types.ModuleType("freerec.data"); data.__path__ = []; sys.modules["freerec.data"] = data; fre.data = data
tags = types.ModuleType("freerec.data.tags"); tags.ID = "id"; tags.ITEM = "item"; tags.SEQUENCE = "seq"
sys.modules["freerec.data.tags"] = tags; data.tags = tags
datasets = types.ModuleType("freerec.data.datasets"); datasets.__path__ = []; sys.modules["freerec.data.datasets"] = datasets; data.datasets = datasets
base = types.ModuleType("freerec.data.datasets.base"); base.RecDataSet = object
sys.modules["freerec.data.datasets.base"] = base; datasets.base = base
graph = types.ModuleType("freerec.graph"); fre.graph = graph; sys.modules["freerec.graph"] = graph
fre.infoLogger = print
sys.path.insert(0, str(REF_ROOT))
sys.path.insert(0, str(TREE))

from quantizer import CodeBook as RefCodeBook, StructureDiffusionQuantizer as RefQuantizer  # noqa: E402
import model.sdq as cand  # noqa: E402
from model.model import RQVAE  # noqa: E402


def sha256(path: Path) -> str:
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
        digest.update(bytes.fromhex(sha256(p)))
    return digest.hexdigest()


def err(a, b):
    return float((a.detach() - b.detach()).abs().max())


def behaviour(name, reference, candidate, error, threshold=1e-6, passed=None,
              artifact="results/research/issue762/alignment.npz"):
    return {"name": name, "input": "same tensors, graph, weights and upstream gradient",
            "reference": reference, "candidate": candidate,
            "max_abs_error": error, "threshold": threshold,
            "passed": bool(error <= threshold if passed is None else passed),
            "artifact": artifact}


def main() -> int:
    torch.manual_seed(762)
    dim, K, levels, n = 8, 8, 3, 6
    arrays = {}
    behaviors = []
    features = torch.randn(12, dim)
    nodes = torch.arange(n)

    # Fixed graph: ring + self loops, then both implementations use the same
    # symmetric-normalised local subgraph.
    edge = []
    for i in range(12):
        edge.extend([(i, i), (i, (i + 1) % 12), ((i + 1) % 12, i)])
    edge_index = torch.tensor(edge, dtype=torch.long).t().contiguous()
    edge_weight = torch.ones(edge_index.shape[1])

    # Author-compatible symmetric normalisation for reset_local_graph.
    def to_normalized(edge_index, edge_weight=None, num_nodes=12, **kwargs):
        if edge_weight is None:
            edge_weight = torch.ones(edge_index.shape[1])
        row, col = edge_index
        deg = torch.zeros(num_nodes, dtype=edge_weight.dtype)
        deg.index_add_(0, row, edge_weight)
        inv = deg.clamp_min(1e-12).pow(-0.5)
        return edge_index, edge_weight * inv[row] * inv[col]

    graph.to_normalized = to_normalized
    graph.get_knn_graph = lambda *a, **k: (edge_index, edge_weight)
    graph.add_remaining_self_loops = lambda ei, ew, fill_value=1.0: (ei, ew)

    cand_rq = cand.SDQQuantizer([K] * levels, dim, features, beta=0.25,
                                sk_epsilons=[0.0, 0.0, 0.003], sk_iters=5)
    ref = RefQuantizer.__new__(RefQuantizer)
    nn.Module.__init__(ref)
    ref.codebooks = nn.ModuleList([RefCodeBook(K, dim) for _ in range(levels)])
    ref.sk_epsilons = [0.0, 0.0, 0.003]
    ref.sk_iters = 5
    ref.commit_weight = 0.25
    ref.solver = "dopri5"
    ref.edge_index = edge_index
    ref.edge_weight = edge_weight
    cand_rq.edge_index = edge_index
    cand_rq.edge_weight = edge_weight
    cand_rq.train(); ref.train()

    for a, b in zip(cand_rq.codebooks, ref.codebooks):
        b.weight.data.copy_(a.weight)

    # Author class method through the actual quantizer.py implementation.
    ref.reset_local_graph(nodes)
    cand_rq.reset_local_graph(nodes)
    e = err(cand_rq._local_edge_weight, ref._local_edge_weight)
    behaviors.append(behaviour(
        "reset_local_graph_normalisation", "quantizer.py::reset_local_graph",
        "model/sdq.py::SDQQuantizer.reset_local_graph", e))
    e = err(cand_rq._local_edge_index, ref._local_edge_index)
    behaviors.append(behaviour(
        "local_subgraph_edges", "quantizer.py::reset_local_graph",
        "model/sdq.py::SDQQuantizer.reset_local_graph", e))

    z = torch.randn(n, dim, requires_grad=True)
    t = torch.tensor([0.0, 2.0])
    e = err(cand_rq.diffusion_kernel(0.0, z), ref.diffusion_kernel(0.0, z))
    behaviors.append(behaviour(
        "diffusion_kernel", "quantizer.py::diffusion_kernel",
        "model/sdq.py::SDQQuantizer.diffusion_kernel", e))
    for name, tt in (("solve_forward", t), ("solve_reverse", torch.tensor([2.0, 0.0]))):
        got = cand_rq.solve(z, tt)
        want = ref.solve(z, tt)
        e = err(got, want)
        arrays[name + "_candidate"] = got.detach().numpy()
        arrays[name + "_reference"] = want.detach().numpy()
        behaviors.append(behaviour(name, "quantizer.py::solve", "model/sdq.py::SDQQuantizer.solve", e))

    # Full coarse-to-fine cycle and gradients, same initial codebooks.
    zc = torch.randn(n, dim, requires_grad=True)
    zr = zc.detach().clone().requires_grad_(True)
    up = torch.randn(n, dim)
    cout, closs, _, cids = cand_rq(zc, nodes)
    ref.reset_local_graph(nodes)
    rout, rloss, rids = ref(zr)
    e = err(cout, rout)
    arrays["forward_candidate"] = cout.detach().numpy()
    arrays["forward_reference"] = rout.detach().numpy()
    behaviors.append(behaviour(
        "coarse_to_fine_forward", "quantizer.py::StructureDiffusionQuantizer.forward",
        "model/sdq.py::SDQQuantizer.forward", e))
    e = err(cids, rids)
    behaviors.append(behaviour(
        "selected_code_indices", "quantizer.py::match", "model/sdq.py::SDQQuantizer.match", e))
    e = err(closs, rloss)
    behaviors.append(behaviour(
        "cumulative_quantisation_loss", "quantizer.py::commit/forward",
        "model/sdq.py::SDQQuantizer.commit/forward", e))
    (cout * up).sum().add(closs).backward()
    (rout * up).sum().add(rloss).backward()
    e = err(zc.grad, zr.grad)
    arrays["z_grad_candidate"] = zc.grad.detach().numpy()
    arrays["z_grad_reference"] = zr.grad.detach().numpy()
    behaviors.append(behaviour(
        "encoder_vjp", "quantizer.py::forward STE/commit",
        "model/sdq.py::SDQQuantizer.forward STE/commit", e))
    for level, (a, b) in enumerate(zip(cand_rq.codebooks, ref.codebooks)):
        e = err(a.weight.grad, b.weight.grad)
        arrays[f"codebook_grad_candidate_{level}"] = a.weight.grad.detach().numpy()
        arrays[f"codebook_grad_reference_{level}"] = b.weight.grad.detach().numpy()
        behaviors.append(behaviour(
            f"codebook_grad_level_{level}", "quantizer.py::CodeBook backward",
            "model/sdq.py::SDQCodeBook backward", e))

    # Real model path and checkpoint reload.
    cfg = types.SimpleNamespace(
        hidden_sizes=(32, 16), codebook_num=levels, codebook_size=tuple([K] * levels),
        codebook_dim=dim, dropout=0.0, beta=0.25, vq_type="sdq",
        ema_decay=0.99, sk_epsilon=0.003, sk_iters=5)
    model = RQVAE(cfg, in_dim=16, graph_features=torch.randn(12, 16))
    model.train()
    emb = torch.randn(6, 16)
    out, loss, _, _ = model(emb, nodes)
    (out.square().mean() + loss).backward()
    finite = bool(torch.isfinite(loss).item() and torch.isfinite(out).all().item())
    behaviors.append(behaviour(
        "real_model_forward_backward", "RQVAE decoder + SDQ quantizer",
        "stage2_RQ-VAE/reproduce/TIGER_2018_sdq_rq/model/model.py", 0.0, 0.0,
        passed=bool(finite)))
    model.eval()
    with torch.no_grad():
        before = model.get_indices(emb, nodes)
    state = {k: v.clone() for k, v in model.state_dict().items()}
    other = RQVAE(cfg, in_dim=16, graph_features=torch.randn(12, 16))
    other.load_state_dict(state); other.eval()
    with torch.no_grad():
        after = other.get_indices(emb, nodes)
    e = float((before != after).sum())
    behaviors.append(behaviour(
        "real_reload_indices_identical", "state_dict reload -> get_indices",
        "candidate get_indices/reload", e, 0.0, passed=bool(e == 0)))

    np = __import__("numpy")
    np.savez_compressed(OUT / "alignment.npz", **arrays)
    evidence = {
        "candidate": {
            "tree": str(TREE.relative_to(REPO)),
            "commit": _git_head(TREE),
            "source_digest": source_digest(TREE),
            "config_sha256": sha256(TREE / "config/train_config.json"),
            "config": json.loads((TREE / "config/train_config.json").read_text()),
        },
        "reference": {
            "id": "arXiv:2612.01219 / MTandHJ/SDQ@7c1eff47::quantizer.py",
            "commit": "7c1eff47dd398beb2061d56236104bed382adad1",
            "symbols": ["StructureDiffusionQuantizer", "diffusion_kernel", "solve",
                        "reset_local_graph", "match", "CodeBook"],
            "artifacts": [
                {"path": "reprodce_data/code/SDQ/quantizer.py",
                 "sha256": sha256(REF_ROOT / "quantizer.py")},
                {"path": "reprodce_data/code/SDQ/train_sdq_vae.py",
                 "sha256": sha256(REF_ROOT / "train_sdq_vae.py")},
                {"path": "reprodce_data/md/13_SDQ-VAE.md",
                 "sha256": sha256(REPO / "reprodce_data/md/13_SDQ-VAE.md")},
            ],
        },
        "verdict": "ALIGNED" if all(b["passed"] for b in behaviors) else "MISALIGNED",
        "alignment": {"path": "code", "behaviors": behaviors},
        "experiment_records": {},
        "checked_at": datetime.now(timezone.utc).isoformat(),
    }
    out = EVIDENCE / (f"{_git_head(TREE)[:12]}__{evidence['candidate']['config_sha256'][:12]}__7c1eff47.json")
    out.write_text(json.dumps(evidence, indent=2) + "\n", encoding="utf-8")
    failed = [b["name"] for b in behaviors if not b["passed"]]
    print(json.dumps({"evidence": str(out), "verdict": evidence["verdict"],
                      "failures": failed, "behaviors": len(behaviors)}, indent=2))
    return 0 if not failed else 1


def _git_head(tree: Path) -> str:
    import subprocess
    try:
        return subprocess.check_output(
            ["git", "-C", str(tree), "log", "-1", "--format=%H", "--", "."],
            text=True, stderr=subprocess.DEVNULL).strip() or _repo_head()
    except Exception:
        return _repo_head()


def _repo_head() -> str:
    import subprocess
    try:
        return subprocess.check_output(
            ["git", "-C", str(REPO), "rev-parse", "HEAD"], text=True,
            stderr=subprocess.DEVNULL).strip()
    except Exception:
        return ""


if __name__ == "__main__":
    raise SystemExit(main())
