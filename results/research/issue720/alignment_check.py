"""Issue #720: R3 SC/PD group by the full three-code SID.

The checker uses the four-item first-code collision, a third-code-only split,
independent tuple grouping, real RQVAE.forward wiring, and q/p gradients.
"""
from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn.functional as F

REPO = Path(__file__).resolve().parents[3]
TREE = REPO / "stage2_RQ-VAE/reproduce/TIGER_2018_r3_rq"
TEST_DIR = TREE / "tests"
PY = "/home/wlia0047/ar57_scratch/wenyu/genrec_env_v2/bin/python3.9"
BASE = "a3734ebbebcff0a72c9d944bd073c9ce41b8051f"
sys.path.insert(0, str(TREE))
import r3  # noqa: E402
from model import RQVAE  # noqa: E402


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def source_digest(tree: Path) -> str:
    digest = hashlib.sha256()
    for path in sorted(p for p in tree.rglob("*.py")
                       if "__pycache__" not in p.parts and "tests" not in p.parts):
        digest.update(str(path.relative_to(tree)).encode("utf-8"))
        digest.update(b"\0")
        digest.update(bytes.fromhex(sha256(path)))
    return digest.hexdigest()


def git(*args: str) -> str:
    return subprocess.check_output(["git", "-C", str(REPO), *args], text=True).strip()


def cfg():
    return SimpleNamespace(hidden_sizes=(8,), codebook_num=3,
                           codebook_size=(4, 4, 4), codebook_dim=2,
                           dropout=0.0, beta=0.25, vq_type="vq", ema_decay=0.99,
                           fix_code_embs=False, sk_epsilon=0.003, sk_iters=50)


def groups(cluster):
    if cluster.dim() == 1:
        return [cluster == value for value in torch.unique(cluster).tolist()]
    return [((cluster == value).all(dim=1)) for value in torch.unique(cluster, dim=0)]


def ref_sc(q, cluster):
    total = q.new_zeros(())
    used = 0
    for members in groups(cluster):
        count = int(members.sum())
        if count < 2:
            continue
        block = F.normalize(q[members], dim=-1)
        sim = block @ block.t()
        total = total + (sim.sum() - sim.diag().sum()) / (count * count - count)
        used += 1
    return total / used if used else q.new_zeros(())


def ref_pd(p, cluster):
    centroids = []
    for members in groups(cluster):
        if int(members.sum()) == 0:
            continue
        centroids.append(F.normalize(p[members].mean(0), dim=-1))
    if len(centroids) < 2:
        return p.new_zeros(())
    c = torch.stack(centroids)
    sim = c @ c.t()
    iu = torch.triu_indices(len(centroids), len(centroids), offset=1)
    values = torch.exp(-2.0 * (1.0 - sim[iu[0], iu[1]]))
    return torch.log(values.mean().clamp_min(1e-12))


def collision():
    q = torch.tensor([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0], [0.0, 1.0]],
                     dtype=torch.float64)
    p = q.clone()
    sids = torch.tensor([[3, 1, 0], [3, 1, 0], [3, 2, 0], [3, 2, 0]])
    full_sc = float(r3.semantic_cohesion(q, sids))
    full_pd = float(r3.preference_discrimination(p, sids))
    old_sc = float(r3.semantic_cohesion(q, sids[:, 0]))
    old_pd = float(r3.preference_discrimination(p, sids[:, 0]))
    loss = float(r3.metric_losses(q, p, sids))
    ref = float(-ref_sc(q, sids) + ref_pd(p, sids))
    return {
        "name": "first_code_collision_full_sid_split",
        "input": "SIDs (3,1,0)x2,(3,2,0)x2; two orthogonal directions within each full-SID cluster",
        "reference": "full-SID SC=1, PD=-2; old first-code SC=1/3, PD=0",
        "candidate": f"full_sc={full_sc:.12g}; full_pd={full_pd:.12g}; old_sc={old_sc:.12g}; old_pd={old_pd:.12g}; metric={loss:.12g}",
        "max_abs_error": max(abs(full_sc - 1), abs(full_pd + 2), abs(loss - ref)),
        "threshold": 1e-12,
        "passed": (abs(full_sc - 1) <= 1e-12 and abs(full_pd + 2) <= 1e-12
                   and abs(old_sc - 1 / 3) <= 1e-12 and abs(old_pd) <= 1e-12
                   and abs(loss - ref) <= 1e-12),
    }


def third_code():
    q = torch.tensor([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0], [0.0, 1.0]],
                     dtype=torch.float64)
    p = q.clone()
    sids = torch.tensor([[3, 1, 0], [3, 1, 0], [3, 1, 1], [3, 1, 1]])
    loss = float(r3.metric_losses(q, p, sids))
    ref = float(-ref_sc(q, sids) + ref_pd(p, sids))
    return {
        "name": "third_code_enters_cluster_key",
        "input": "three columns identical except the third code",
        "reference": "two full-SID clusters; metric equals independent tuple grouping",
        "candidate": f"sc={float(r3.semantic_cohesion(q, sids)):.12g}; pd={float(r3.preference_discrimination(p, sids)):.12g}; metric={loss:.12g}",
        "max_abs_error": abs(loss - ref),
        "threshold": 1e-12,
        "passed": abs(loss - ref) <= 1e-12,
    }


def gradients():
    q = torch.tensor([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0], [0.0, 1.0]],
                     dtype=torch.float64, requires_grad=True)
    p = q.detach().clone().requires_grad_(True)
    sids = torch.tensor([[3, 1, 0], [3, 1, 0], [3, 2, 0], [3, 2, 0]])
    loss = r3.metric_losses(q, p, sids)
    loss.backward()
    rq = q.detach().clone().requires_grad_(True)
    rp = p.detach().clone().requires_grad_(True)
    ref = -ref_sc(rq, sids) + ref_pd(rp, sids)
    ref.backward()
    err = max(float((q.grad - rq.grad).abs().max()), float((p.grad - rp.grad).abs().max()))
    return {
        "name": "sc_pd_gradients_full_sid",
        "input": "same four items and fixed hard SID tuple table",
        "reference": "independent tuple grouping; cluster indices non-differentiable",
        "candidate": f"q/p gradient error={err:.3e}",
        "max_abs_error": err,
        "threshold": 1e-12,
        "passed": err <= 1e-12,
    }


def real_forward():
    torch.manual_seed(7)
    model = RQVAE(cfg(), in_dim=2)
    x = torch.randn(12, 2)
    encoded = model.encoder(x)
    quantized, _, _, tokens = model.rq(encoded)
    reconstructed, metric, _, forward_tokens = model(x)
    expected = r3.LAMBDA_METRIC * (-ref_sc(quantized, tokens) + ref_pd(x, tokens))
    err = abs(float(metric) - float(expected))
    return {
        "name": "real_forward_passes_full_tokens",
        "input": "12 random 2-D items through RQVAE.forward and rq",
        "reference": "independent full-SID metric on the actual quantized vectors and tokens",
        "candidate": f"metric error={err:.3e}; tokens_equal={torch.equal(tokens, forward_tokens)}; shape={list(tokens.shape)}",
        "max_abs_error": err,
        "threshold": 1e-7,
        "passed": err <= 1e-7 and torch.equal(tokens, forward_tokens)
        and tokens.shape[1] == 3,
    }


def suite():
    proc = subprocess.run([PY, "-m", "pytest", str(TEST_DIR.relative_to(REPO)), "-q"],
                          cwd=REPO, text=True, capture_output=True)
    tail = (proc.stdout + proc.stderr).strip().splitlines()[-1]
    return {
        "name": "candidate_r3_suite",
        "input": "full candidate suite including #717/#718 regressions",
        "reference": "all tests pass",
        "candidate": tail,
        "max_abs_error": 0.0,
        "threshold": 0.0,
        "passed": proc.returncode == 0,
    }


def main() -> None:
    changed = sorted(git("diff", "--name-only", BASE, "HEAD", "--",
                         "stage2_RQ-VAE/reproduce/TIGER_2018_r3_rq").splitlines())
    behaviors = [collision(), third_code(), gradients(), real_forward(), suite()]
    commit = git("log", "-1", "--format=%H", "--", "stage2_RQ-VAE/reproduce/TIGER_2018_r3_rq")
    payload = {
        "candidate": {
            "arm": "TIGER_2018_r3_rq",
            "tree": "stage2_RQ-VAE/reproduce/TIGER_2018_r3_rq",
            "commit": commit,
            "source_digest": source_digest(TREE),
            "config_sha256": None,
            "config": {},
            "config_path": "",
        },
        "reference": {
            "id": "arXiv:2604.11440v3",
            "artifacts": [
                {"path": "reprodce_data/md/07_R3-VAE.md",
                 "sha256": sha256(REPO / "reprodce_data/md/07_R3-VAE.md")},
                {"path": "reprodce_data/SOURCES.md",
                 "sha256": sha256(REPO / "reprodce_data/SOURCES.md")},
            ],
            "equations": "section 3.3.3/3.4/3.5: SID is the three hard indices; SC/PD use SID clusters",
        },
        "verdict": "ALIGNED" if all(b["passed"] for b in behaviors) else "MISALIGNED",
        "alignment": {"path": "paper", "behaviors": behaviors},
        "deviation": {},
        "gap": "",
        "changed_files": changed,
        "checked_at": datetime.now(timezone.utc).isoformat(),
    }
    target = REPO / ("results/research/issue354/mechanism_evidence/TIGER_2018_r3_rq/"
                     f"alignment/{commit[:12]}__noconfig__issue720.json")
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(payload, indent=1) + "\n")
    print(f"commit={commit}")
    print(f"source_digest={payload['candidate']['source_digest']}")
    for b in behaviors:
        print(("PASS " if b["passed"] else "FAIL ") + b["name"] + ": " + str(b["candidate"]))
    print(f"verdict={payload['verdict']}")
    print(f"evidence={target.relative_to(REPO)}")


if __name__ == "__main__":
    main()
