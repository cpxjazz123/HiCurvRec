"""Issue #721: R3 reconstruction chunks carry exact per-item gradient shares.

The checker compares 2+1 and 1+2 real R3 encoder/RQ/decoder chunks against one
batch, records the old 1/n_chunks bias, checks the frozen 4096/4096/1700 tail,
and verifies the unchanged per-chunk SC/PD path.
"""
from __future__ import annotations

import copy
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
BASE = "a30ca50253d46a66cbd54fcc86d5f5b684516c73"
sys.path.insert(0, str(TREE))
import r3  # noqa: E402
import train_rqvae  # noqa: E402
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
                           codebook_size=(4, 4, 4), codebook_dim=4,
                           dropout=0.0, beta=0.25, vq_type="vq", ema_decay=0.99,
                           fix_code_embs=False, sk_epsilon=0.003, sk_iters=50)


def reconstructed(model, batch):
    quantized, _, _, _ = model.rq(model.encoder(batch))
    return model.decoder(quantized)


def single(base, batch):
    model = copy.deepcopy(base)
    loss = F.mse_loss(reconstructed(model, batch), batch)
    loss.backward()
    grads = {n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None}
    return float(loss.detach()), grads


def chunks(base, batch, sizes, old=False):
    model = copy.deepcopy(base)
    total = sum(sizes)
    acc = None
    start = 0
    for size in sizes:
        chunk = batch[start:start + size]
        start += size
        loss = F.mse_loss(reconstructed(model, chunk), chunk)
        share = loss / len(sizes) if old else train_rqvae.r3_reconstruction_share(
            loss, chunk.shape[0], total)
        acc = share if acc is None else acc + share
        share.backward()
    grads = {n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None}
    return float(acc.detach()), grads


def maxdiff(a, b):
    return max(float((a[n] - b[n]).abs().max()) for n in a)


def chunk_behavior():
    torch.manual_seed(8)
    base = RQVAE(cfg(), in_dim=4).eval()
    batch = torch.tensor([[0.05, -0.10, 0.00, 0.02],
                          [1.00, -2.00, 0.50, 0.30],
                          [4.00, 3.00, -5.00, 2.00]])
    with torch.no_grad():
        item_mse = F.mse_loss(reconstructed(base, batch), batch,
                              reduction="none").mean(1).tolist()
    ref_loss, ref = single(base, batch)
    rows, max_err, old_err = [], 0.0, 0.0
    for sizes in ((2, 1), (1, 2)):
        got_loss, got = chunks(base, batch, sizes)
        old_loss, old = chunks(base, batch, sizes, old=True)
        err = max(abs(got_loss - ref_loss), maxdiff(got, ref))
        old = max(abs(old_loss - ref_loss), maxdiff(old, ref))
        rows.append(f"{'+'.join(map(str, sizes))}: new={err:.3e}, old={old:.3e}")
        max_err, old_err = max(max_err, err), max(old_err, old)
    full = float(train_rqvae.r3_reconstruction_share(torch.tensor(1.0, dtype=torch.float64), 4096, 9892))
    tail = float(train_rqvae.r3_reconstruction_share(torch.tensor(1.0, dtype=torch.float64), 1700, 9892))
    share_err = max(abs(full - 4096 / 9892), abs(tail - 1700 / 9892))
    return {
        "name": "unequal_chunk_reconstruction_share",
        "input": "3 non-uniform 4-D items (item MSE " +
                 ", ".join(f"{v:.3e}" for v in item_mse) +
                 "), 2+1 and 1+2 chunks through real R3 enc/RQ/dec",
        "reference": "one-batch F.mse_loss, all pre-clip parameter gradients, exact 4096/1700 of 9892 shares",
        "candidate": "; ".join(rows) + f"; full_share={full:.9f}, tail_share={tail:.9f}",
        "max_abs_error": max(max_err, share_err),
        "threshold": 1e-6,
        "passed": max_err <= 1e-6 and old_err > 1e-6 and share_err <= 1e-12,
        "old_rule_max_error": old_err,
    }


def equal_behavior():
    torch.manual_seed(9)
    base = RQVAE(cfg(), in_dim=4).eval()
    batch = torch.randn(4, 4)
    ref_loss, ref = single(base, batch)
    new_loss, new = chunks(base, batch, (2, 2))
    old_loss, old = chunks(base, batch, (2, 2), old=True)
    err = max(abs(new_loss - ref_loss), maxdiff(new, ref))
    old_err = max(abs(old_loss - ref_loss), maxdiff(old, ref))
    return {
        "name": "equal_chunks_unchanged",
        "input": "4 random 4-D items split 2+2",
        "reference": "single-batch reconstruction; old and new rules coincide",
        "candidate": f"new_error={err:.3e}; old_error={old_err:.3e}",
        "max_abs_error": max(err, old_err),
        "threshold": 1e-6,
        "passed": err <= 1e-6 and old_err <= 1e-6,
    }


def groups(cluster):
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
    return torch.log(torch.exp(-2.0 * (1.0 - sim[iu[0], iu[1]])).mean().clamp_min(1e-12))


def metric_path():
    torch.manual_seed(10)
    model = RQVAE(cfg(), in_dim=4).eval()
    batch = torch.randn(4, 4)
    chunks = (2, 2)
    metrics, tokens, start = [], [], 0
    for size in chunks:
        chunk = batch[start:start + size]
        start += size
        quantized, _, _, chunk_tokens = model.rq(model.encoder(chunk))
        metrics.append(float(model(chunk)[1].detach()))
        tokens.append(chunk_tokens)
    stacked = torch.cat(tokens, 0)
    full_tokens = model.get_indices(batch)
    expected = 0.0
    start = 0
    for size in chunks:
        chunk = batch[start:start + size]
        start += size
        quantized, _, _, chunk_tokens = model.rq(model.encoder(chunk))
        expected += float(r3.LAMBDA_METRIC * (
            -ref_sc(quantized, chunk_tokens) + ref_pd(chunk, chunk_tokens)))
    expected /= len(chunks)
    err = abs(sum(metrics) / len(chunks) - expected)
    return {
        "name": "same_split_sc_pd_unchanged",
        "input": "4 random items split 2+2; per-chunk SC/PD and hard labels",
        "reference": "independent full-SID tuple SC/PD per chunk, equal chunk mean",
        "candidate": f"metric error={err:.3e}; labels_equal={torch.equal(stacked, full_tokens)}; tokens={stacked.tolist()}",
        "max_abs_error": err,
        "threshold": 1e-7,
        "passed": err <= 1e-7 and torch.equal(stacked, full_tokens),
    }


def metric_gradient():
    torch.manual_seed(11)
    model = RQVAE(cfg(), in_dim=4).eval()
    ref_model = copy.deepcopy(model)
    batch = torch.tensor([[0.05, -0.10, 0.00, 0.02],
                          [1.00, -2.00, 0.50, 0.30],
                          [4.00, 3.00, -5.00, 2.00],
                          [2.00, 1.00, -1.00, 0.50]])
    sizes = (2, 2)
    loss = None
    start = 0
    for size in sizes:
        chunk = batch[start:start + size]
        start += size
        metric = model(chunk)[1]
        loss = metric if loss is None else loss + metric
    (loss / len(sizes)).backward()
    got = {n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None}

    ref_loss = None
    start = 0
    for size in sizes:
        chunk = batch[start:start + size]
        start += size
        quantized, _, _, tokens = ref_model.rq(ref_model.encoder(chunk))
        metric = r3.LAMBDA_METRIC * r3.metric_losses(quantized, chunk, tokens)
        ref_loss = metric if ref_loss is None else ref_loss + metric
    (ref_loss / len(sizes)).backward()
    ref = {n: p.grad.clone() for n, p in ref_model.named_parameters()
           if p.grad is not None}
    err = maxdiff(got, ref)
    return {
        "name": "same_split_sc_pd_gradient_contribution",
        "input": "4 non-uniform items split 2+2; real RQVAE.forward metric per chunk",
        "reference": "independent metric_losses(q,p,full-SID) per chunk, equal chunk mean",
        "candidate": f"gradient error={err:.3e}; params={len(got)}; "
                     f"encoder={sum(n.startswith('encoder.') for n in got)}, "
                     f"rq={sum(n.startswith('rq.') for n in got)}",
        "max_abs_error": err,
        "threshold": 1e-6,
        "passed": err <= 1e-6 and len(got) > 0,
    }


def suite():
    proc = subprocess.run([PY, "-m", "pytest", str(TEST_DIR.relative_to(REPO)), "-q"],
                          cwd=REPO, text=True, capture_output=True)
    tail = (proc.stdout + proc.stderr).strip().splitlines()[-1]
    return {
        "name": "candidate_r3_suite",
        "input": "full candidate suite including #717-#720 regressions",
        "reference": "all tests pass",
        "candidate": tail,
        "max_abs_error": 0.0,
        "threshold": 0.0,
        "passed": proc.returncode == 0,
    }


def main() -> None:
    changed = sorted(git("diff", "--name-only", BASE, "HEAD", "--",
                         "stage2_RQ-VAE/reproduce/TIGER_2018_r3_rq").splitlines())
    behaviors = [chunk_behavior(), equal_behavior(), metric_path(),
                 metric_gradient(), suite()]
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
            "equations": "section 3.5.1-3.5.3 equation (11): per-item reconstruction plus SC/PD",
        },
        "verdict": "ALIGNED" if all(b["passed"] for b in behaviors) else "MISALIGNED",
        "alignment": {"path": "paper", "behaviors": behaviors},
        "deviation": {},
        "gap": "",
        "changed_files": changed,
        "checked_at": datetime.now(timezone.utc).isoformat(),
    }
    target = REPO / ("results/research/issue354/mechanism_evidence/TIGER_2018_r3_rq/"
                     f"alignment/{commit[:12]}__noconfig__issue721.json")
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
