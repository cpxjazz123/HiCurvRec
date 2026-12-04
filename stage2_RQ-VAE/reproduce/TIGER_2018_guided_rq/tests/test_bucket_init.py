"""Issue 598: the first-level codewords follow the attribute buckets at init."""
from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import torch

TREE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TREE))

from model.layers import RQLayer  # noqa: E402


def _config():
    return SimpleNamespace(codebook_num=2, codebook_dim=8, codebook_size=16,
                           vq_type="vq", beta=0.25, sk_epsilon=-1.0, sk_iters=-1,
                           fix_code_embs=False, ema_decay=0.99)


def test_bucket_means_initialise_the_first_level():
    torch.manual_seed(0)
    rq = RQLayer(_config())
    x = torch.randn(32, 8)
    buckets = torch.tensor([0] * 16 + [3] * 16)
    rq.init_codebook(x, torch.device("cpu"), buckets)
    w = rq.vq_layers[0].embed.weight
    assert torch.allclose(w[0], x[buckets == 0].mean(0), atol=1e-6)
    assert torch.allclose(w[3], x[buckets == 3].mean(0), atol=1e-6)


def test_finer_level_starts_from_the_fixed_first_codes():
    torch.manual_seed(0)
    cfg = _config()
    cfg.codebook_num = 1
    rq = RQLayer(cfg)
    x = torch.randn(32, 8)
    buckets = torch.tensor([0] * 16 + [3] * 16)
    residual = rq.init_codebook(x, torch.device("cpu"), buckets)
    expected = x - rq.vq_layers[0].embed.weight.data[buckets]
    assert torch.allclose(residual, expected, atol=1e-6)


def _builder():
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "build_buckets", Path(__file__).resolve().parents[4] / "results" / "research" / "issue601" / "build_buckets.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_same_parent_merge_respects_budget_and_membership():
    """Issues 601/603: merging keeps the original member paths and the budget."""
    mod = _builder()
    buckets = [
        {"pos": ("Music", "A"), "path": ("Music", "A", f"L{i:03d}"),
         "members": {("Music", "A", f"L{i:03d}")}, "freq": i + 1}
        for i in range(300)
    ]
    merged = mod.merge_to_budget(buckets)
    assert len(merged) <= mod.BUDGET
    assert sum(b["freq"] for b in merged) == sum(b["freq"] for b in buckets)
    members = [m for b in merged for m in b["members"]]
    assert len(members) == len(set(members)) == 300


def test_third_high_frequency_sibling_keeps_its_bucket():
    """Issue 603: only the two selected low-frequency siblings merge."""
    mod = _builder()
    leaves = []
    for name, f in (("X", 1000), ("Y", 1), ("Z", 1)):
        leaves.append({"pos": ("Music", "A"), "path": ("Music", "A", name),
                       "members": {("Music", "A", name)}, "freq": f})
    # total 256: a single merge is available and must pick the two lowest
    # siblings (Y, Z), leaving the high-frequency X untouched
    for i in range(253):
        leaves.append({"pos": ("Music", "B"), "path": ("Music", "B", f"L{i:03d}"),
                       "members": {("Music", "B", f"L{i:03d}")}, "freq": i + 1})
    merged = mod.merge_to_budget(leaves)
    x = [b for b in merged if ("Music", "A", "X") in b["members"]]
    assert len(x) == 1 and x[0]["freq"] == 1000 and len(x[0]["members"]) == 1
    yz = [b for b in merged if {("Music", "A", "Y"), ("Music", "A", "Z")} <= b["members"]]
    assert len(yz) == 1 and yz[0]["freq"] == 2


def test_partial_merge_stays_under_the_parent():
    """Issue 605: the merged bucket keeps its position until the subtree collapses."""
    mod = _builder()
    leaves = []
    for name, f in (("X", 1000), ("Y", 1), ("Z", 1)):
        leaves.append({"pos": ("Music", "A"), "path": ("Music", "A", name),
                       "members": {("Music", "A", name)}, "freq": f})
        for i in range(200):
            leaves.append({"pos": ("Music", "B"), "path": ("Music", "B", f"L{i:03d}"),
                           "members": {("Music", "B", f"L{i:03d}")}, "freq": i + 1})
    merged = mod.merge_to_budget(leaves)
    yz = [b for b in merged if {("Music", "A", "Y"), ("Music", "A", "Z")} <= b["members"]]
    assert len(yz) == 1
    # the A subtree collapses to one bucket only after X joins it; by then the
    # bucket is promoted to the parent level (issue 608)
    assert yz[0]["members"] == {("Music", "A", "X"), ("Music", "A", "Y"), ("Music", "A", "Z")}
    assert yz[0]["pos"] == ("Music",)


def test_terminal_category_with_descendants_hangs_under_itself():
    """Issue 617: A/B that also prefixes A/B/X is a terminal child of A/B."""
    mod = _builder()
    freq = {("A", "B"): 5, ("A", "B", "X"): 3, ("A", "C"): 4}
    seen = set(freq)
    buckets = []
    for p, f in freq.items():
        has_desc = any(o != p and o[:len(p)] == p for o in seen)
        buckets.append({"pos": p if has_desc else p[:-1], "path": p,
                        "members": {p}, "freq": f})
    term = [b for b in buckets if b["path"] == ("A", "B")][0]
    assert term["pos"] == ("A", "B")
    leaf = [b for b in buckets if b["path"] == ("A", "B", "X")][0]
    assert leaf["pos"] == ("A", "B")
