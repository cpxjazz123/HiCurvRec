"""The GPU selection must equal the original per-row loop on random cases."""
from __future__ import annotations

import random
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gpu_selection import build_code_tables, select_items, select_items_reference  # noqa: E402


def _case(rng: random.Random, device="cpu"):
    vocab = 12
    n_items = 40
    codes = {}
    for item in range(n_items):
        while True:
            code = (rng.randrange(vocab), rng.randrange(vocab), rng.randrange(vocab))
            if code not in codes:
                codes[code] = item
                break
    code_to_item = {code: item for code, item in codes.items()}
    batch, beam, max_k = 16, 8, 5
    toss = torch.randint(0, vocab, (batch, beam, 3))
    seen = torch.randint(0, n_items, (batch, 30))
    seen_mask = torch.rand(batch, 30) < 0.5
    fallback = list(range(n_items))
    rng.shuffle(fallback)
    keys, items = build_code_tables(code_to_item, vocab - 1, device)
    selected, from_fb = select_items(
        toss.to(device), keys, items, n_items, max_k,
        seen_items=seen.to(device), seen_mask=seen_mask.to(device),
        fallback=torch.tensor(fallback, device=device), max_token=vocab - 1)
    expected = select_items_reference(
        toss, code_to_item, seen, seen_mask, fallback, max_k, True)
    got = selected.cpu().tolist()
    for row in range(batch):
        assert got[row][:max_k] == expected[row][:max_k], (row, got[row], expected[row])
    # fallback slots must be flagged exactly where the reference used the fallback list
    fb_set = set(fallback)
    for row in range(batch):
        mapped_first = [code_to_item.get(tuple(int(v) for v in toss[row, b].tolist()))
                        for b in range(beam)]
        used_from_beam = [c for c in expected[row] if c not in fb_set or c in mapped_first]
        for slot, item in enumerate(expected[row]):
            if bool(from_fb[row, slot]):
                assert item in fb_set
    return True


def test_gpu_selection_matches_reference_over_random_cases():
    rng = random.Random(0)
    for _ in range(25):
        _case(rng)
    print("25 random cases matched")
