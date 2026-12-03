"""Differential test: batched torch Moebius recurrence vs independent numpy reference."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

TREE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TREE))
import mobiusq as MQ  # noqa: E402
import mobius_reference as REF  # noqa: E402
from curvature import add_c, exp0, log0  # noqa: E402


def _torch_stack(z, codes, c):
    parts = MQ.split_parts(z)
    first = [MQ.tangent_compress(parts[d], c[d]) for d in range(MQ.PARTS)]
    points = [exp0(first[d], c[d]) for d in range(MQ.PARTS)]
    previous = None
    for level in range(3):
        u = first if level == 0 else [
            log0(add_c(-previous[d], points[d], c[d]), c[d]) for d in range(MQ.PARTS)]
        e_parts = MQ.split_parts(codes[level])
        q = [u[d] + (e_parts[d] - u[d]).detach() for d in range(MQ.PARTS)]
        step = [exp0(MQ.tangent_compress(q[d], c[d]), c[d]) for d in range(MQ.PARTS)]
        previous = step if level == 0 else [
            add_c(previous[d], step[d], c[d]) for d in range(MQ.PARTS)]
    return MQ.join_parts([log0(previous[d], c[d]) for d in range(MQ.PARTS)])


def test_reference_agrees_on_random_mixed_signed_curvature():
    rng = np.random.default_rng(511)
    for curvature in (np.array([-0.2, 0.0, 0.15, -0.05]),
                      np.array([0.25, -0.25, 0.1, 0.0]),
                      np.array([0.0, 0.0, 0.0, 0.0])):
        z = rng.normal(size=(3, 32))
        codes = [rng.normal(size=(3, 32)) for _ in range(3)]
        c = torch.as_tensor(curvature, dtype=torch.float64)
        actual = _torch_stack(torch.as_tensor(z, dtype=torch.float64),
                              [torch.as_tensor(e, dtype=torch.float64) for e in codes], c)
        for row in range(3):
            expected = REF.stack(z[row], [e[row] for e in codes], curvature)
            assert np.allclose(actual[row].detach().numpy(), expected, atol=1e-10), (curvature, row)


def test_reference_left_cancellation():
    rng = np.random.default_rng(512)
    z = rng.normal(size=32)
    c = np.array([-0.2, 0.0, 0.15, -0.05])
    parts = [z[d * 8:(d + 1) * 8] for d in range(4)]
    first = [REF.compress(parts[d], float(c[d])) for d in range(4)]
    points = [REF.exp0(first[d], float(c[d])) for d in range(4)]
    previous = None
    codes = []
    for level in range(3):
        u = first if level == 0 else [
            REF.log0(REF.add_c(-previous[d], points[d], float(c[d])), float(c[d]))
            for d in range(4)]
        codes.append(np.concatenate(u))
        step = [REF.exp0(REF.compress(u[d], float(c[d])), float(c[d])) for d in range(4)]
        previous = step if level == 0 else [
            REF.add_c(previous[d], step[d], float(c[d])) for d in range(4)]
    zhat = np.concatenate([REF.log0(previous[d], float(c[d])) for d in range(4)])
    assert np.allclose(zhat, np.concatenate(first), atol=1e-10)
