"""Issue #290: the curvature-guided positive replacement for the r48k2 pair stream.

The r48k2 supervision is an in-batch contrastive over ``(seen_history[-1] -> target)`` pairs: the
diagonal is the observed successor, every other row's target is a candidate.  This module keeps the
pair count, the anchors and the loss tensor contract, and at a pre-registered fraction of the pairs
replaces the observed successor with the **sectional-curvature-guided positive candidate**:

  * the candidate must be a visible-graph neighbour of the anchor (a legal behavioural candidate),
    different from the anchor and from the observed successor;
  * it must match the observed successor's pre-registered cell — the common-neighbour bucket
    {1,2,3+} and the directed pattern of (anchor, item) in the visible directed graph — so the
    comparison is among comparable candidates (CURVATURE_STUDY.md);
  * among them the candidate with the **highest** mean sectional curvature over its common centres
    wins (the pre-registered HIGHER direction, the study AUC 0.692 CI [0.677, 0.705]);
  * no candidate with a defined curvature ⇒ fallback: the observed pair is kept untouched.

The curvature is read from the research artifact ``results/research/issue290/pair_kappa.npz``
(built from the frozen assets shards) and never enters the loss, weights, margin, distances, code
selection or embedding inputs.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import torch

N_ITEMS = 24587
CN_CAP = 3
REPLACEMENT_SEED = 42


def _repo_root() -> Path:
    here = Path(__file__).resolve()
    for candidate in (here, *here.parents):
        if all((candidate / marker).is_dir() for marker in ("stage2_RQ-VAE", "results", "stage1_GeneEmbedding")):
            return candidate
    raise FileNotFoundError("no repository root above curvature_pairs.py")


class CurvatureIndex:
    """The per-pair mean sectional curvature, the common-centre count and the graph features."""

    def __init__(self, repo: Path) -> None:
        self.repo = repo
        table = np.load(repo / 'results' / 'research' / 'issue290' / 'pair_kappa.npz')
        self.key = table['key'].astype(np.int64)
        self.cn = table['cn'].astype(np.int64)
        self.mean_curvature = table['mean_curvature'].astype(np.float64)
        order = np.argsort(self.key, kind='stable')
        self.key = self.key[order]
        self.cn = self.cn[order]
        self.mean_curvature = self.mean_curvature[order]
        import scipy.sparse as sp
        und = np.load(repo / 'assets' / 'train' / 'visible_undirected.npz')
        forward = np.load(repo / 'assets' / 'train' / 'visible_forward.npz')
        self.undirected = sp.csr_matrix((und['data'], und['indices'], und['indptr']),
                                        shape=tuple(und['shape']))
        self.forward = sp.csr_matrix((forward['data'], forward['indices'], forward['indptr']),
                                     shape=tuple(forward['shape']))
        self.degree = np.asarray(self.undirected.sum(axis=1)).ravel()
        positive = self.degree[self.degree > 0]
        self.degree_quantiles = np.quantile(positive, [0.25, 0.5, 0.75])
        self.digest = hashlib.sha256(
            table['mean_curvature'].tobytes() + table['key'].tobytes()
            + Path(repo / 'assets' / 'train' / 'visible_undirected.npz').read_bytes()
            + Path(repo / 'assets' / 'train' / 'visible_forward.npz').read_bytes()
            + Path(repo / 'results' / 'research' / 'issue290' / 'pair_kappa.npz').read_bytes()
        ).hexdigest()
        self.degree_bucket = np.digitize(self.degree, self.degree_quantiles)
        self._neighbours = [self.undirected.indices[self.undirected.indptr[i]:self.undirected.indptr[i + 1]]
                            for i in range(N_ITEMS)]

    def neighbours(self, item: int):
        return self._neighbours[int(item)]

    def pair_key(self, a: int, b: int) -> np.int64:
        lo, hi = (a, b) if a < b else (b, a)
        return np.int64(lo) * N_ITEMS + np.int64(hi)

    def pair_row(self, a: int, b: int) -> int:
        key = self.pair_key(a, b)
        pos = np.searchsorted(self.key, key)
        if pos >= len(self.key) or self.key[pos] != key:
            return -1
        return int(pos)

    def cell(self, anchor: int, item: int):
        row = self.pair_row(anchor, item)
        if row < 0:
            return None
        cn_bucket = min(int(self.cn[row]), CN_CAP)
        pattern = (int(self.forward[anchor, item] > 0), int(self.forward[item, anchor] > 0))
        return cn_bucket, pattern

    def curvature(self, anchor: int, item: int):
        row = self.pair_row(anchor, item)
        return None if row < 0 else float(self.mean_curvature[row])


def curvature_guided_pairs(frame, ratio: float, index: CurvatureIndex | None = None,
                           cache_dir=None):
    """Build the pair stream and (optionally) apply the pre-registered replacement.

    Returns ``(pairs_long_tensor, manifest)``; the replacement never changes the pair count, the
    anchors, or the tensor contract.
    """
    if not (0.0 <= ratio <= 1.0):
        raise ValueError("the replacement ratio must be inside [0, 1]")
    pairs: list[tuple[int, int]] = []
    for history, target in zip(frame['seen_history'].to_numpy(),
                               frame['target'].to_numpy(dtype=np.int64)):
        if history is None or len(history) == 0:
            continue
        pairs.append((int(history[-1]), int(target)))
    array = np.asarray(pairs, dtype=np.int64)
    manifest = {
        'requested_ratio': float(ratio),
        'pairs': int(array.shape[0]),
        'selected': 0, 'replaced': 0, 'fallback': 0,
        'actual_ratio': 0.0, 'distinct_candidates': 0,
        'cells_used': 0,
    }
    if ratio <= 0.0:
        return torch.from_numpy(array), manifest
    index = index or CurvatureIndex(_repo_root())
    cache = meta = None
    if cache_dir is not None:
        directory = Path(cache_dir)
        directory.mkdir(parents=True, exist_ok=True)
        digest = hashlib.sha256(array.tobytes() + np.float64(ratio).tobytes()
                                + bytes.fromhex(index.digest)).hexdigest()[:16]
        cache = directory / f'pairs_{ratio:.2f}_{digest}.npy'
        meta = directory / f'pairs_{ratio:.2f}_{digest}.json'
        if cache.is_file() and meta.is_file():
            return torch.from_numpy(np.load(cache)), json.loads(meta.read_text())
    rng = np.random.default_rng(REPLACEMENT_SEED)
    order = rng.permutation(array.shape[0])
    selected = order[: max(1, int(round(ratio * array.shape[0])))]
    replaced = 0
    fallback = 0
    candidates_used = []
    cells = set()
    for i in selected:
        anchor, target = int(array[i, 0]), int(array[i, 1])
        target_cell = index.cell(anchor, target)
        if target_cell is None:
            fallback += 1
            continue
        best = None
        best_curv = -np.inf
        for candidate in index.neighbours(anchor):
            candidate = int(candidate)
            if candidate == anchor or candidate == target:
                continue
            cell = index.cell(anchor, candidate)
            if cell != target_cell:
                continue
            curv = index.curvature(anchor, candidate)
            if curv is None:
                continue
            if curv > best_curv or (curv == best_curv and best is not None and candidate < best):
                best_curv = curv
                best = candidate
        if best is None:
            fallback += 1
            continue
        array[i, 1] = best
        replaced += 1
        candidates_used.append(best)
        cells.add(target_cell)
    manifest.update({
        'selected': int(len(selected)), 'replaced': int(replaced), 'fallback': int(fallback),
        'actual_ratio': float(replaced / max(len(selected), 1)),
        'distinct_candidates': int(len(set(candidates_used))),
        'cells_used': int(len(cells)),
        'replacement_seed': REPLACEMENT_SEED,
    })
    if cache is not None:
        np.save(cache, array)
        meta.write_text(json.dumps(manifest, indent=1) + '\n')
    return torch.from_numpy(array), manifest
