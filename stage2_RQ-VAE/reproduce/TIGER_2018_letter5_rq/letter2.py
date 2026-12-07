"""LETTER (arXiv:2405.07314v3): collaborative InfoNCE + constrained-clustering diversity.

Collaborative alignment follows paper Eq. (3) and the author's
``rqvae.py::CF_loss``: the quantised 32-d representation is embedded into the
64-d CF space with a fixed seeded orthonormal map (a dimension adaptation only,
norm preserving), and the batch cross-entropy uses the raw inner product, with
no cosine normalisation and no temperature.

Diversity follows paper Eq. (4) and ``vq.py::diversity_loss_main_entry``: a
capacity-constrained k-means partitions each codebook, each item looks up the
cluster of its selected codeword, a seeded same-cluster codeword (never the
selected one) is the positive target, and the selected codeword itself is scored
against the full codebook with the self codeword masked.  The loss is a function
of the codebook only: as in the author code it is computed from
``embedding(indices)`` before the straight-through replacement, so no gradient
reaches the encoder residual.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

COEFF_COLLAB = 0.01
COEFF_DIV = 0.0001
COLLAB = "results/research/issue354/collab_354.npz"
SEED = 42

CLUSTERS = 10          # reference: 10 clusters over the codebook for the diversity labels
KMEANS_ITERS = 10


def _labels_constrained(x, centers, size_min, size_max):
    """Exact capacitated assignment via the author solver's min-cost-flow graph.

    Mirrors ``k_means_constrained``'s ``minimum_cost_flow_problem_graph`` +
    ``solve_min_cost_flow_graph``: X -> C' (cost = Euclidean distance x1000, cap 1 per edge),
    C' -> C (cap ``size_max``), C -> artificial (cap n), supplies give every cluster a demand
    of ``size_min`` and the artificial node the rest.
    """
    from ortools.graph.python.min_cost_flow import SimpleMinCostFlow

    n, _ = x.shape
    k = centers.shape[0]
    dist = np.sqrt(((x[:, None, :] - centers[None, :, :]) ** 2).sum(-1))
    x_ix = np.arange(n)
    c_dummy = np.arange(n, n + k)
    c_ix = np.arange(n + k, n + 2 * k)
    art = n + 2 * k
    grid = np.stack(np.meshgrid(x_ix, c_dummy, indexing="ij"), axis=-1).reshape(-1, 2)
    edges = np.concatenate([
        grid,
        np.stack([c_dummy, c_ix], axis=1),
        np.stack([c_ix, art * np.ones(k, dtype=np.int64)], axis=1),
    ]).astype(np.int32)
    costs = np.concatenate([np.around(dist.reshape(-1) * 1000, 0), np.zeros(2 * k)]).astype(np.int32)
    capacities = np.concatenate([np.ones(n * k), size_max * np.ones(k), n * np.ones(k)]).astype(np.int32)
    supplies = np.concatenate([np.ones(n), np.zeros(k), -size_min * np.ones(k),
                               [-(n - k * size_min)]]).astype(np.int32)
    flow = SimpleMinCostFlow()
    flow.add_arcs_with_capacity_and_unit_cost(edges[:, 0], edges[:, 1], capacities, costs)
    for node, supply in enumerate(supplies):
        flow.set_node_supply(int(node), int(supply))
    if flow.solve() != flow.OPTIMAL:
        raise RuntimeError("capacitated assignment has no feasible min-cost flow")
    assignment = np.array([flow.flow(i) for i in range(n * k)]).reshape(n, k)
    return assignment.argmax(axis=1)


def _k_init(x, n_clusters, rs, x_squared_norms):
    """The package's vendored k-means++ initialisation (``_k_init``), RNG order preserved."""
    n_samples, n_features = x.shape
    n_local_trials = 2 + int(np.log(n_clusters))
    centers = np.empty((n_clusters, n_features), dtype=x.dtype)
    idx = rs.randint(0, n_samples)
    centers[0] = x[idx]
    closest = ((x - centers[0]) ** 2).sum(1)
    current_pot = closest.sum()
    for c in range(1, n_clusters):
        rand_vals = rs.random_sample(n_local_trials) * current_pot
        candidate_ids = np.searchsorted(np.cumsum(closest), rand_vals)
        candidate_ids = np.where(candidate_ids < n_samples, candidate_ids, n_samples - 1)
        candidate_dist = ((x[candidate_ids][:, None, :] - x[None, :, :]) ** 2).sum(-1)
        np.minimum(closest, candidate_dist, out=candidate_dist)
        candidates_pot = candidate_dist.sum(axis=1)
        best = int(np.argmin(candidates_pot))
        current_pot = candidates_pot[best]
        closest = candidate_dist[best]
        centers[c] = x[candidate_ids[best]]
    return centers


def _single_constrained_run(x, n_clusters, size_min, size_max, seed, max_iter=10, tol=1e-4):
    """One k-means-constrained run: k-means++ init, capacitated min-cost-flow Lloyd, tol stop."""
    rs = np.random.RandomState(seed)
    centers = _k_init(x, n_clusters, rs, (x ** 2).sum(1))
    best_labels, best_inertia, best_centers = None, None, None
    shift_total = 0.0
    for _ in range(max_iter):
        centers_old = centers.copy()
        labels = _labels_constrained(x, centers, size_min, size_max)
        distances = ((x - centers[labels]) ** 2).sum(1)
        inertia = float(distances.sum())
        centers = np.stack([x[labels == c].mean(0) if (labels == c).any() else centers[c]
                            for c in range(n_clusters)])
        if best_inertia is None or inertia < best_inertia:
            best_labels, best_centers, best_inertia = labels.copy(), centers.copy(), inertia
        shift_total = float(((centers_old - centers) ** 2).sum())
        if shift_total <= tol:
            break
    if shift_total > 0:
        best_labels = _labels_constrained(x, best_centers, size_min, size_max)
    return best_centers, best_labels, best_inertia


def constrained_labels(codebook, n_clusters=CLUSTERS, seed=SEED):
    """The author's trainer.py::constrained_km solver, ported step for step.

    ``size_min = min(N // (2k), 10)``, ``size_max = 6k``, ``max_iter=10``, ``n_init=10``,
    ``n_jobs=10``: ten k-means++ initialisations drawn from ``RandomState(seed)``; each run
    uses the capacitated min-cost-flow assignment; the lowest-inertia run wins.
    """
    x = codebook.detach().cpu().double().numpy()
    n = int(x.shape[0])
    size_min = min(n // (n_clusters * 2), 10)
    size_max = n_clusters * 6
    rs = np.random.RandomState(seed)
    seeds = rs.randint(np.iinfo(np.int32).max, size=10)
    best = None
    for run_seed in seeds:
        centers, labels, inertia = _single_constrained_run(x, n_clusters, size_min, size_max,
                                                           int(run_seed))
        if best is None or inertia < best[2]:
            best = (centers, labels, inertia)
    return best[1].astype(np.int64)


def eq4_diversity(x_q, indices, codebook, labels, rng):
    """LETTER Eq. (4): same-cluster codeword contrastive cross-entropy with the self codeword masked."""
    n_codes = int(codebook.shape[0])
    pos = []
    for i in indices.detach().cpu().tolist():
        members = np.nonzero(labels == labels[i])[0]
        others = [int(m) for m in members if int(m) != int(i)]
        if not others:
            raise ValueError("same-cluster positive needs at least two codewords in the cluster")
        pos.append(others[int(rng.integers(len(others)))])
    y = torch.tensor(pos, device=x_q.device, dtype=torch.long)
    logits = x_q @ codebook.t()
    mask = torch.zeros_like(logits)
    mask[torch.arange(len(indices), device=x_q.device), indices] = 1e12
    return F.cross_entropy(logits - mask, y)


def collab_loss(q: torch.Tensor, cf: torch.Tensor, proj: torch.Tensor) -> torch.Tensor:
    """Paper Eq. (3) / author ``rqvae.py::CF_loss``.

    ``proj`` (d_cf x d_q) has orthonormal columns, so embedding the quantised
    vector into the CF dimension preserves its norm; the logits are the raw
    inner product with the batch CF embeddings.
    """
    p = q @ proj.t()
    logits = p @ cf.t()
    return F.cross_entropy(logits, torch.arange(len(q), device=q.device))


def level_diversity(residual: torch.Tensor, layer, indices: torch.Tensor,
                    labels, rng) -> torch.Tensor:
    """Paper Eq. (4) at the author's placement (pre-STE, codeword only)."""
    del residual  # kept in the signature to mirror the per-level residual input
    codeword = layer.embed(indices)
    return eq4_diversity(codeword, indices, layer.embed.weight, labels, rng)


def overlap_rate(
    codebook: torch.Tensor, prior: torch.Tensor, sigma2: float
) -> torch.Tensor:
    """Codebook overlap O_pi = sum_ij pi_i pi_j exp(-||c_i-c_j||^2/(4 sigma^2)).

    Same project-wide diagnostic definition used by the DRQ-family evidence;
    LETTER does not define a codebook-overlap metric, so the sentinel records
    the definition and sigma2 explicitly.
    """
    centers = codebook.detach().to("cpu").double()
    probabilities = prior.detach().to("cpu").double()
    distances = (centers[:, None, :] - centers[None, :, :]).pow(2).sum(-1)
    kernel = torch.exp(-distances / (4.0 * float(sigma2)))
    return (probabilities[:, None] * probabilities[None, :] * kernel).sum()


def effective_codebook_size(
    codebook: torch.Tensor, prior: torch.Tensor, sigma2: float
) -> torch.Tensor:
    """K_eff = 1 / O_pi."""
    return 1.0 / overlap_rate(codebook, prior, sigma2)


def codebook_diagnostics(
    tokens: torch.Tensor,
    codebooks,
    sigma2: float = 1.0,
) -> dict:
    """Per-level occupancy, perplexity and O_pi / K_eff for the sentinel."""
    if tokens.dim() != 2:
        raise ValueError("tokens must be a (items, levels) integer matrix")
    codebooks = list(codebooks)
    if tokens.shape[1] != len(codebooks):
        raise ValueError("one codebook per token level is required")
    levels = []
    for level, codebook in enumerate(codebooks):
        row = tokens[:, level].detach().to("cpu")
        if row.numel() == 0:
            raise ValueError("codebook diagnostics need at least one token")
        counts = torch.bincount(row, minlength=int(codebook.shape[0])).double()
        prior = counts / counts.sum()
        entropy = -(prior[prior > 0] * prior[prior > 0].log()).sum()
        overlap = overlap_rate(codebook, prior, sigma2)
        levels.append({
            "level": level,
            "used_codes": int((counts > 0).sum()),
            "perplexity": float(entropy.exp()),
            "O_pi": float(overlap),
            "K_eff": float(effective_codebook_size(codebook, prior, sigma2)),
        })
    return {"sigma2": float(sigma2), "levels": levels}


class LetterAux:
    def __init__(self, repo_root, arm, embeddings, device, world_size, rank):
        self.repo_root = Path(repo_root)
        self.device = device
        self.world_size = int(world_size)
        self.rank = int(rank)
        collab = np.load(self.repo_root / COLLAB)
        self.collab = torch.from_numpy(collab["z"].astype(np.float32)).to(device)
        # Fixed dimension adaptation 32 -> 64 (the frozen teacher is 64-d): a seeded
        # orthonormal projection with no gradient. The co-alignment objective reaches the
        # quantised path through q; the projection itself is not a trainable parameter and
        # never needs an optimizer.
        gen = torch.Generator().manual_seed(SEED)
        basis = torch.randn(self.collab.shape[1], 32, generator=gen)
        q_basis, _ = torch.linalg.qr(basis)            # 64 x 32 orthonormal columns
        self.proj_weight = q_basis.to(device)          # 64 x 32
        self.rng = np.random.default_rng(SEED)
        self.cursor = 0
        self._labels: dict[int, np.ndarray] = {}
        self._labels_epoch: int | None = None
        self.last = {"collab": 0.0, "div": 0.0}

    @staticmethod
    def level_residuals(raw_module, z: torch.Tensor):
        """Residual input to every level, mirroring RQLayer.forward (STE retained in the values)."""
        residuals = []
        r = z
        for layer in raw_module.rq.vq_layers:
            residuals.append(r)
            q, _, _, _ = layer(r, False)
            r = r - q
        return residuals

    def _labels_for(self, layer):
        return self._labels[id(layer)]

    def _refresh_labels(self, raw_module):
        """Re-cluster every level from the current codebook at the epoch entry."""
        self._labels = {id(layer): constrained_labels(layer.embed.weight)
                        for layer in raw_module.rq.vq_layers}

    def auxiliary_loss(self, raw_module, item_ids, quantized, tokens, epoch=None):
        """LETTER's two terms for this exact training micro-batch and RQ forward.

        ``quantized`` and ``tokens`` are the inputs' own cumulative quantised
        vector and per-level hard indices.  Eq. (3) pairs ``quantized`` with the
        CF rows of ``item_ids``; Eq. (4) scores each level's selected codeword
        (pre-STE) against a same-cluster codeword.  The returned scalar is the
        official weighted sum (alpha=0.01 CF, beta=0.0001 diversity); ``terms``
        carries the weighted addends used by the scale audit.
        """
        stats = {"collab": 0.0, "div": 0.0}
        if epoch is not None and self._labels_epoch != epoch:
            self._refresh_labels(raw_module)
            self._labels_epoch = epoch
        item_ids = item_ids.to(self.device, dtype=torch.long)
        collab = collab_loss(quantized, self.collab[item_ids], self.proj_weight)
        div = 0.0
        for level, layer in enumerate(raw_module.rq.vq_layers):
            key = id(layer)
            if key not in self._labels:
                self._labels[key] = constrained_labels(layer.embed.weight)
            div = div + level_diversity(None, layer, tokens[:, level],
                                        self._labels[key], self.rng)
        div_loss = div / len(raw_module.rq.vq_layers)
        terms = {"collab": COEFF_COLLAB * collab, "div": COEFF_DIV * div_loss}
        loss = terms["collab"] + terms["div"]
        stats = {"collab": float(collab.detach()), "div": float(div_loss.detach())}
        self.last = stats
        return loss, stats, terms

    def checkpoint_state(self):
        return {"letter2_proj": self.proj_weight.detach().cpu()}

    def identity(self):
        return {"collab_sha256": hashlib.sha256((self.repo_root / COLLAB).read_bytes()).hexdigest(),
                "coeff_collab": COEFF_COLLAB, "coeff_div": COEFF_DIV, "temperature": 1.0,
                "alignment": "raw-inner-product CE (LETTER Eq. 3) on the quantised representation through a fixed seeded 32->64 orthonormal projection",
                "diversity": "LETTER Eq. 4: per-epoch capacity-constrained codebook clustering + seeded same-cluster codeword contrastive CE", "clusters": CLUSTERS, "kmeans_iters": KMEANS_ITERS}
