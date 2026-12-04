"""Issue #219: P4 topology supervision that lands on the real quantizer.

The unit of supervision is a strict induced 4-node path A-B-C-D: the three path
edges (AB, BC, CD) must be ranked above the three non-edges (AC, BD, AD).  The
loss reads the *hard* prefixes the quantizer produced -- its value therefore
measures the SID that will actually be exported -- and moves them through a
straight-through proxy built from the same distance matrices the quantizer used:

    s_ST = s_hard + s_soft - s_soft.detach()

Forward is the hard indicator; backward flows into the encoder and the selected
codewords.  Prefix agreement of a pair at depth l is the product over levels
k <= l of P_k(i, j) = p_k(i) . p_k(j); its one-hot limit is exactly "the two
prefixes are equal", which the tests compare against the hard indicator.

Gain ceiling: any partition of {A,B,C,D} attains at most 2/3 (the {AB},{CD}
split).  The 3+1 partition attains 1/3 and a single class attains 0.  The margin
is 1/3 -- the best gain a non-ideal partition can reach -- not a tuned number.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F


def _repository_root() -> Path:
    """The repository root by marker, never by parent counting (CLAUDE.md 19b0)."""
    here = Path(__file__).resolve()
    for parent in here.parents:
        if ((parent / "stage2_RQ-VAE" / "baseline").is_dir()
                and (parent / "stage1_GeneEmbedding").is_dir()
                and (parent / "results").is_dir()):
            return parent
    raise RuntimeError("cannot locate the repository root above " + str(here))


REPO = _repository_root()
INSTANCES = REPO / "results" / "research" / "graphlet_roles" / "instances.npz"
GRAPH = REPO / "results" / "research" / "behavior_graph" / "graph.npz"

#: the five pre-registered arms of the issue
ARM_NO_AUX = "A"
ARM_EDGE = "B"
ARM_P4_Z = "C"
ARM_P4_QUANT = "D"
ARM_P4_QUANT_EDGE = "E"
ARMS = (ARM_NO_AUX, ARM_EDGE, ARM_P4_Z, ARM_P4_QUANT, ARM_P4_QUANT_EDGE)
#: the arm this copy trains; the generator rewrites this one line per copy
ARM_VARIANT = "B"

#: gains attainable by a partition of the four nodes (module docstring)
MAX_GAIN = 2.0 / 3.0
MARGIN = 1.0 / 3.0
P4_MAX_GAIN_CEILING = 2.0 / 3.0
#: instances/pairs drawn per optimizer step; fixed so the negative budget cannot move
P4_PER_STEP = 256
EDGE_PAIRS_PER_STEP = 512
#: auxiliary encoder-side gradient budget, shared by E's two terms
AUX_SHARE = 0.10
CALIBRATION_STEPS = 20
#: z-level similarity margin, same ceiling argument as MARGIN (cosine in [-1, 1])
Z_MARGIN = 1.0 / 3.0

#: (row, column) index pairs inside one instance ordered A-B-C-D
PATH_EDGES = ((0, 1), (1, 2), (2, 3))
PATH_NONEDGES = ((0, 2), (0, 3), (1, 3))


def load_p4(split: str) -> np.ndarray:
    """Strict induced P4 instances of one split, shape (N, 4), in canonical path order.

    The frozen pool stores the four node ids sorted, so position is not the path;
    the roles mark the two ends (0) and the two internal nodes (1).  The path is
    rebuilt from the edges and oriented so the smaller end comes first, which makes
    the three edge pairs and the three non-edge pairs well defined.
    """
    payload = np.load(INSTANCES, allow_pickle=False)
    flag = 1 if split == "heldout" else 0
    nodes = payload["P4_nodes"][payload["P4_split"] == flag].astype(np.int64)
    roles = payload["P4_roles"][payload["P4_split"] == flag]
    adjacency, _ = load_graph()
    ordered = np.empty_like(nodes)
    for index, (row, role) in enumerate(zip(nodes, roles)):
        ends = np.flatnonzero(role == 0)
        internal = np.flatnonzero(role == 1)
        candidate = None
        for end in ends:
            near = [value for value in internal if adjacency[row[end], row[value]] > 0]
            if len(near) == 1:
                candidate = near[0]
                break
        if candidate is None:
            raise ValueError(f"instance {row.tolist()} has no path through its roles")
        first = int(ends[0]) if ends[0] != candidate else int(ends[1])
        second = int(ends[1]) if first == int(ends[0]) else int(ends[0])
        other = [value for value in internal if value != candidate][0]
        path = [row[first], row[candidate], row[other], row[second]]
        ordered[index] = path[::-1] if path[0] > path[3] else path
    return ordered


def load_graph():
    """The one canonical train-only graph: symmetric adjacency and node count."""
    from scipy.sparse import csr_matrix
    payload = np.load(GRAPH, allow_pickle=False)
    rows, cols = payload["rows"].astype(np.int64), payload["cols"].astype(np.int64)
    n_items = int(payload["nodes"])
    adjacency = csr_matrix((np.ones(len(rows), dtype=np.float32), (rows, cols)),
                           shape=(n_items, n_items))
    adjacency = adjacency.maximum(adjacency.T).tocsr()
    return adjacency, int(payload["nodes"])


def hard_agreement(codes: np.ndarray, nodes: np.ndarray, depth: int) -> np.ndarray:
    """(N,) indicator that the two nodes' prefixes of length `depth` are equal."""
    if len(nodes) == 0:
        return np.zeros(0)
    sliced = np.asarray(codes)[np.asarray(nodes, dtype=np.int64), :depth]
    return (sliced[:, 0] == sliced[:, 1]).all(-1).astype(np.float64)


def p4_gain(codes: np.ndarray, nodes: np.ndarray, depth: int) -> dict:
    """Mean path-edge share minus mean non-edge share, with both absolutes."""
    nodes = np.asarray(nodes, dtype=np.int64)
    edge = np.mean([hard_agreement(codes, nodes[:, list(pair)], depth)
                    for pair in PATH_EDGES], axis=0)
    nonedge = np.mean([hard_agreement(codes, nodes[:, list(pair)], depth)
                       for pair in PATH_NONEDGES], axis=0)
    return {"edge_share": float(np.mean(edge)), "nonedge_share": float(np.mean(nonedge)),
            "gain": float(np.mean(edge) - np.mean(nonedge)), "instances": int(len(nodes))}


def ste(hard: torch.Tensor, soft: torch.Tensor) -> torch.Tensor:
    """Forward the hard value, backward the soft one."""
    return hard + (soft - soft.detach())


def _pair_agreement(probs: torch.Tensor, nodes: torch.Tensor) -> torch.Tensor:
    """(N, 6) agreement at one level for the 3 path edges then the 3 non-edges."""
    pairs = PATH_EDGES + PATH_NONEDGES
    return torch.stack([(probs[nodes[:, i]] * probs[nodes[:, j]]).sum(-1)
                        for i, j in pairs], dim=1)


def prefix_gain(probs: list[torch.Tensor], nodes: torch.Tensor, depth: int) -> torch.Tensor:
    """(N,) soft P4 gain at the cumulative prefix of length `depth`."""
    nodes = nodes.to(probs[0].device).long()
    cumulative = torch.ones(len(nodes), 6, device=nodes.device)
    for level in range(min(depth, len(probs))):
        cumulative = cumulative * _pair_agreement(probs[level], nodes)
    return cumulative[:, :3].mean(1) - cumulative[:, 3:].mean(1)


def hard_prefix_gain(codes: torch.Tensor, nodes: torch.Tensor, depth: int) -> torch.Tensor:
    """(N,) hard P4 gain of the codes the quantizer actually chose."""
    nodes = nodes.to(codes.device)
    votes = []
    for i, j in PATH_EDGES + PATH_NONEDGES:
        left = codes[nodes[:, i], :depth]
        right = codes[nodes[:, j], :depth]
        votes.append((left == right).all(-1).float())
    vote = torch.stack(votes, dim=1)
    return vote[:, :3].mean(1) - vote[:, 3:].mean(1)


def prefix_agreement(probs: list[torch.Tensor], nodes: torch.Tensor, depth: int) -> torch.Tensor:
    """Mean over instances of the soft P4 gain at `depth` (one-hot == hard gain)."""
    return prefix_gain(probs, nodes, depth).mean()


def p4_loss(probs: list[torch.Tensor], nodes: torch.Tensor, depth: int = 1,
            margin: float = MARGIN, reduce: str = "mean") -> torch.Tensor:
    """softplus(margin - G_soft) per instance."""
    losses = F.softplus(margin - prefix_gain(probs, nodes, depth))
    return losses.sum() if reduce == "sum" else losses.mean()


def z_pair_similarity(z: torch.Tensor, nodes: torch.Tensor) -> torch.Tensor:
    """(N, 6) cosine similarity on encoder latents for the same six pairs."""
    unit = F.normalize(z, dim=-1)
    pairs = PATH_EDGES + PATH_NONEDGES
    return torch.stack([(unit[nodes[:, i]] * unit[nodes[:, j]]).sum(-1) for i, j in pairs], dim=1)


def z_p4_gain(z: torch.Tensor, nodes: torch.Tensor) -> torch.Tensor:
    """(N,) edge-minus-non-edge cosine gap, the z-level counterpart of G_P4."""
    nodes = nodes.to(z.device)
    similarity = z_pair_similarity(z, nodes)
    return similarity[:, :3].mean(1) - similarity[:, 3:].mean(1)


def z_p4_loss(z: torch.Tensor, nodes: torch.Tensor, margin: float = Z_MARGIN) -> torch.Tensor:
    return F.softplus(margin - z_p4_gain(z, nodes)).mean()


def gather_items(embeddings: torch.Tensor, index: torch.Tensor) -> torch.Tensor:
    """Rows of a host-side embedding matrix for indices that may live on a GPU.

    A CUDA index cannot index a CPU tensor (the runtime raises "indices should be
    either on cpu or on the same device as the indexed tensor"), and the embedding
    matrix deliberately stays on the host: it is 24,587 x 768 and every arm reads it.
    """
    return embeddings[index.detach().to("cpu")]


def grad_norm(gradients) -> float:
    """L2 norm of a parameter-gradient tuple, tolerating unused parameters."""
    total = 0.0
    for grad in gradients:
        if grad is not None:
            total += float(grad.detach().pow(2).sum())
    return float(np.sqrt(total))


def level_softmax(layer, residual: torch.Tensor, temperature: float) -> torch.Tensor:
    """Soft code distribution from the quantizer's own distance matrix."""
    latent = residual.view(-1, layer.dim)
    return F.softmax(-layer._distances(latent) / temperature, dim=-1)


def measure_temperature(layer, residual: torch.Tensor, quantile: float = 0.5) -> float:
    """The level's own quantization scale: median nearest-codeword squared distance.

    Measured on one batch, never tuned; the softmax then has the width of the
    quantization error it approximates.
    """
    with torch.no_grad():
        latent = residual.view(-1, layer.dim)
        nearest = layer._distances(latent).min(dim=-1).values
        scale = float(torch.quantile(nearest, quantile))
    return max(scale, 1e-6)


def calibrate_weight(reference: float, auxiliary: float, share: float = AUX_SHARE) -> float:
    """Weight that makes the auxiliary gradient `share` of the reference gradient."""
    if not np.isfinite(reference) or not np.isfinite(auxiliary) or auxiliary <= 0:
        return 0.0
    return float(share * reference / auxiliary)


def pairwise_infonce(similar: torch.Tensor, dissimilar: torch.Tensor,
                     temperature: float = 0.1) -> torch.Tensor:
    """Symmetric InfoNCE over (positive, negative) similarity vectors."""
    logits = torch.cat([similar, dissimilar]).view(2, -1).t() / temperature
    labels = torch.zeros(len(similar), dtype=torch.long, device=similar.device)
    return F.cross_entropy(logits, labels)


#: pre-registered health bounds; crossing one stops the run and keeps the negative
#: result instead of retuning lambda/tau.  The spacing bound is 0.05x the spacing the
#: codebook started with: #217 measured 0.016x when soft assignment collapsed it.
SPACING_FLOOR = 0.05
MAX_BUCKET_CEILING = 0.90
COLLISION_CEILING = 0.98


def codeword_spacing(codebook: torch.Tensor) -> float:
    """Median pairwise distance between the level's codewords, in float64."""
    with torch.no_grad():
        codes = codebook.detach().double()
        distances = torch.cdist(codes, codes)
        n = codes.shape[0]
        upper = distances[torch.triu(torch.ones(n, n, dtype=torch.bool), diagonal=1)]
        return float(upper.median())


def health_verdict(codes: np.ndarray, codebook: torch.Tensor, initial_spacing: float) -> dict:
    """The pre-registered collapse and balance monitors for one evaluation point."""
    spacing = codeword_spacing(codebook)
    ratio = spacing / initial_spacing if initial_spacing > 0 else float("inf")
    first = codes[:, 0]
    counts = np.bincount(first, minlength=int(codebook.shape[0])).astype(np.float64)
    share = counts / max(len(first), 1)
    collision = 1.0 - len(np.unique(codes, axis=0)) / max(len(codes), 1)
    verdict = {"spacing": spacing, "spacing_ratio": ratio,
               "max_bucket_l1": float(share.max()), "l1_used": int((counts > 0).sum()),
               "collision": float(collision)}
    problems = []
    if ratio < SPACING_FLOOR:
        problems.append(f"codeword spacing fell to {ratio:.4f}x of the initial spacing")
    if verdict["max_bucket_l1"] > MAX_BUCKET_CEILING:
        problems.append(f"L1 max bucket is {verdict['max_bucket_l1']:.3f} of the items")
    if verdict["collision"] > COLLISION_CEILING:
        problems.append(f"three-code collision is {verdict['collision']:.3f}")
    if problems:
        raise RuntimeError("P4 health stop: " + "; ".join(problems))
    return verdict


class P4Sampler:
    """Draws instances from the frozen train split with a fixed generator."""

    def __init__(self, nodes: np.ndarray, per_step: int, seed: int):
        self.nodes = torch.from_numpy(np.asarray(nodes, dtype=np.int64))
        self.per_step = int(per_step)
        self.generator = torch.Generator().manual_seed(int(seed))

    def __call__(self) -> torch.Tensor:
        pick = torch.randint(0, len(self.nodes), (self.per_step,), generator=self.generator)
        return self.nodes[pick]


class EdgeSampler:
    """Graph edges with degree-matched non-edges, from the canonical graph.

    Positives are graph edges; each negative shares the positive's source node and
    is drawn from a window of the degree-sorted item list, so a pair cannot win by
    picking a hub.  The budget is fixed per step; nothing else moves between arms.
    """

    def __init__(self, adjacency, n_items: int, per_step: int, seed: int):
        self.adjacency = adjacency.tocsr()
        self.indptr = np.asarray(self.adjacency.indptr, dtype=np.int64)
        self.indices = np.asarray(self.adjacency.indices, dtype=np.int64)
        degrees = np.diff(self.indptr).astype(np.int64)
        self.n_items = int(n_items)
        self.per_step = int(per_step)
        self.rng = np.random.default_rng(int(seed))
        self.order = np.argsort(degrees, kind="stable")
        self.rank = np.empty(self.n_items, dtype=np.int64)
        self.rank[self.order] = np.arange(self.n_items)
        # a sorted key per graph edge, for a vectorised "is this a neighbour" test
        source = np.repeat(np.arange(self.n_items), degrees)
        self.edge_keys = np.sort(source * self.n_items + self.indices)
        self.window = 2048

    def _is_edge(self, source: np.ndarray, target: np.ndarray) -> np.ndarray:
        keys = source * self.n_items + target
        position = np.searchsorted(self.edge_keys, keys)
        position = np.clip(position, 0, len(self.edge_keys) - 1)
        return self.edge_keys[position] == keys

    def __call__(self) -> np.ndarray:
        """(per_step, 2) numpy pairs: first half positives, second half negatives."""
        positives = self.rng.integers(0, len(self.indices), self.per_step)
        source = np.searchsorted(self.indptr, positives, side="right") - 1
        target = self.indices[positives]

        negative = np.empty(self.per_step, dtype=np.int64)
        for index in range(self.per_step):
            base = self.rank[source[index]]
            for _ in range(8):
                offset = int(self.rng.integers(-self.window, self.window + 1))
                candidate = int(np.clip(base + offset, 0, self.n_items - 1))
                item = self._item_at_rank(candidate)
                if item != source[index] and not self._is_edge(source[index:index + 1],
                                                               np.array([item]))[0]:
                    negative[index] = item
                    break
            else:
                negative[index] = self._fallback(source[index])
        return np.stack([np.concatenate([source, source]), np.concatenate([target, negative])], 1)

    def _fallback(self, node: int) -> int:
        for _ in range(64):
            candidate = int(self.rng.integers(0, self.n_items))
            if candidate != node and not self._is_edge(np.array([node]),
                                                       np.array([candidate]))[0]:
                return candidate
        return int((node + 1) % self.n_items)

    def _item_at_rank(self, rank: int) -> int:
        return int(self.order[rank])
