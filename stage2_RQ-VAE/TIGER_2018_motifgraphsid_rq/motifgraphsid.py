"""MotifGraphSID: multi-motif diffusion coordinates and linear readout.

This module owns the mechanism pieces that are independent of the Stage2
trainer:

* exact counts of induced four-node P4 / K1,3 / C4 motif edge participation;
* the second-order off-diagonal diffusion operator and row normalisation;
* the empirical next-purchase graph teacher and its precomputed target loader;
* the 32-d linear readout on the cumulative hard-quantized vector and Huber loss.

The target builder lives outside the candidate tree (results/research/
motifgraphsid/build_target.py) because the formal Stage2 entrypoint must not
construct a behaviour graph itself (CLAUDE.md section 89b).
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy import sparse

SEED = 42
MOTIF_NAMES = ("P4", "K1,3", "C4")
COORD_DIM = 32
SECOND_ORDER = 0.5
HUBER_DELTA = 1.0
TEACHER_CHANNEL_DIM = 64
TEACHER_FUSE_HIDDEN = 128
TEACHER_EPOCHS = 200
TEACHER_LR = 1e-3
TEACHER_WEIGHT_DECAY = 1e-4
PAIR_MIN_SUPPORT = 5
PAIR_SAMPLE_SIZE = 100000

# Frozen input identities for the 2018 dataset (same graph/items/train files as
# the current Stage2 graph candidates).
ITEMS_SHA256 = "d425d6649909167cb23dd5434c3af3495aaef59c373fb92a52a6bab8a715712d"
TRAIN_SHA256 = "813b24bee6dd0288b65cf0a17ee7febc76edd0721a41fd82ab4b85160b978790"
GRAPH_SHA256 = "21307d052cf828eb9d26bfaa17da8eae885781f70723191c522986e2db5d6b3b"
EMBEDDING_SHA256 = "9203455102bb827891dd201add6c4fc6e479beadae4e9e055e6060befbf90a4b"

TARGET_REL = ("results", "research", "motifgraphsid", "motifgraphsid_target.npz")
TARGET_SHA256 = "8a276006bd1ebc07683d68f9f1ce49ed65c41c83444e3a715f49f970f420b290"
TARGET_DIGEST = "55a954253819b70561ea73dd0d1e8231fd638b957c224c1a7838bb93d35a791d"


def repo_root() -> Path:
    here = Path(__file__).resolve()
    for candidate in (here, *here.parents):
        if all((candidate / marker).is_dir() for marker in
               ("stage2_RQ-VAE", "results", "stage1_GeneEmbedding")):
            return candidate
    raise FileNotFoundError("repository root not found above " + str(here))


def _sha256(path: Path | str) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def verify_file_sha256(path: Path | str, expected: str, label: str) -> str:
    actual = _sha256(path)
    if actual != expected:
        raise ValueError(f"{label} sha256 mismatch: {actual} != {expected}")
    return actual


def _as_binary_csr(adjacency) -> sparse.csr_matrix:
    matrix = adjacency if sparse.issparse(adjacency) else sparse.csr_matrix(np.asarray(adjacency))
    matrix = matrix.tocsr()
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
        raise ValueError("adjacency must be square")
    if (matrix - matrix.T).nnz != 0:
        raise ValueError("adjacency must be symmetric")
    data = np.asarray(matrix.data)
    if data.size and not np.all((data == 0) | (data == 1)):
        raise ValueError("adjacency must be binary")
    matrix = matrix.astype(np.int8)
    if matrix.diagonal().any():
        raise ValueError("adjacency must have no self loops")
    matrix.eliminate_zeros()
    return matrix.tocsr()


def motif_edge_weights(adjacency) -> dict[str, sparse.csr_matrix]:
    """Count induced 4-node motifs containing each undirected edge.

    Returns one symmetric weighted CSR matrix per motif.  Entry (u, v) is the
    number of induced subgraphs on four vertices isomorphic to that motif and
    containing edge {u, v}.  Only nonzero edges are materialised.
    """
    binary = _as_binary_csr(adjacency)
    n = binary.shape[0]
    indptr = binary.indptr
    indices = binary.indices
    neighbours = [set(int(x) for x in indices[indptr[i]:indptr[i + 1]]) for i in range(n)]
    rows: dict[str, list[int]] = {name: [] for name in MOTIF_NAMES}
    cols: dict[str, list[int]] = {name: [] for name in MOTIF_NAMES}
    values: dict[str, list[int]] = {name: [] for name in MOTIF_NAMES}
    for u in range(n):
        nu = neighbours[u]
        for v in sorted(nu):
            if v <= u:
                continue
            nv = neighbours[v]
            # X: neighbours of u that are not adjacent to v and not v itself.
            # Y: symmetric neighbours of v that are not adjacent to u.
            xset = nu - nv - {v}
            yset = nv - nu - {u}
            edges_xy = sum(len(neighbours[x] & yset) for x in xset)
            edges_x = sum(len(neighbours[x] & xset) for x in xset) // 2
            edges_y = sum(len(neighbours[y] & yset) for y in yset) // 2
            k13 = (len(xset) * (len(xset) - 1) // 2 - edges_x
                   + len(yset) * (len(yset) - 1) // 2 - edges_y)
            c4 = edges_xy
            p4_middle = len(xset) * len(yset) - edges_xy
            forbidden = nu | nv | {u, v}
            p4_end = sum(len(neighbours[x] - forbidden) for x in xset)
            p4_end += sum(len(neighbours[y] - forbidden) for y in yset)
            p4 = p4_middle + p4_end
            counts = {"P4": p4, "K1,3": k13, "C4": c4}
            for name, count in counts.items():
                if count:
                    rows[name].append(u)
                    cols[name].append(v)
                    rows[name].append(v)
                    cols[name].append(u)
                    values[name].append(count)
                    values[name].append(count)
    output: dict[str, sparse.csr_matrix] = {}
    for name in MOTIF_NAMES:
        if rows[name]:
            data = np.asarray(values[name], dtype=np.float64)
            output[name] = sparse.csr_matrix((data, (rows[name], cols[name])), shape=(n, n))
        else:
            output[name] = sparse.csr_matrix((n, n), dtype=np.float64)
        output[name].eliminate_zeros()
    return output


def motif_diffusion(weighted_adjacency, second_order: float = SECOND_ORDER) -> sparse.csr_matrix:
    """Build the row-normalised ``OffDiag(S + second_order * S^2)`` operator.

    ``weighted_adjacency`` is the symmetric motif edge-participation matrix.
    ``S = D^{-1/2} A D^{-1/2}``; the diagonal is removed before row
    normalisation, and zero rows stay zero.
    """
    a = weighted_adjacency if sparse.issparse(weighted_adjacency) else sparse.csr_matrix(np.asarray(weighted_adjacency))
    a = a.tocsr().astype(np.float64)
    if a.ndim != 2 or a.shape[0] != a.shape[1]:
        raise ValueError("weighted adjacency must be square")
    if (a - a.T).nnz != 0:
        raise ValueError("weighted adjacency must be symmetric")
    if np.any(a.data < 0):
        raise ValueError("weighted adjacency must be non-negative")
    if a.diagonal().any():
        raise ValueError("weighted adjacency must have no self loops")
    degree = np.asarray(a.sum(axis=1)).ravel()
    inv = np.zeros_like(degree)
    positive = degree > 0
    inv[positive] = 1.0 / np.sqrt(degree[positive])
    scale = sparse.diags(inv, format="csr")
    s = (scale @ a @ scale).tocsr()
    h = (s + float(second_order) * (s @ s)).tocsr()
    h.setdiag(0.0)
    h.eliminate_zeros()
    row_sum = np.asarray(h.sum(axis=1)).ravel()
    inv_row = np.zeros_like(row_sum)
    positive_row = row_sum > 0
    inv_row[positive_row] = 1.0 / row_sum[positive_row]
    p = (sparse.diags(inv_row, format="csr") @ h).tocsr()
    p.eliminate_zeros()
    return p


def motif_diffusion_operators(adjacency, *, second_order: float = SECOND_ORDER) -> dict[str, sparse.csr_matrix]:
    weights = motif_edge_weights(adjacency)
    return {name: motif_diffusion(weights[name], second_order=second_order) for name in MOTIF_NAMES}


def nonempty_row_mask(operators: dict[str, sparse.csr_matrix]) -> np.ndarray:
    if not operators:
        raise ValueError("at least one motif operator is required")
    masks = [np.diff(matrix.tocsr().indptr) > 0 for matrix in operators.values()]
    return np.logical_or.reduce(masks)


class MotifGraphTeacher(nn.Module):
    """Three-channel diffusion projection followed by the fusion MLP."""

    def __init__(self, input_dim: int, *, channel_dim: int = TEACHER_CHANNEL_DIM,
                 fuse_hidden: int = TEACHER_FUSE_HIDDEN, output_dim: int = COORD_DIM,
                 num_channels: int = len(MOTIF_NAMES)) -> None:
        super().__init__()
        self.input_dim = int(input_dim)
        self.channel_dim = int(channel_dim)
        self.output_dim = int(output_dim)
        self.num_channels = int(num_channels)
        self.projections = nn.ModuleList(
            [nn.Linear(self.input_dim, self.channel_dim, bias=False) for _ in range(self.num_channels)]
        )
        self.fuse = nn.Sequential(
            nn.Linear(self.channel_dim * self.num_channels, int(fuse_hidden)),
            nn.ReLU(),
            nn.Linear(int(fuse_hidden), self.output_dim),
        )

    def forward(self, neighbour_sums: Sequence[torch.Tensor]) -> torch.Tensor:
        if len(neighbour_sums) != self.num_channels:
            raise ValueError("channel count mismatch")
        channels = [projection(values) for projection, values in zip(self.projections, neighbour_sums)]
        return self.fuse(torch.cat(channels, dim=-1))


def aggregate_neighbour_features(operators: Sequence[sparse.csr_matrix],
                                 item_features: np.ndarray) -> list[np.ndarray]:
    """Return ``P_m X`` for every motif operator without densifying P_m."""
    x = np.asarray(item_features, dtype=np.float64)
    if x.ndim != 2:
        raise ValueError("item features must be 2-D")
    output = []
    for matrix in operators:
        p = matrix.tocsr()
        if p.shape[0] != x.shape[0]:
            raise ValueError("operator/item feature shape mismatch")
        output.append(np.asarray(p @ x, dtype=np.float32))
    return output


def empirical_next_purchase_distributions(anchors: Iterable[int], targets: Iterable[int],
                                          num_items: int, *, min_support: int = PAIR_MIN_SUPPORT):
    """Build row-normalised empirical next-item distributions for held-out events.

    ``counts[i, t]`` is the number of held-out transitions from anchor i to
    target t.  Rows with support below ``min_support`` are not eligible and are
    zeroed in the returned normalised sparse matrix.  Also returns support
    counts for every anchor item.
    """
    anchors = np.asarray(list(anchors), dtype=np.int64)
    targets = np.asarray(list(targets), dtype=np.int64)
    if anchors.shape != targets.shape:
        raise ValueError("anchor/target arrays must align")
    if np.any((anchors < 0) | (anchors >= num_items) | (targets < 0) | (targets >= num_items)):
        raise ValueError("anchor/target outside item table")
    counts = sparse.coo_matrix(
        (np.ones(len(anchors), dtype=np.float64), (anchors, targets)),
        shape=(int(num_items), int(num_items)),
    ).tocsr()
    counts.sum_duplicates()
    support = np.asarray(counts.sum(axis=1)).ravel()
    keep = support >= int(min_support)
    row_mask = sparse.diags(keep.astype(np.float64), format="csr")
    kept = (row_mask @ counts).tocsr()
    row_norm = np.sqrt(np.asarray(kept.multiply(kept).sum(axis=1)).ravel())
    inv = np.zeros_like(row_norm)
    positive = row_norm > 0
    inv[positive] = 1.0 / row_norm[positive]
    probabilities = (sparse.diags(inv, format="csr") @ kept).tocsr()
    return probabilities, support, keep


def build_pair_labels(probabilities: sparse.csr_matrix, eligible: np.ndarray,
                      pair_i: np.ndarray, pair_j: np.ndarray) -> np.ndarray:
    """Cosine similarity of empirical distributions for selected pairs."""
    p = probabilities.tocsr()
    p = p[np.asarray(eligible, dtype=bool)]
    # Map original pair ids into the compact eligible index space.
    eligible_ids = np.flatnonzero(eligible)
    remap = np.full(len(eligible), -1, dtype=np.int64)
    remap[eligible_ids] = np.arange(len(eligible_ids), dtype=np.int64)
    pi = remap[np.asarray(pair_i, dtype=np.int64)]
    pj = remap[np.asarray(pair_j, dtype=np.int64)]
    if np.any((pi < 0) | (pj < 0)):
        raise ValueError("pair endpoint is not eligible")
    labels = np.empty(len(pi), dtype=np.float32)
    for start in range(0, len(pi), 4096):
        end = min(start + 4096, len(pi))
        rows = np.asarray(p[pi[start:end]].multiply(p[pj[start:end]]).sum(axis=1)).ravel()
        labels[start:end] = rows.astype(np.float32)
    return np.clip(labels, -1.0, 1.0)


def sample_unordered_pairs(eligible_items: np.ndarray, max_pairs: int = PAIR_SAMPLE_SIZE,
                           seed: int = SEED) -> tuple[np.ndarray, np.ndarray]:
    """Deterministically enumerate/sample unordered pairs of eligible items."""
    items = np.sort(np.unique(np.asarray(eligible_items, dtype=np.int64)))
    count = len(items)
    if count < 2:
        empty = np.zeros(0, dtype=np.int64)
        return empty, empty
    total = count * (count - 1) // 2
    if total <= int(max_pairs):
        left, right = np.triu_indices(count, k=1)
        return items[left].astype(np.int64), items[right].astype(np.int64)
    rng = np.random.default_rng(int(seed))
    chosen = rng.choice(total, size=int(max_pairs), replace=False)
    # Row i has (count - 1 - i) upper-triangle entries.  Convert the sorted
    # cumulative row ends to (row, col) without materialising a dense table.
    row_sizes = count - 1 - np.arange(count - 1, dtype=np.int64)
    ends = np.cumsum(row_sizes, dtype=np.int64)
    left = np.searchsorted(ends, chosen, side="right")
    before = np.where(left > 0, ends[left - 1], 0)
    right = left + 1 + (chosen - before)
    if np.any((left < 0) | (left >= count - 1) | (right >= count)):
        raise RuntimeError("triangular pair index conversion failed")
    return items[left].astype(np.int64), items[right].astype(np.int64)


def train_motif_teacher(neighbour_sums: Sequence[np.ndarray], pair_i: np.ndarray,
                        pair_j: np.ndarray, labels: np.ndarray, *,
                        channel_dim: int = TEACHER_CHANNEL_DIM,
                        fuse_hidden: int = TEACHER_FUSE_HIDDEN,
                        epochs: int = TEACHER_EPOCHS, lr: float = TEACHER_LR,
                        weight_decay: float = TEACHER_WEIGHT_DECAY,
                        seed: int = SEED, device: str | torch.device = "cpu",
                        log_every: int = 0):
    """Deterministic full-batch teacher training; returns the fitted module."""
    torch.manual_seed(int(seed))
    np.random.seed(int(seed))
    if torch.cuda.is_available() and str(device).startswith("cuda"):
        torch.cuda.manual_seed_all(int(seed))
    device_obj = torch.device(device)
    inputs = [torch.as_tensor(np.asarray(values), dtype=torch.float32, device=device_obj)
              for values in neighbour_sums]
    input_dim = int(inputs[0].shape[1])
    teacher = MotifGraphTeacher(input_dim, channel_dim=channel_dim, fuse_hidden=fuse_hidden,
                                num_channels=len(inputs)).to(device_obj)
    pair_i_t = torch.as_tensor(np.asarray(pair_i, dtype=np.int64), device=device_obj)
    pair_j_t = torch.as_tensor(np.asarray(pair_j, dtype=np.int64), device=device_obj)
    labels_t = torch.as_tensor(np.asarray(labels, dtype=np.float32), device=device_obj)
    optimizer = torch.optim.AdamW(teacher.parameters(), lr=float(lr), weight_decay=float(weight_decay))
    final_loss = None
    for epoch in range(1, int(epochs) + 1):
        teacher.train()
        optimizer.zero_grad(set_to_none=True)
        coordinates = teacher(inputs)
        prediction = F.cosine_similarity(coordinates[pair_i_t], coordinates[pair_j_t],
                                         dim=-1, eps=1e-8)
        loss = F.mse_loss(prediction, labels_t)
        if not bool(torch.isfinite(loss)):
            raise RuntimeError(f"non-finite teacher loss at epoch {epoch}")
        loss.backward()
        optimizer.step()
        final_loss = float(loss.detach().cpu())
        if log_every and (epoch == 1 or epoch % int(log_every) == 0 or epoch == int(epochs)):
            print(f"[motif-teacher] epoch={epoch} loss={final_loss:.8f}", flush=True)
    teacher.eval()
    return teacher, final_loss


@torch.no_grad()
def teacher_coordinates(teacher: MotifGraphTeacher, neighbour_sums: Sequence[np.ndarray],
                        device: str | torch.device | None = None) -> np.ndarray:
    if device is None:
        device = next(teacher.parameters()).device
    inputs = [torch.as_tensor(np.asarray(values), dtype=torch.float32, device=device)
              for values in neighbour_sums]
    coordinates = teacher(inputs).detach().cpu().numpy().astype(np.float32)
    return coordinates


def normalise_coordinates(coordinates: np.ndarray, valid: np.ndarray) -> np.ndarray:
    coords = np.asarray(coordinates, dtype=np.float32).copy()
    mask = np.asarray(valid, dtype=bool)
    if coords.ndim != 2 or coords.shape[0] != mask.shape[0]:
        raise ValueError("coordinate/valid shape mismatch")
    if np.any(~np.isfinite(coords)):
        raise ValueError("non-finite teacher coordinates")
    norms = np.linalg.norm(coords, axis=1)
    if np.any(norms[mask] <= 1e-12):
        raise ValueError("valid coordinate has zero norm")
    coords[mask] = coords[mask] / norms[mask, None]
    coords[~mask] = 0.0
    return coords


def compute_target_digest(coords: np.ndarray, valid: np.ndarray, item_ids: np.ndarray,
                          header: dict) -> str:
    digest = hashlib.sha256()
    for name, array in (("coords", np.asarray(coords, dtype=np.float32)),
                        ("valid", np.asarray(valid, dtype=np.uint8)),
                        ("item_ids", np.asarray(item_ids, dtype=np.int64))):
        digest.update(name.encode("utf-8"))
        digest.update(np.ascontiguousarray(array).tobytes())
    canonical = json.dumps(header, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    digest.update(canonical.encode("utf-8"))
    return digest.hexdigest()


class MotifTarget:
    """Hash-bound frozen structural-coordinate target for the Stage2 trainer."""

    REQUIRED = {"coords", "valid", "item_ids", "content_digest", "graph_sha256",
                "train_sha256", "items_sha256", "embedding_sha256", "seed", "coord_dim",
                "second_order", "support_min", "pair_count"}
    HASH_KEYS = ("graph_sha256", "train_sha256", "items_sha256", "embedding_sha256")

    def __init__(self, path_map: str | Path | None = None, *, verify_sha: bool = True,
                 verify_digest: bool = True) -> None:
        if path_map is None:
            self.path = repo_root().joinpath(*TARGET_REL)
        else:
            self.path = Path(path_map)
        if not self.path.is_file():
            raise FileNotFoundError("missing MotifGraphSID target: " + str(self.path))
        if verify_sha:
            if TARGET_SHA256 == "PENDING":
                raise ValueError("MotifGraphSID target sha256 constant is unset")
            verify_file_sha256(self.path, TARGET_SHA256, "motif target")
        with np.load(self.path, allow_pickle=False) as data:
            missing = self.REQUIRED.difference(data.files)
            if missing:
                raise ValueError("motif target lacks " + ", ".join(sorted(missing)))
            self.coords = np.asarray(data["coords"], dtype=np.float32)
            self.valid = np.asarray(data["valid"], dtype=np.uint8).astype(bool)
            self.item_ids = np.asarray(data["item_ids"], dtype=np.int64)
            self.digest = str(data["content_digest"].item())
            self.hashes = {key: str(data[key].item()) for key in self.HASH_KEYS}
            self.seed = int(data["seed"].item())
            self.coord_dim = int(data["coord_dim"].item())
            self.second_order = float(data["second_order"].item())
            self.support_min = int(data["support_min"].item())
            self.pair_count = int(data["pair_count"].item())
            self.extra = {key: data[key].item() for key in data.files
                          if key not in self.REQUIRED and key not in ("target_sha256",)}
        if self.coords.ndim != 2 or self.coords.shape[1] != self.coord_dim:
            raise ValueError("motif coordinate shape mismatch")
        if self.coord_dim != COORD_DIM:
            raise ValueError("unexpected MotifGraphSID coordinate dimension")
        if self.valid.shape != (self.coords.shape[0],) or self.item_ids.shape != (self.coords.shape[0],):
            raise ValueError("motif target mask/item mapping shape mismatch")
        if not np.array_equal(np.sort(self.item_ids), np.arange(len(self.item_ids), dtype=np.int64)):
            raise ValueError("motif target item mapping is not contiguous")
        expected = {"graph_sha256": GRAPH_SHA256, "train_sha256": TRAIN_SHA256,
                    "items_sha256": ITEMS_SHA256, "embedding_sha256": EMBEDDING_SHA256}
        if self.hashes != expected:
            raise ValueError("motif target input hashes disagree with frozen identities")
        if np.any(~np.isfinite(self.coords)):
            raise ValueError("motif target contains non-finite coordinates")
        if np.any(self.coords[~self.valid] != 0.0):
            raise ValueError("invalid motif target rows must be zero")
        if verify_digest:
            header = {
                "seed": self.seed, "coord_dim": self.coord_dim,
                "second_order": self.second_order, "support_min": self.support_min,
                "pair_count": self.pair_count, **self.hashes,
            }
            actual = compute_target_digest(self.coords, self.valid.astype(np.uint8),
                                           self.item_ids, header)
            if actual != self.digest:
                raise ValueError("motif target content digest mismatch")
            if TARGET_DIGEST != "PENDING" and self.digest != TARGET_DIGEST:
                raise ValueError("motif target digest disagrees with frozen identity")

    @property
    def coverage(self) -> float:
        return float(self.valid.mean())

    def tensors(self, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        return (torch.from_numpy(self.coords).to(device),
                torch.from_numpy(self.valid.astype(np.bool_)).to(device))


def build_readout(input_dim: int, output_dim: int = COORD_DIM) -> nn.Linear:
    head = nn.Linear(int(input_dim), int(output_dim), bias=True)
    nn.init.xavier_normal_(head.weight)
    nn.init.zeros_(head.bias)
    return head


def structure_distillation_loss(head: nn.Module, quantized: torch.Tensor,
                                target: torch.Tensor, valid: torch.Tensor, *,
                                weight: float = 1.0, delta: float = HUBER_DELTA) -> torch.Tensor:
    """Mean Huber loss over valid rows/components, multiplied by ``weight``."""
    if float(weight) == 0.0:
        return quantized.sum() * 0.0
    prediction = head(quantized)
    mask = valid.to(dtype=torch.bool)
    if not bool(mask.any()):
        return prediction.sum() * 0.0
    diff = prediction[mask] - target[mask]
    absolute = diff.abs()
    huber = torch.where(absolute <= delta, 0.5 * diff * diff, absolute - 0.5 * delta)
    return float(weight) * huber.mean()
