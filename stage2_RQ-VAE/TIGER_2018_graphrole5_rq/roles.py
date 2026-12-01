"""Issue #406: hash-bound five induced-role target loader."""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import torch

GRAPH_SHA256 = "21307d052cf828eb9d26bfaa17da8eae885781f70723191c522986e2db5d6b3b"
TRAIN_SHA256 = "813b24bee6dd0288b65cf0a17ee7febc76edd0721a41fd82ab4b85160b978790"
ITEMS_SHA256 = "bec0dd070b4eb480413c84feeb7ab914ebb07ce0df6a43bfa8855aecc6143cc5"
METADATA_SHA256 = "7b6ccc7f6d78498aad8a269cddfd0b47bcd3467ffd9b211167c4352012c08fa2"

class RoleTarget:
    """Hash-bound issue #386 induced-role target (per-degree-bucket standardized)."""

    REQUIRED = {"coords", "log_counts", "counts", "bucket", "bucket_mu", "bucket_sd",
                "valid", "item_ids", "content_digest", "graph_sha256", "train_sha256",
                "items_sha256", "metadata_sha256", "seed", "roles"}

    def __init__(self, path: Path | str):
        self.path = Path(path)
        with np.load(self.path, allow_pickle=False) as data:
            missing = self.REQUIRED.difference(data.files)
            if missing:
                raise ValueError("role target lacks " + ", ".join(sorted(missing)))
            self.coords = np.asarray(data["coords"], dtype=np.float32)
            self.log_counts = np.asarray(data["log_counts"], dtype=np.float32)
            self.counts = np.asarray(data["counts"], dtype=np.int32)
            self.bucket = np.asarray(data["bucket"], dtype=np.int32)
            self.bucket_mu = np.asarray(data["bucket_mu"], dtype=np.float32)
            self.bucket_sd = np.asarray(data["bucket_sd"], dtype=np.float32)
            self.valid = np.asarray(data["valid"], dtype=bool)
            self.item_ids = np.asarray(data["item_ids"], dtype=np.int64)
            self.digest = str(data["content_digest"].item())
            hashes = {k: str(data[k].item()) for k in
                      ("graph_sha256", "train_sha256", "items_sha256", "metadata_sha256")}
            self.seed = int(data["seed"].item())
            self.roles = int(data["roles"].item())
        if self.coords.shape[1] != self.roles or self.log_counts.shape != self.coords.shape:
            raise ValueError("role target shape mismatch")
        if not np.isfinite(self.coords).all() or not np.isfinite(self.log_counts).all():
            raise ValueError("role target contains non-finite values")
        if (self.counts < 0).any():
            raise ValueError("role target contains negative induced counts")
        if self.counts.shape != self.coords.shape or self.bucket.shape != (len(self.coords),):
            raise ValueError("role target count/bucket shape mismatch")
        expected = {"graph_sha256": GRAPH_SHA256, "train_sha256": TRAIN_SHA256,
                    "items_sha256": ITEMS_SHA256, "metadata_sha256": METADATA_SHA256}
        if hashes != expected:
            raise ValueError("role target input hashes differ from the frozen identities")
        if not np.array_equal(np.sort(self.item_ids), np.arange(len(self.item_ids), dtype=np.int64)):
            raise ValueError("role target item mapping is not contiguous")
        digest = hashlib.sha256()
        for key in ("coords", "log_counts", "counts", "bucket", "bucket_mu", "bucket_sd",
                    "valid", "item_ids"):
            arr = np.ascontiguousarray(np.asarray(self.__dict__[key]))
            if key == "valid":
                arr = arr.astype(np.uint8)
            digest.update(key.encode()); digest.update(str(arr.dtype).encode())
            digest.update(str(arr.shape).encode()); digest.update(arr.tobytes())
        for key in sorted({"seed": self.seed, "roles": self.roles, **hashes}):
            digest.update(key.encode()); digest.update(str({"seed": self.seed, "roles": self.roles, **hashes}[key]).encode())
        if digest.hexdigest() != self.digest:
            raise ValueError("role target content digest mismatch")
        # Row-wise recompute inside each degree bucket; zero-variance columns are zero.
        for b in range(self.bucket_mu.shape[0]):
            rows = self.valid & (self.bucket == b)
            if not rows.any():
                continue
            good = self.bucket_sd[b] > 0
            if good.any():
                expected_coords = (self.log_counts[np.ix_(rows, np.where(good)[0])]
                                   - self.bucket_mu[b, good]) / self.bucket_sd[b, good]
                if not np.allclose(self.coords[np.ix_(rows, np.where(good)[0])], expected_coords,
                                   atol=5e-5, rtol=0.0):
                    raise ValueError("role target rows are not recomputable")
            if np.any(self.coords[np.ix_(rows, np.where(~good)[0])] != 0.0):
                raise ValueError("zero-variance role columns must be zero")
        if np.any(self.coords[~self.valid] != 0.0):
            raise ValueError("isolated role rows must be zero")

    @property
    def coverage(self) -> float:
        return float(self.valid.mean())

    def tensors(self, device: torch.device):
        return torch.from_numpy(self.coords).to(device), torch.from_numpy(self.valid).to(device)


def element_mask(bucket, bucket_sd, valid, item_ids):
    """Per-item, per-column mask: valid row and nonzero variance in its degree bucket."""
    columns = bucket_sd[bucket[item_ids]] > 0
    return columns & valid[item_ids].unsqueeze(1)
