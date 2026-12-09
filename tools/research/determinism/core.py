"""Deterministic Stage2 primitives shared by every reproduce ARM.

The CUDA workspace variables are effective only if they are set before
``import torch``; :mod:`run_det` is the outer process that does that. This module
is imported afterwards by the child.
"""
from __future__ import annotations

import hashlib
import json
import os
import random
import threading
from pathlib import Path
from typing import Any

import numpy as np
import torch

_LOCK = threading.Lock()
_CAPTURE: dict[str, Any] = {"first_batch_sha": None, "init_sha": None}


def seed_everything(seed: int) -> None:
    random.seed(int(seed))
    np.random.seed(int(seed))
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))
    os.environ["PYTHONHASHSEED"] = str(int(seed))


def strict_determinism() -> None:
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")


def make_loader_generator(seed: int, rank: int = 0) -> torch.Generator:
    generator = torch.Generator()
    generator.manual_seed(int(seed) + int(rank))
    return generator


def worker_init_fn(worker_id: int) -> None:
    base = torch.initial_seed() % (2 ** 32)
    seed = (base + int(worker_id)) % (2 ** 32)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def kmeans_factory(**overrides):
    """Return a deterministic sklearn KMeans instance; force seed/n_init/lloyd."""
    from sklearn.cluster import KMeans
    import threadpoolctl

    def factory(*args, **kwargs):
        kwargs.update(overrides)
        kwargs.setdefault("random_state", 42)
        kwargs["n_init"] = 1
        kwargs["algorithm"] = "lloyd"
        estimator = KMeans(*args, **kwargs)
        original_fit = estimator.fit

        def fit(*fit_args, **fit_kwargs):
            with threadpoolctl.threadpool_limits(limits=1):
                return original_fit(*fit_args, **fit_kwargs)

        estimator.fit = fit
        return estimator

    return factory

def install_kmeans(seed: int) -> None:
    """Patch sklearn.cluster.KMeans before the ARM imports it."""
    import sklearn.cluster as cluster
    cluster.KMeans = kmeans_factory(random_state=int(seed))



def install_capture() -> None:
    """Capture first DataLoader batch and pre-first-step parameter hashes."""
    from torch.utils.data import DataLoader

    if getattr(DataLoader, "_genrec_det_patched", False):
        return
    original_iter = DataLoader.__iter__

    def _iter(self):
        iterator = original_iter(self)
        try:
            first = next(iterator)
        except StopIteration:
            return iter(())
        if _CAPTURE["first_batch_sha"] is None:
            _CAPTURE["first_batch_sha"] = _hash_batch(first)
        return _chain(first, iterator)

    def _chain(first, iterator):
        yield first
        yield from iterator

    DataLoader.__iter__ = _iter
    DataLoader._genrec_det_patched = True

    def _wrap_step(original):
        def _step(self, *args, **kwargs):
            if _CAPTURE["init_sha"] is None:
                tensors = [p.detach().cpu() for group in self.param_groups for p in group["params"]]
                _CAPTURE["init_sha"] = hash_tensors(tensors)
            return original(self, *args, **kwargs)
        return _step

    for name in ("Optimizer", "Adam", "AdamW", "SGD", "RMSprop"):
        cls = getattr(torch.optim, name, None)
        if cls is not None and "step" in cls.__dict__:
            cls.step = _wrap_step(cls.step)


def _hash_batch(batch) -> str:
    tensors = []
    def walk(value):
        if torch.is_tensor(value):
            tensors.append(value.detach().cpu())
        elif isinstance(value, (list, tuple)):
            for item in value:
                walk(item)
        elif isinstance(value, dict):
            for item in value.values():
                walk(item)
    walk(batch)
    return hash_tensors(tensors)


def hash_tensors(tensors: list[torch.Tensor]) -> str:
    digest = hashlib.sha256()
    for index, tensor in enumerate(tensors):
        array = tensor.contiguous().numpy()
        digest.update(str(index).encode())
        digest.update(str(tuple(array.shape)).encode())
        digest.update(array.tobytes())
    return digest.hexdigest()


def hash_state(model: torch.nn.Module) -> str:
    return hash_tensors([value.detach().cpu() for value in model.state_dict().values()
                         if torch.is_tensor(value)])


def hash_epoch_losses(metrics_path: Path) -> str:
    rows = []
    for line in Path(metrics_path).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        record = json.loads(line)
        if record.get("event") == "train":
            rows.append({key: record.get(key) for key in
                         ("epoch", "loss", "reconstruction", "quantization", "contrastive",
                          "cca", "lb", "smooth", "collision", "raw_unique")})
    payload = json.dumps(rows, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(payload).hexdigest()


def hash_file(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def record_first_batch(tensor: torch.Tensor) -> None:
    with _LOCK:
        if _CAPTURE["first_batch_sha"] is None:
            _CAPTURE["first_batch_sha"] = hash_tensors([tensor.detach().cpu()])


def first_batch_sha() -> str | None:
    with _LOCK:
        return _CAPTURE["first_batch_sha"]


def init_sha() -> str | None:
    with _LOCK:
        return _CAPTURE["init_sha"]


def determinism_block(*, arm: str, seed: int, epochs: int, metrics: Path,
                      sid: Path, wall_s: float, mode: str = "STRICT") -> dict:
    return {
        "schema": "genrec.determinism/1",
        "arm": arm,
        "seed": int(seed),
        "epochs": int(epochs),
        "mode": mode,
        "env": {key: os.environ.get(key) for key in
                ("CUBLAS_WORKSPACE_CONFIG", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                 "MKL_NUM_THREADS", "PYTHONHASHSEED")},
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
        "tf32_matmul": bool(torch.backends.cuda.matmul.allow_tf32),
        "first_batch_sha": first_batch_sha(),
        "init_sha": init_sha(),
        "epoch_loss_sha": hash_epoch_losses(metrics),
        "sid_sha": hash_file(sid),
        "wall_s": round(float(wall_s), 3),
    }
