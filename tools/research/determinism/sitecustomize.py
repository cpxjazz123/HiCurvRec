"""Issue #987: process-level deterministic bootstrap for MCP-launched children.

Placed on ``PYTHONPATH`` in front of the child process when
``GENREC_DETERMINISTIC=1``. Python imports ``sitecustomize`` during startup, i.e.
before the trainer imports torch, so the cuBLAS workspace variables are already
in the environment. After torch is imported this module:

* forces strict deterministic algorithms and highest matmul precision, and
  prevents a tree's own ``set_seed`` from relaxing them again;
* binds sklearn KMeans to a fixed seed / ``n_init=1`` / ``lloyd`` and runs every
  ``fit`` under ``threadpoolctl.threadpool_limits(1)``;
* injects a deterministic generator into ``DataLoader(shuffle=True)`` calls that
  did not pass one.

It never touches a tree's source files.
"""
from __future__ import annotations

import os
import random

if os.environ.get("GENREC_DETERMINISTIC") == "1":
    _seed = int(os.environ.get("DETERMINISM_SEED", os.environ.get("GENREC_SEED", "42")))
    for _key, _value in (
        ("CUBLAS_WORKSPACE_CONFIG", ":4096:8"),
        ("OMP_NUM_THREADS", "1"),
        ("OPENBLAS_NUM_THREADS", "1"),
        ("MKL_NUM_THREADS", "1"),
        ("PYTHONHASHSEED", str(_seed)),
    ):
        os.environ.setdefault(_key, _value)
    random.seed(_seed)
    try:
        import numpy as _np
        _np.random.seed(_seed)
    except Exception:
        pass
    try:
        import torch as _torch
        _torch.manual_seed(_seed)
        # The resident Stage2 warm daemon forks its trainer children.  A CUDA
        # context in the parent makes those forks illegal ("cannot re-initialize
        # CUDA in forked subprocess"), so the daemon declares itself and the
        # bootstrap keeps every CPU/Torch setting without probing CUDA.  The
        # trainer child applies the CUDA seeds itself after the fork (#1014).
        if os.environ.get("GENREC_WARM_DAEMON") != "1":
            if _torch.cuda.is_available():
                _torch.cuda.manual_seed_all(_seed)
        _torch.use_deterministic_algorithms(True)
        _torch.backends.cudnn.deterministic = True
        _torch.backends.cudnn.benchmark = False
        _torch.backends.cuda.matmul.allow_tf32 = False
        _torch.backends.cudnn.allow_tf32 = False
        _torch.set_float32_matmul_precision("highest")

        # A tree's set_seed must not relax the strict policy.
        _orig_use = _torch.use_deterministic_algorithms

        def _strict_use(enabled=True, warn_only=False):
            return _orig_use(True, warn_only=False)

        _torch.use_deterministic_algorithms = _strict_use
        _orig_precision = _torch.set_float32_matmul_precision

        def _strict_precision(mode):
            return _orig_precision("highest")

        _torch.set_float32_matmul_precision = _strict_precision

        from torch.utils.data import DataLoader as _Loader
        _orig_init = _Loader.__init__

        def _init(self, *args, **kwargs):
            if kwargs.get("shuffle") and kwargs.get("generator") is None:
                generator = _torch.Generator()
                generator.manual_seed(_seed)
                kwargs["generator"] = generator
            _orig_init(self, *args, **kwargs)

        _Loader.__init__ = _init
    except Exception:
        pass
    try:
        import threadpoolctl
        import sklearn.cluster as _cluster
        _real = _cluster.KMeans

        def _factory(*args, **kwargs):
            kwargs["random_state"] = _seed
            kwargs["n_init"] = 1
            kwargs["algorithm"] = "lloyd"
            return _real(*args, **kwargs)

        _orig_fit = _real.fit

        def _fit(self, *args, **kwargs):
            with threadpoolctl.threadpool_limits(limits=1):
                return _orig_fit(self, *args, **kwargs)

        _real.fit = _fit
        _cluster.KMeans = _factory
    except Exception:
        pass
