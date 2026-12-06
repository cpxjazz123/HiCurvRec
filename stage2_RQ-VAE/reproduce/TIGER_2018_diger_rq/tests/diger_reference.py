"""Author-code reference for DIGER's AutoSigmaGumbel.

The reference is the checked-in author file
``reprodce_data/code/DIGER/vq.py`` at commit
``263487334a2cec5f5570048b0499a3722d089841``.  Only ``AutoSigmaGumbel`` and the
``l2`` branch of ``ResidualVectorQuantizer`` are exercised here.  The module is
loaded directly from disk so the comparison cannot drift from the archived
source; the author file's ``from layers import *`` is satisfied with an empty
stub because the learned-sigma path does not use it.
"""

from __future__ import annotations

import importlib.util
import sys
import types
from pathlib import Path

import torch

DIGER_COMMIT = "263487334a2cec5f5570048b0499a3722d089841"
TAU = 2.0


def repository_root() -> Path:
    here = Path(__file__).resolve()
    for parent in here.parents:
        if (parent / "reprodce_data").is_dir() and (parent / "stage2_RQ-VAE").is_dir():
            return parent
    raise RuntimeError("cannot locate the repository root above " + str(here))


def author_path() -> Path:
    return repository_root() / "reprodce_data" / "code" / "DIGER" / "vq.py"


def load_author():
    if "layers" not in sys.modules:
        sys.modules["layers"] = types.ModuleType("layers")
    spec = importlib.util.spec_from_file_location("diger_author_vq", author_path())
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


AUTHOR = load_author()


def single_forward(logits: torch.Tensor, sigma: float, seed: int, *, hard: bool,
                   training: bool = True):
    """Run the author's AutoSigmaGumbel with a fixed sigma and fixed RNG seed."""
    module = AUTHOR.AutoSigmaGumbel({"initial_sigma": 1.0})
    module.sigma.data.fill_(float(sigma))
    module.train(training)
    torch.manual_seed(seed)
    ret, sigma_value = module(logits, tau=TAU, hard=hard, dim=-1)
    return ret, sigma_value, module


def author_quantizer(books, sigmas, dim: int, beta: float = 0.25):
    config = {
        "num_emb_list": [int(book.shape[0]) for book in books],
        "vq_type": "vq",
        "dist": "l2",
        "sk_epsilons": [0.0] * len(books),
        "warmup_gumbel_epochs": 0,
        "e_dim": int(dim),
        "beta": float(beta),
        "kmeans_init": False,
        "kmeans_iters": 0,
        "sync_quantizer_stats": False,
        "gumbel_hard_switch_epoch": 50,
        "force_deterministic": False,
        "use_pure_ste": False,
        "use_adaptive_selection": False,
        "use_learnable_sigma_gumbel": True,
        "noise_type": "gumbel",
        "use_simple_uncertainty_loss": False,
        "initial_sigma": 1.0,
        "use_soft_frequency": False,
        "use_gate_network": False,
        "gumbel_tau": TAU,
    }
    quantizer = AUTHOR.ResidualVectorQuantizer(config)
    with torch.no_grad():
        for layer, book, sigma in zip(quantizer.vq_layers, books, sigmas):
            layer.embedding.weight.copy_(book)
            layer.auto_sigma_module.sigma.fill_(float(sigma))
    return quantizer


def three_layer_forward(x: torch.Tensor, books, sigmas, seed: int):
    """Mirror the author's 3-level residual stack with learned-sigma Gumbel.

    ``current_epoch=100`` selects the author's default hard switch
    (``gumbel_hard_switch_epoch=50``); the archive's ``l2`` branch and
    ``use_indicator_ste=True`` are the relevant path.
    """
    quantizer = author_quantizer(books, sigmas, x.shape[-1])
    quantizer.train()
    torch.manual_seed(seed)
    x_q, loss, indices, one_hots, logits, balance, gate, mean_sigma = quantizer(
        x,
        use_gumbel=True,
        tau=TAU,
        use_indicator_ste=True,
        use_gumbel_sampling=True,
        current_epoch=100,
    )
    return quantizer, x_q, loss, indices, mean_sigma
