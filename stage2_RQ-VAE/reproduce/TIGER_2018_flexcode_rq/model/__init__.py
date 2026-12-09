"""FlexCode tokenizer checkpoint surface."""

from .layers import MLP, RQLayer

__all__ = ["MLP", "RQVAE", "RQLayer"]


def __getattr__(name):
    if name == "RQVAE":
        from .model import RQVAE
        return RQVAE
    raise AttributeError(name)
