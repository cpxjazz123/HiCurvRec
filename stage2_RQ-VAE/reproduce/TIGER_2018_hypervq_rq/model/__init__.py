"""RecBole3.0-compatible residual quantization used by HG-Rec."""

from .hypervq import HyperVQLayer
from .layers import EMAVQLayer, MLP, RQLayer, SimVQLayer, VQLayer
from .model import RQVAE

__all__ = ["EMAVQLayer", "HyperVQLayer", "MLP", "RQLayer", "RQVAE", "SimVQLayer", "VQLayer"]
