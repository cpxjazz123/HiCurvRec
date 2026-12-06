"""RecBole3.0-compatible residual quantization used by HG-Rec."""

from .auto_sigma import AutoSigmaGumbel
from .diger import DigerVQLayer
from .layers import EMAVQLayer, MLP, RQLayer, SimVQLayer, VQLayer
from .model import RQVAE

__all__ = ["AutoSigmaGumbel", "DigerVQLayer", "EMAVQLayer", "MLP", "RQLayer",
           "RQVAE", "SimVQLayer", "VQLayer"]
