"""RecBole3.0-compatible residual quantization used by HG-Rec.

Copied unchanged from the frozen TIGER baseline for the HiD-VAE candidate.
"""

from .layers import EMAVQLayer, MLP, RQLayer, SimVQLayer, VQLayer
from .model import RQVAE

__all__ = ["EMAVQLayer", "MLP", "RQLayer", "RQVAE", "SimVQLayer", "VQLayer"]
