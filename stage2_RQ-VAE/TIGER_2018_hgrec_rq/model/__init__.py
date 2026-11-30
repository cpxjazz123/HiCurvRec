"""RecBole3.0-compatible residual quantization used by HG-Rec."""

from .layers import EMAVQLayer, MLP, RQLayer, SimVQLayer, VQLayer
from .model import RQVAE

__all__ = ["EMAVQLayer", "MLP", "RQLayer", "RQVAE", "SimVQLayer", "VQLayer"]

# Issue #354 group 4: every importer of the model package (trainer, export, quality gate) must
# construct the hyperbolic residual quantiser, not only the training entry point.
from hyper_rq import HyperbolicRQLayer as _HyperbolicRQLayer  # noqa: E402
from . import model as _model_module  # noqa: E402
_model_module.RQLayer = _HyperbolicRQLayer
