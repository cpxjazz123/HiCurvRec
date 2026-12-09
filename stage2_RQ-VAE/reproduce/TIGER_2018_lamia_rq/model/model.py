"""Framework-compatible LAMIA wrapper."""
from __future__ import annotations
from typing import Any
from lamia import LAMIA


class RQVAE(LAMIA):
    def __init__(self, config: Any, *, in_dim: int, **kwargs) -> None:
        super().__init__(config, in_dim=in_dim)
