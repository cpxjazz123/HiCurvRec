"""Independent SID ranking surrogate prototype (Issue #1211).

Read-only reuse of exported SID tables, frozen training interactions and Stage3
artifacts.  No RQ-VAE/T5 training, no modification of public runtime/Infra.
"""
from __future__ import annotations

SCHEMA_PREFIX = "genrec.sid_ranking_surrogate"
__version__ = "1.0.0"
