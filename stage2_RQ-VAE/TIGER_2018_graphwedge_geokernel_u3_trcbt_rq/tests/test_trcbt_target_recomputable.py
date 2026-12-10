"""Issue #1042: raw is recomputable from coords and the motif target class accepts it."""
import importlib
import re
import sys
from pathlib import Path
import numpy as np

TREE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TREE))
import geokernel_u3_wedge as W  # noqa: E402


def test_target_recomputable_and_loadable():
    identity = W.load_identity()
    source = (TREE / "train_rqvae.py").read_text()
    aliases = dict(re.findall(r"import ([A-Za-z_0-9]+) as ([A-Za-z_0-9]+)", source))
    match = re.search(r"target = (?:([A-Za-z_0-9]+)\.)?([A-Za-z_0-9]+)\(", source)
    assert match, "target construction not found"
    inverse = {alias: module for module, alias in aliases.items()}
    module_name = inverse.get(match.group(1), match.group(1) or "graphcoord")
    target_class = getattr(importlib.import_module(module_name), match.group(2))
    target = target_class(identity["target_path"])
    with np.load(identity["target_path"], allow_pickle=False) as data:
        coords = data["coords"]
        raw = data["raw"]
        mu, sd = data["mu"], data["sd"]
    expected = (coords.astype(np.float64) * sd + mu).astype(np.float32)
    assert np.allclose(raw, expected, atol=1e-5, rtol=0.0)
    assert target.digest == identity["target_digest"]
