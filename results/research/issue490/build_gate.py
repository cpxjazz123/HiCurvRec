"""Build the issue #490 gating weight file from the frozen #482 fragmentation target."""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

ROOT = next(p for p in Path(__file__).resolve().parents if (p / "tools/research/stage2/contract.py").is_file())
TREE = ROOT / "stage2_RQ-VAE" / "TIGER_2018_graphgate_rq"
sys.path.insert(0, str(TREE))
import graphgate as GG  # noqa: E402


def _digest(payload: dict) -> str:
    digest = hashlib.sha256()
    for key in ("g", "raw", "y", "valid", "degree", "item_ids"):
        array = np.ascontiguousarray(np.asarray(payload[key]))
        digest.update(key.encode())
        digest.update(str(array.dtype).encode())
        digest.update(str(array.shape).encode())
        digest.update(array.tobytes())
    for key in ("frag_sha256", "alpha", "clip_low", "clip_high", "schema"):
        digest.update(key.encode())
        digest.update(str(payload[key]).encode())
    return digest.hexdigest()


def main() -> None:
    payload = GG.build_gate()
    g = payload["g"]
    valid = payload["valid"]
    raw = payload["raw"]
    degree = payload["degree"]
    pearson = float(np.corrcoef(g[valid], np.log1p(degree[valid]))[0, 1])
    spearman = float(spearmanr(g[valid], degree[valid]).correlation)
    payload.update({
        "frag_sha256": GG.FRAG_SHA256,
        "alpha": GG.ALPHA,
        "clip_low": GG.CLIP_LOW,
        "clip_high": GG.CLIP_HIGH,
        "schema": GG.GATE_SCHEMA,
    })
    payload["content_digest"] = _digest(payload)
    out = ROOT.joinpath(*GG.GATE_REL)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, **{key: (np.asarray(str(value)) if key in
                            {"content_digest", "frag_sha256", "schema"} else
                            np.asarray(float(value), dtype=np.float32) if key in
                            {"alpha", "clip_low", "clip_high"} else
                            np.asarray(value))
                       for key, value in payload.items()})
    sha = GG._sha256(out)
    stats = {
        "schema": "genrec.issue490.graphgate_stats/1",
        "nodes": int(len(g)),
        "valid_nodes": int(valid.sum()),
        "masked_nodes": int((~valid).sum()),
        "degree_one": int((degree == 1).sum()),
        "isolated": int((degree == 0).sum()),
        "mean_valid": float(g[valid].mean()),
        "gate_quantiles": {str(q): float(np.quantile(g[valid], q))
                           for q in (0, .01, .1, .25, .5, .75, .9, .99, 1)},
        "raw_quantiles": {str(q): float(np.quantile(raw[valid], q))
                          for q in (0, .01, .1, .25, .5, .75, .9, .99, 1)},
        "pearson_g_log_degree": pearson,
        "spearman_g_degree": spearman,
        "alpha": GG.ALPHA, "clip_low": GG.CLIP_LOW, "clip_high": GG.CLIP_HIGH,
        "frag_target": {"path": "/".join(GG.FRAG_REL), "sha256": GG.FRAG_SHA256},
        "gate_path": str(out.relative_to(ROOT)),
        "gate_sha256": sha,
        "content_digest": payload["content_digest"],
    }
    if abs(pearson) >= 0.05 or abs(spearman) >= 0.05:
        raise RuntimeError("gate weight is still degree-correlated: " + json.dumps(
            {"pearson": pearson, "spearman": spearman}))
    (ROOT / "results/research/issue490/graphgate_stats.json").write_text(
        json.dumps(stats, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: stats[k] for k in ("gate_sha256", "content_digest", "mean_valid",
                                            "pearson_g_log_degree", "spearman_g_degree",
                                            "gate_quantiles")}, indent=1))


if __name__ == "__main__":
    main()
