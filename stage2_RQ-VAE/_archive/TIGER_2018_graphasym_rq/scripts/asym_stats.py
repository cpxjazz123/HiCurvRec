"""Issue #463: emit the directed-asymmetry role statistics."""
from __future__ import annotations

import json
from pathlib import Path
import sys

TREE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TREE))
import graphasym as G  # noqa: E402


def main() -> None:
    root = G.repo_root()
    forward, reverse, ids, metadata = G.load_directed_graph(root)
    asym, valid, out, inn = G.asymmetry(forward, reverse)
    stats = G.asym_stats(
        asym, valid, out, inn,
        directed_pairs=forward.nnz,
        metadata_directed_pairs=int(metadata["directed_pairs"]),
        readme_directed_pairs=118942,
    )
    control = G.direction_permutation_control(forward)
    payload = {
        "schema": "genrec.issue463.directed_asymmetry/1",
        "forward_path": "assets/behavior_graph_2018/forward.npz",
        "forward_sha256": G.FORWARD_SHA256,
        "reverse_path": "assets/behavior_graph_2018/reverse.npz",
        "reverse_sha256": G.REVERSE_SHA256,
        "item_ids_sha256": G.ITEMS_SHA256,
        "train_sha256": G.TRAIN_SHA256,
        "metadata_sha256": G.METADATA_SHA256,
        "identity_is_contiguous": bool(
            len(ids) == forward.shape[0] and (ids == range(len(ids))).all()
        ),
        "asym_sha256": G.asym_sha256(asym, valid),
        "definition": "asym(u) = (out(u) - in(u)) / (out(u) + in(u)); valid iff out+in >= 2",
        "stats": stats,
        "direction_permutation_control": control,
    }
    out = root / "results" / "research" / "issue463" / "asym_stats.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "output": str(out),
        "valid_nodes": stats["valid_nodes"],
        "masked_nodes": stats["masked_nodes"],
        "directed_pairs": stats["directed_pairs"],
        "metadata_minus_actual": stats["metadata_minus_actual"],
        "asym_total_spearman": stats["asym_total_spearman"],
        "control_changed_rows": control["changed_rows"],
        "control_mean_abs_delta": control["mean_abs_delta"],
        "asym_sha256": payload["asym_sha256"],
    }, indent=2))


if __name__ == "__main__":
    main()
