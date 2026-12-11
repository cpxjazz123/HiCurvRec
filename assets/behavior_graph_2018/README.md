# `assets/behavior_graph_2018/` — the 2018 training behavior graph

The **2018** training behavior graph, built with the frozen construction of
`results/research/behavior_graph/metadata.json` (E = the consecutive tracked pairs of the
sequences, in order, undirected, deduplicated; the node id equals the stage 0 item id) applied to
`results/stage0_build_parquet_2018/train.parquet`.

Why a separate asset: the `results/research/behavior_graph/` contract and `assets/train/` are the
**2023** generation (their metadata source is `results/stage0_build_parquet/train.parquet`); the
2018-only rule forbids mixing them into 2018 analyses. This asset is the 2018 counterpart, so the
next 2018 analysis reuses it instead of rebuilding.

## Contents

| File | Content |
|---|---|
| `forward.npz` | the directed training graph CSR (9,922 × 9,922; the consecutive pairs plus last→target) |
| `reverse.npz` | the reverse CSR |
| `undirected.npz` | the undirected deduplicated CSR |
| `item_ids.npy` | the identity item map (0…9,921 = the stage 0 item ids) |
| `metadata.json` | the schema, the definition, the source parquet sha256, the counts, the per-file sha256/size |

Counts: 9,922 nodes, 115,364 undirected edges, 118,942 directed pairs, mean degree 23.25,
median 12, p90 47, max 835.

## Reuse

```python
import json
from pathlib import Path
import numpy as np

root = Path("assets/behavior_graph_2018")
metadata = json.loads((root / "metadata.json").read_text())
with np.load(root / "forward.npz") as forward, \
     np.load(root / "reverse.npz") as reverse, \
     np.load(root / "undirected.npz") as undirected:
    forward_csr = {key: forward[key] for key in forward.files}
    reverse_csr = {key: reverse[key] for key in reverse.files}
    undirected_csr = {key: undirected[key] for key in undirected.files}
item_ids = np.load(root / "item_ids.npy")
```

The binaries are not committed (§17e/§92); `metadata.json` records each file's sha256.
The user-level features for the 2018 items are the Stage1 embeddings
`stage1_GeneEmbedding/output_2018/sentence_t5.npy` (already an infra asset).
