# Issue #474 contract

- Mode: `FROZEN`. The Issue is a mechanism fix for #471: only the trigger and
  conservation-merge strategy change. No analysis, training, Stage2/Stage3,
  replay or report execution is assigned.
- Candidate: `stage2_RQ-VAE/TIGER_2018_graphcut_rq`; prior implementation
  commit `da0748a0f`, prior evidence `c918874c1`.
- Queue: this candidate remains behind the six graph candidates and is not
  trained by this Issue.

## Trigger replacement

For the baseline L1 `KMeans(n_clusters=256, n_init="auto", random_state=42)`
memberships, compute the L2 initial KMeans on the L1 residual:

```text
hetero(k) = |unique(L2_label[u] : u in M_k)| / |M_k|
H         = median(hetero(0..255))
eligible  = { k : hetero(k) >= H and |M_k| >= 30 }
```

The old `|M_k| >= ceil(n/256*4)=155` set is retained only as a receipt
comparison. The hetero computation is deterministic; the split path uses
deterministic member means so the center SHA is stable across repeated runs.

`low-edge` is no longer a rejection by itself: a non-empty induced graph is
split by its normalized-cut component/Fiedler partition, including fragmented
subgraphs. Only `edges == 0` (or fewer than two nodes) is unsplittable.

## Structural conservation

When splits add centers, the total is restored to 256 by merging **un-split
original code pairs** with the highest cross-edge density

```text
x(p,q) = |{(u,v): u in M_p, v in M_q, (u,v) in E_train}| / (|M_p| * |M_q|)
```

Pairs are selected greedily from highest `x`, ties by code id, without reusing
a code. Encoding distance is not the selection primary key. Each receipt entry
records `x`, both sizes, `ncut_before`, `ncut_after=0` and `ncut_delta`.

The receipt reports both one-sided controls:

- `split_only`: centers after splitting with no conservation merge (270 here);
- `merge_only`: centers after the same structural merges with no split (242);
- `both`: final centers (256).

## Retained behavior

- K5+K5 one bridge: 5/5, cross=1, ncut=2/21.
- Star+isolated node deterministic side assignment and isolate recording.
- Threshold with no eligible hetero codes: baseline KMeans centers bitwise.
- Loss, quantization, coordinate readout and gradient norms unchanged.
- Four-rank DDP smoke passes.
- No loss term, assignment bias, new pair/InfoNCE, Stage2/Stage3 or replay.

## Structural outcome reporting

Future execution must use `er = l1_positive_hit_rate /
l1_negative_hit_probability`, the L1 mean/rank<20/margin distribution, and
per-level zero-hit row shares (R2 163 reference 44.0%/33.2%/36.0%). These are
documented here, not executed.
