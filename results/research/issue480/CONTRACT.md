# Issue #480 contract — graphbone L1 initialization

## Candidate and frozen sources

| item | value |
|---|---|
| candidate | `stage2_RQ-VAE/TIGER_2018_graphbone_rq` |
| source baseline | `stage2_RQ-VAE/baseline/TIGER_2018_graphcoord_rq` |
| baseline commit | `0e17b4c1abc8a235f0aa4137e795ae7a81288c8a` |
| graph | `assets/behavior_graph_2018/undirected.npz` |
| graph sha256 | `21307d052cf828eb9d26bfaa17da8eae885781f70723191c522986e2db5d6b3b` |
| item ids sha256 | `d425d6649909167cb23dd5434c3af3495aaef59c373fb92a52a6bab8a715712d` |
| train sha256 | `813b24bee6dd0288b65cf0a17ee7febc76edd0721a41fd82ab4b85160b978790` |

`results/research/issue480/PROVENANCE.json` records every baseline/candidate file hash and
the only changed/added mechanism files. The copied GraphCoord encoder, decoder, 32-d
readout/ramp, L2/L3 assignment, Sinkhorn/argmax, loss, optimizer, SID budgets, collision
extension and export paths are unchanged. `graphcoord.py` adds the frozen target identity
constants required by Stage4; no training behavior changes there.

## Root-cause target

The #479 Stage3 trace showed the largest first-failure class is **true L1 ranking failure**
(12,347 rows, only 0.4% of those target L1 codes in rank<20), while L2/L3 first failures are
mostly already inside the beam. The new mechanism therefore changes only the **L1 codebook
initialization**, using the connected training-graph backbone and high-degree anchors rather
than a single KMeans center per cluster.

## Mechanism

For each baseline L1 KMeans cluster `M_k`:

1. Induce `H_k` from the frozen training graph, keeping only edges with both endpoints in
   `M_k`. The largest connected component must cover at least half of `M_k`, otherwise the
   code is `no_backbone` and keeps its baseline KMeans center.
2. Within that component, remove bridge edges as a skeleton detector: two dense cliques
   joined by one edge give two skeleton pieces; a star has only small bridge pieces and is
   retained as one skeleton so `K1,3` still gives a four-node backbone.
3. For each skeleton piece, order nodes by graph core number, then degree, then item id;
   take `ceil(sqrt(|piece|))` anchors. A complete K4 therefore gives two anchors.
4. Assign every member to its nearest anchor by hop distance inside `H_k`; the weight is
   `1/sqrt(hops)`. Unreachable members have weight 0 and are retained, assigned by encoder
   distance only for local-cluster ownership.
5. Anchor encoder outputs are fixed centers; non-anchor members enter a local KMeans with
   sample weight and a weight-proportional number of extra centers. The total is exactly
   256. If splitting raises the count, unprocessed code pairs are merged by frozen graph
   cross-edge density; if local center capacity is insufficient, only local centers are
   trimmed, never an anchor unless no other trim is possible.
6. If every code is `no_backbone`, the returned table is exactly the baseline KMeans table.

## Code acceptance

| check | evidence |
|---|---|
| candidate tests | `35 passed` (6 graphbone tests + 29 inherited) |
| two cliques + bridge | two skeleton pieces, four anchors |
| complete K4 | skeleton 4, anchors 2 |
| star K1,3 | one skeleton of 4, anchors 2 |
| zero graph | all `no_backbone`; exact baseline KMeans centers |
| actual centers / duplicates | 256 / 0 |
| full-data init receipt | `results/research/issue480/init_evidence.json` |
| loss/quant/coordinate equality | `loss_invariance.json` |
| DDP smoke | `DDP_OK world=4` |
| real entry admission | `checks.run_all`: entry PASS, graph contract NOT_APPLICABLE |

The full-data smoke receipt has 6 backbone codes, 224 `no_backbone` codes, 256 centers and
0 duplicate pairs. `init_evidence.json` is the single-card smoke receipt; the formal run
writes its own `graphbone_init.json`.

## Stage2 and SID acceptance

Formal run: four ranks, 1024/rank, gradient accumulation 1, global batch 4096,
1000 epochs, seed 42. Wall time and rank logs are in
`results/stage2_RQ-VAE/TIGER_2018_graphbone_rq/logs/`.

| item | value |
|---|---|
| in-memory final collision | `0.033864` |
| in-memory occupancy | L1 256, L2 256, L3 256 |
| formal SID | `results/stage2_RQ-VAE/TIGER_2018_graphbone_rq/item_sids.json` |
| final SID sha256 | `d539223c03e21bf56d9571886af9d766b8f2f28ecc72b47d820e1b8a43137000` |
| export check | 89 in-memory items differed; table rewritten from checkpoint; `tokens_match=true` |
| L3 collision | `0.03396492642612381` |
| occupancy | 256 / 256 / 256 |
| P / N / ER | `0.09587437429355725` / `0.006204637988438669` / `15.452049655790313` |
| quality gate | `allow=true`; collision `0.0340`; quant error `0.1079`; effective rank `9.3725` (two warnings) |
| layer record | `stage2_metrics/d539223c...json` |

The final table is the checkpoint-reproduced export; `item_sids.trainer.json` preserves the
in-memory table. The two quality warnings are outside the hard collision condition.

## Stage3/Stage4

Stage3 generation `results/stage3_T5Train/TIGER_2018_graphbone_rq/logs/Amazon_2018_Instruments/Dec-02-2026_17-21-12`
completed 150/150 epochs with world 4, seed 42 and beam 20. It reached
`test_R@10=0.09833683190699176`, `R@5=0.07791054416276441`, below the issue threshold
`0.1035846923946391` and below both graph references. Stage4 returned `PASS` with
`archive_ready=true` and no issues. The mechanism is retained as a negative result; no
retuning or rerun was performed.
