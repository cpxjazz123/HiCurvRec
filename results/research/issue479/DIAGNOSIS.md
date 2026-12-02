# Issue #479 diagnosis and engineering record

## 1. Four-rank dispatch was a no-op

The first copied tree's `__main__` called `_launch_via_torchrun()` and then returned. For
a torchrun child, `_launch_via_torchrun` returned immediately, so all four ranks exited 0
without running `main()`. The launcher therefore returned 0 in about 10 seconds with an
empty log and no artifacts.

Fix: child ranks now call `main()` inside `_launch_via_torchrun`; the single-card branch
still calls `main()` once; a bare four-card launch still raises. The subsequent run
produced four rank banners, `world_size=4`, global batch `4096`, and 1000 epoch records.

## 2. The graph-contract scanner rejected the tree

The candidate initially kept `TRAIN_REL` and verified `train.parquet` inside
`graphhub.py` while also using graph terms. The framework scanner therefore classified it
as a private behaviour-graph builder (`builds its own behaviour graph from train.parquet`).

Fix: `graphhub.py` reads and verifies only the frozen `undirected.npz` and `item_ids.npy`;
the trainer verifies the training parquet SHA before reading it. `checks.run_all` now
returns entry PASS and behavior_graph NOT_APPLICABLE (the candidate reads the frozen
2018 graph assets, not the directed canonical file).

## 3. Metrics and source-tree contamination

The copied trainer wrote `training_metrics.jsonl` under the source tree. It now writes
under `results/stage2_RQ-VAE/<arm>/logs/`; the completed run's metrics were moved there
before recording provenance. No generated file remains in the candidate source tree.

## 4. SID quality gate path for a top-level 2018 result

`stage3_sid_quality` invokes the stdlib gate with no explicit embeddings path.
`sid_quality._embeddings_for_sid` only searched immutable `_runs` snapshots, so a
top-level 2018 result fell back to the 2023 embeddings and was refused with
`24587 embeddings cannot describe 9922 SID rows`.

Fix: the resolver also reads `EMBEDDING_FILE` from the candidate tree
`stage2_RQ-VAE/<arm>/train_rqvae.py`. The gate now measures the same 2018 vectors the
run trained against.

## 5. Checkpoint export drift

`export_check` found 84 of 9922 items differed between the live in-memory export and a
fresh checkpoint load. It kept `item_sids.trainer.json`, rewrote the formal table from the
checkpoint, and wrote `export_manifest.json` with `tokens_match=true`. The final table
SHA is `82a92031...`; all Stage3 work uses that table.

## 6. Untrained-distance control

The issue requires a no-training control that replaces cross-edge density with encoder
distance. On the CPU initialization receipt it selected the same bipartition for all 25
eligible codes (`distance_control_different_codes=0`). This is recorded as an observed
control value, not as evidence that the graph cut is superior. The mechanism test suite
does not use that value as a pass/fail condition.

## 7. What is not claimed

- The CPU init receipt and GPU training receipt have different KMeans outcomes because
  their encoder forwards run on different devices; the GPU receipt is the formal one.
- `P=0.10556`, `N=0.0063357`, `C=0.03538` are observational SID metrics, not a causal
  claim about parent-group splitting.
- Stage3/Stage4 conclusions are recorded only after the actual run; no result is inferred
  from the Stage2 metrics.
