# Issue #290 — INFRA check (FROZEN)

| need | command | result | sha256 / evidence | verdict |
|---|---|---|---|---|
| r48k2 source | `git archive c268db1f3^ stage2_RQ-VAE/TIGER_r48k2_rq` + the R2 bundle | restored, byte-identical to the R2 upload | `train_rqvae.py` d703b0c6…, `r48k_geometry.py` 3ee8f069… | PASS |
| SID identity | `sha256sum results/stage2_RQ-VAE/TIGER_r48k2_rq/item_sids.json` | 15011afdc… (the issue's prefix; #276 entry 115) | `IDENTITY_290.json` | PASS |
| recall | `results/research/issue139/_r2_download/57/recall.json` | test_recall@10 0.06476435871098034, n_eval 57439 | same | PASS |
| loss's per-item curvature | `git show c268db1f3^:results/research/issue167/kappa.json` | restored (24556 items, mean_frozen 0.12096147922805969) | `results/research/issue167/kappa.json` 270b34f2… | PASS |
| sectional-curvature assets | manifest-hash check of index/item_summary/node_moments/distance_histogram/shards 000-012/item_ids/node_features | 19/19 verified, 0 mismatch | `IDENTITY_290.json` assets_verified | PASS |
| training data | `results/stage0_build_parquet/train.parquet` (396,958 rows), `stage1_GeneEmbedding/output/sentence_t5.npy` | present, the r48k2's own inputs | — | PASS |
| the visible graph | `assets/train/{item_ids.npy,visible_forward.npz,visible_reverse.npz,visible_undirected.npz}` | present (the r48k2's supervision source) | — | PASS |
| interpreter | Stage2 `genrec_env_v2/bin/python3.9` | used by the verification and the runs | — | PASS |
| hardware | `nvidia-smi` | **one visible GPU (80 GB)**; the historical r48k2 ran on 4×A100 (the R2's record) | recorded in the round records | DEVIATION (documented) |
| the frozen baseline | `stage2_RQ-VAE/baseline/TIGER_RQ-VAE` (untouched), the frozen TIGER's SID | read-only reference | — | PASS |

## Deviations from the historical protocol (recorded, not silently changed)

* The original r48k2 ran 4 ranks × 4096 items (global batch 16,384) + 4 × 2048 pairs (global 8,192).
  This host shows one GPU, so every candidate and the verification run single-process with the
  **same global batch** (16,384 items / 8,192 pairs) — the candidate trees set
  `BATCH_SIZE_PER_RANK = 16384` and `PAIR_BATCH_SIZE_PER_RANK = 8192`; the data order differs from the
  four-rank `DistributedSampler` shards (single `shuffle=True`, seed 42), and the last item batch is
  unpadded (12,xxx vs the padded 16,384). These are recorded per round and are the only allowed
  non-sampling differences.
* No public component is modified. `tools/`, `assets/`, the launchers, the evaluator and the skill are
  read-only for this issue.
