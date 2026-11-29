# Issue #307 — VERDICT

## Run

* SID: `results/stage2_RQ-VAE/_runs/stage2_64407d56c4ee4e8c9c79146e3bc62115/TIGER_2018_brLH_rq/result/item_sids.json`,
  sha256 `ab9494113c0283aac85396442f4ef402b5c59f71e9faa4b9f0410954a5a86c40` (matches the issue).
* Stage2 checkpoint: `rqvae_best.pth` sha256 `c4e9583367d3da1e547471e823845886f31cbfa93d80a05f69332edbf2ac5e54`
  (export manifest `bda060db…`, differing items 0, rewritten from checkpoint).
* Stage3 run: `results/stage3_T5Train/TIGER_2018_brLH_rq/logs/Amazon_2018_Instruments/Nov-30-2026_01-38-13/`,
  150 epochs, seed 42, single card (world_size 1), the frozen protocol keys all matched.
* R2 archive: `r2:genrec/117/` (39 files, recall.json 23 keys; ledger entry `117`).

## Result

| metric | value |
|---|---|
| **test R@10** | **0.078274** |
| test R@5 | 0.064831 |
| test NDCG@10 | 0.059358 |
| n_eval | 24,772 |

| 2018 same-protocol Stage3 | test R@10 |
|---|---|
| native baseline `TIGER_2018_base_rq` | **0.084491** |
| `TIGER_2018_rq` | 0.081665 |
| `TIGER_2018_beh_rq` | 0.077184 |
| `TIGER_2018_rgeo_rq` | 0.080656 |
| `TIGER_2018_brM2_rq` | 0.080817 |
| **`TIGER_2018_brLH_rq`** | **0.078274** |

## Reading

* The LH SID passes the repo threshold (§25, R@10 > 0.065) at 0.078274 but is **below the native
  baseline** by −0.006218 and below every other 2018 arm. The delta is overall performance only — it
  cannot be attributed to curvature (`§307`'s explicit rule).
* No same-protocol Stage3 for the #304 S1 (all-cooc) arm exists; noted missing. The Stage2 background
  (P=0.158041, N=0.007450, C=0.043237; the joint acceptance failed on N) does not carry over to a
  Stage3 claim in either direction.
* The Stage3 result is independent of the Stage2 joint verdict: LH is a negative Stage3 outcome
  (0.078274 < baseline 0.084491), recorded as measured.
