## #307 — result: LH Stage3 R@10 = 0.078274 (above the 0.065 threshold, below the native baseline)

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

* SID sha256 `ab9494113c0283aac85396442f4ef402b5c59f71e9faa4b9f0410954a5a86c40`, checkpoint
  `c4e95833…` (export manifest `bda060db…`, 0 differing items); 150 epochs, seed 42, single card.
* LH passes the §25 threshold (0.078274 > 0.065) but is **below the native baseline by −0.006218** and
  below every other 2018 arm; the delta is overall performance only, not curvature attribution.
* No same-protocol Stage3 for the #304 S1 arm exists — noted missing. Stage2 background: P=0.158041,
  N=0.007450, C=0.043237 (the joint acceptance failed on N).
* Archived: `r2:genrec/117/` (39 files, recall keys 23; ledger entry 117).

Evidence: `results/research/issue307/{RUN_LOG,VERDICT}.md`, the Stage3 run dir, and the archive ledger.
