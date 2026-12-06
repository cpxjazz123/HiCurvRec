# Issue #779 — RQ-OPQ (OneSearch) Stage 2 implementation and alignment

## Verdict

**ALIGNED.** The candidate reproduces the issue's 1-level RQ + two-subspace OPQ
structure, the fixed-parameter forward/loss/VJP, and the author's
`FullDataOPQEncoder` codes. Per the issue, no formal Stage 2 or Stage 3 training
was started; the only run is the real-entry one-epoch smoke plus the 9,922-item
reload check.

## Candidate

| item | value |
|---|---|
| tree | `stage2_RQ-VAE/reproduce/TIGER_2018_rqopq_rq` |
| commit | `7a0d9089718026533caa0dc57c2f94873e20c7d8` |
| config | `config/train_config.json`, sha256 `b401e967386cdd1768c927137e0018fe2870121d8f87454c2327b49533b3de5a` |
| source digest | `d63afefcb46947a8befbbdff0fcb07ed5edb6f87bc9bb2baa6e41de2a677decf` |
| VQ_TYPE | `rqopq` |
| frozen budget | EPOCHS 1000, per-rank 4096, LR 0.001, seed 42, BETA 0.25 (unchanged) |

## Reference

`reprodce_data/code/onesearch-family/rq-opq/rq_opq.py` at
`1fbb444bad60d0548d022089981ebc4629a1afe9`, `FullDataOPQEncoder`:

- FAISS `OPQ2,IVF1,PQ2x8`: one orthogonal transform, two 16-d PQ subspaces, two
  256-entry codebooks.
- The author's transform is effectively `x @ M` (with `M` recovered from
  `apply_py(e_i)`) and the single IVF1 centroid is subtracted before PQ.
- The paper's RQ-OPQ formula has no IVF centroid; the Stage 2 candidate keeps
  its optional center at zero, and the author comparison sets the extracted
  centroid only to reproduce the author's codes.

## Implementation

| file:line | behavior |
|---|---|
| `model/opq.py:44-119` | `OPQ2Layer`: trainable `32x32` R, QR orthogonality projection, two 16-d PQ codebooks, optional center, STE |
| `model/opq.py:122-170` | `RQOPQ`: coarse `VQLayer` (no Sinkhorn) + OPQ2; `q_total=q0+q_opq`; 3-code tokens |
| `model/model.py:28-29,42-46` | `rqopq` selects `RQOPQ`; decoder consumes `q_total` |
| `train_rqvae.py:376` | `orthogonalize_()` after every optimizer step |
| `config/train_config.json`, `train_config.py:33` | only `VQ_TYPE=rqopq` added |

## Alignment evidence

20 behaviours, all passed. The independent reference math reaches max absolute
error `9.54e-7`; the fixed-parameter VJP max error is `7.45e-9`; the rotation
orthogonality error is `7.15e-7`.

| behaviour | result |
|---|---|
| forward `q_total`, `[c0,c1,c2]`, commitment/codebook parts | exact / `<1e-6` |
| VJP: input, coarse codebook, R, two sub-codebooks | max `7.45e-9` |
| `R^T R = I` | `7.15e-7` |
| author `FullDataOPQEncoder` codes (1,000 queries) | **0 mismatches** |
| author IVF1 center norm / transform convention | `1.0`; candidate `R=M^T` |
| real-entry one epoch | PASS, collision `0.041725`, occupancy `256/256/256` |
| 9,922-item reload | `differing_items = 0` (both fresh reload and trainer) |
| checkpoint R orthogonality | `4.68e-7` |

Evidence:
`results/research/issue354/mechanism_evidence/TIGER_2018_rqopq_rq/alignment/7a0d90897180__b401e967386c__arXiv_2509_03236.json`;
`results/research/issue779/{ALIGNMENT,AUTHOR_CODES,SMOKE,AUDIT}.json`.

## Commands

```bash
cd stage2_RQ-VAE/reproduce/TIGER_2018_rqopq_rq
/home/wlia0047/ar57_scratch/wenyu/genrec_env_v2/bin/python3.9 -m pytest tests -q
cd /fs04/ar57/wenyu/GeneRec
/home/wlia0047/ar57_scratch/wenyu/genrec_env_v2/bin/python3.9 results/research/issue779/alignment.py
/home/wlia0047/ar57_scratch/wenyu/genrec_env_v2/bin/python3.9 -c \
  "from tools.research.stage2.checks import check_entry; print(check_entry('stage2_RQ-VAE/reproduce/TIGER_2018_rqopq_rq'))"
/home/wlia0047/ar57_scratch/wenyu/genrec_env_v2/bin/python3.9 results/research/issue779/reload_check.py
/home/wlia0047/ar57_scratch/wenyu/genrec_env/bin/python3.10 results/research/issue779/author_compare.py
```

The audit reports `RQ-OPQ (OneSearch) [ALIGNED]`, overall 15/15 ALIGNED. No
formal training was started; no is/no `/tmp` artifact was used.
