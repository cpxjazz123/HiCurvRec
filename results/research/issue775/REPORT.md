# Issue #775 — DIGER (AutoSigmaGumbel) Stage 2 alignment

## Verdict

**ALIGNED.** The candidate reproduces the archived author's `AutoSigmaGumbel`
forward, deterministic eval, two-segment uncertainty loss, and 3-level residual
gradients on the real Stage 2 path. Per the issue, no formal Stage 2 or Stage 3
training was started; the only run is the real-entry one-epoch smoke plus the
9,922-item reload check.

## Candidate

| item | value |
|---|---|
| tree | `stage2_RQ-VAE/reproduce/TIGER_2018_diger_rq` |
| commit | `3867097baee97b3f7c784488ce4df5a23ddeb7ab` |
| config | `config/train_config.json`, sha256 `0279bc86ba5398b0e43d838ab66f2ff821220f87cb2fbde57cff6be76e87514c` |
| source digest | `de78afcbea64cea42ca161327676f88ed76c168f6c9e1926e67e21b8c5ab74cc` |
| VQ_TYPE | `diger` |
| frozen budget | EPOCHS 1000, per-rank 4096, global 4096, LR 0.001, seed 42 (unchanged) |

## Reference

`reprodce_data/code/DIGER/vq.py` at commit
`263487334a2cec5f5570048b0499a3722d089841`:

- `AutoSigmaGumbel`, lines 87–179: `s = clamp(2**sigma, 1e-5, 100)`;
  `gumbels = -log(Exponential(1))`; `y_soft = softmax((logits+gumbels*s)/tau)`;
  `ret = y_hard - y_soft.detach() + y_soft`; eval `argmax(logits)`; two-segment
  `task_loss*exp(-k*sigma) + c*reg_weight*sigma` with `(k,c) =
  (0.458145,1.361442)` at `task_loss >= 2.0` and `(0.018127,0.036916)` below.
- `VectorQuantizer.forward`, lines 964–1230: `logits = -d`; hard code from the
  Gumbel sample; `Ind = one_hot - ret.detach() + ret`; `x_q = Ind @ codebook`;
  the VQ loss scores that same `x_q`.

The paper's SDUD equation differs from this archived code's two-segment loss.
Issue #775 pins the code; the evidence records the gap and cites `vq.py`.

## Implementation

| file:line | behavior |
|---|---|
| `model/auto_sigma.py:29-109` | author constructor, Gumbel-softmax forward, deterministic eval, dual-segment uncertainty loss |
| `model/diger.py:34-76` | `DigerVQLayer`: one learned sigma per residual level, `logits=-distance`, STE `ret@codebook`, residual recursion, commitment/codebook parts |
| `model/layers.py:315-318,348-359` | `RQLayer` factory for `diger`; `mean_sigma()` and `uncertainty_loss()` |
| `model/model.py:38-41,62-67` | decoder consumes the cumulative DIGER output; model exposes the uncertainty loss |
| `train_rqvae.py:366-381,403-405,495` | Stage 2 task loss drives the uncertainty term; chunk weighting; sigma/sigma_loss/sigma_final logging |
| `train_config.py:33`, `config/train_config.json:19` | only `VQ_TYPE=diger` added; no budget change |

Minimal Stage 2 adaptation, recorded here:

1. Only Stage 2 runs. The Stage 2 total task loss (reconstruction + quantization)
   drives `compute_uncertainty_loss`; the author's joint trainer uses its code
   loss. The regularizer formula and sigma parameter are unchanged.
2. The decoder consumes the cumulative quantized output directly; there is no
   extra rotation/reconstruction VJP.
3. Sinkhorn is not part of DIGER's assignment; the config keeps the frozen
   `SK_EPSILON` but `DigerVQLayer` selects by Gumbel argmax / eval argmax.
4. Training uses `hard=True` (the issue's pinned path); eval is deterministic
   `argmax(logits)`. Each level owns its sigma; the uncertainty loss uses their
   mean, as `ResidualVectorQuantizer` returns `mean_sigma`.

## Alignment evidence

27 behaviours, all passed; maximum absolute error 8.35e-7. The 3-level sigma VJP
worst case in the unit test is 2.03e-6 against a 1e-5 threshold; the difference
is float32 summation order between the candidate's squared-Euclidean registry
and the author's `l2` branch, not a formula change.

| behaviour | max abs error | threshold |
|---|---:|---:|
| single train hard/soft forward, sigma, logits grad, sigma grad | 0 | 1e-6 |
| single eval deterministic forward / sigma | 0 | 0 |
| uncertainty dual-segment loss and sigma grad (8-point grid) | 0 | 1e-7 |
| 3-level forward `x_q`, VQ loss, mean sigma, indices | 0 | 1e-5 / exact |
| 3-level input grad | 8.05e-7 | 1e-5 |
| 3-level codebook grads | 8.35e-7 | 1e-5 |
| 3-level sigma grads | 2.98e-7 (runner), 2.03e-6 (test) | 1e-5 |
| real RQVAE sigma grad | finite and non-zero | exact |

Evidence:
`results/research/issue354/mechanism_evidence/TIGER_2018_diger_rq/alignment/3867097baee9__0279bc86ba53__arXiv_2601_19711.json`.

## Real entry and reload

`check_entry` ran the real `train_rqvae.py` for one epoch on `cuda:0`:

| item | value |
|---|---|
| status | PASS |
| loss / recon / sigma_loss | 0.0383974 / 0.0005101 / 0.0376500 |
| raw unique / collision | 9,529 / 9,922 = 0.039609 |
| L1 / L2 / L3 unique | 256 / 256 / 255 |
| sigma initial → final (each level) | 1.0 → 0.9999933242797852 (delta −6.6757e-6) |
| items exported | 9,922 |
| checkpoint sha256 | `27f30b2f57c9496935212e24481f665aec2fd44c0a37ab239c672e65f8668c8c` |
| SID sha256 | `6e1cf0b4352b5af53cd78ef0999fb7aa273ffedc41b3aaad821e0703f02924c0` |
| reload differing items | 0 (fresh reload vs trainer) and 0 (two fresh reloads) |

Runtime note: the trainer's `set_seed` sets
`torch.set_float32_matmul_precision("high")`. A reload that leaves the default
`"highest"` flips 33 near-tie L3 assignments; with the trainer's precision the
export is identical. This is runtime state, not a checkpoint difference, and
`reload_check.py` calls `t.set_seed` before exporting.

## Commands

```bash
# candidate tests
cd stage2_RQ-VAE/reproduce/TIGER_2018_diger_rq
/home/wlia0047/ar57_scratch/wenyu/genrec_env_v2/bin/python3.9 -m pytest tests -q

# same-input/same-noise/same-gradient comparison
/home/wlia0047/ar57_scratch/wenyu/genrec_env_v2/bin/python3.9 results/research/issue775/alignment.py

# real-entry one-epoch smoke
/home/wlia0047/ar57_scratch/wenyu/genrec_env_v2/bin/python3.9 -c \
  "from tools.research.stage2.checks import check_entry; print(check_entry('stage2_RQ-VAE/reproduce/TIGER_2018_diger_rq'))"

# 9,922-item reload
/home/wlia0047/ar57_scratch/wenyu/genrec_env_v2/bin/python3.9 results/research/issue775/reload_check.py

# audit
/home/wlia0047/ar57_scratch/wenyu/genrec_env_v2/bin/python3.9 \
  .agent/skills/ten-mechanism-repro/scripts/audit_ten.py --repo . \
  --json results/research/issue775/AUDIT.json
```

The audit reports `DIGER [ALIGNED]`, with 14/14 groups aligned. No `/tmp`
artifacts were used; the smoke writes under
`results/stage2_RQ-VAE/_conformance/TIGER_2018_diger_rq/`.
