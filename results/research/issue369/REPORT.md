# Issue #369 REPORT

## Identity

| Item | Value |
|---|---|
| Issue | #369 Replace `TIGER_2018_beh_rq` pair supervision with coarse-code two-hop diffusion matching |
| Stage2 arm | `TIGER_2018_hop2diff_rq` |
| Stage2 run | `stage2_9cac1ded355c4f8bbb44df93f40d8123` |
| SID | `results/stage2_RQ-VAE/_runs/stage2_9cac1ded355c4f8bbb44df93f40d8123/TIGER_2018_hop2diff_rq/result/item_sids.json` |
| SID sha256 | `a155a0f0135fd59a3289cd0ca0573e2f2309631965ade9eaa07b2763564d86b2` |
| Stage3 run | `results/stage3_T5Train/TIGER_2018_hop2diff_rq/logs/Amazon_2018_Instruments/Dec-01-2026_12-46-06` |
| Frozen graph | `results/research/issue369/hop2diff_targets.npz` content digest `396e658bd3062f8bbde87e5c97f76199d264c668cce9ffab7877114265377b41` |

## Stage2 (1000 epochs, seed 42, four cards, 33.2 s)

- three-code collision: `0.343883` (< 0.40 gate)
- codebook occupancy L1/L2/L3: `40 / 157 / 253` (L1 degeneration, see verdict)
- L1 Hard ER `1.5633`; L1 positive/negative hit `0.4104 / 0.2625`
- distinct L2 prefixes `588`; distinct L3 triples `6,509`; L3 refinement gain `4.7088` bits
- layer record: `results/stage2_RQ-VAE/TIGER_2018_hop2diff_rq/stage2_metrics/a155a0f0....json`
- SID quality gate: quantisation error `0.1039` (warning > 0.100), effective rank `4.14`

## Stage3 (150 epochs, seed 42, beam 20, four cards)

| Metric | hop2diff | base_rq (R2 119) | beh_rq (R2 123) |
|---|---:|---:|---:|
| `test_R@10` | **0.079041** | 0.084491 | 0.103585 |
| `test_R@5` | 0.067496 | — | 0.082714 |
| `test_ndcg@10` | 0.062459 | — | 0.076578 |
| final top-10 with correct L1 | 18,036 | 5,537 | 7,107 |
| `L2 | L1` | 0.2928 | 0.4383 | 0.4293 |
| `L3 | L2` | 0.3946 | 0.8826 | 0.8538 |
| full SID in top-10 | 1,958 | 2,093 | 2,566 |

Paired user-cluster bootstrap (2,000 draws):

- hop2diff − base: `−0.005450`, 95% CI `[−0.008397, −0.002663]`
- hop2diff − beh: `−0.024544`, 95% CI `[−0.027773, −0.021355]`

## Interpretation (frozen, no tuning per §19g)

The mechanism did exactly what it was designed to do at L1: final top-10 L1 presence rose from
5,537 (base) / 7,107 (beh) to 18,036, and L1 first dropout fell from 19,235 / 17,665 to 6,736. But the
first codebook collapsed to 40 of 256 codes, so L2 and L3 lost discriminative power: `L2 | L1` fell to
0.293 and `L3 | L2` to 0.395. The bottleneck moved from L1 to L2/L3 and full `R@10` decreased.

Valid conclusion: coarse-code two-hop diffusion matching changes the first-code ordering as intended
but over-smooths the coarse codebook; L1 retention alone is not sufficient for recall. This is a
scientifically valid negative result; the frozen recipe is not re-tuned.
