# Issue #369 REPORT

## Identity

| Item | Value |
|---|---|
| Issue | #369 Replace `TIGER_2018_beh_rq` pair supervision with coarse-code two-hop diffusion matching |
| Stage2 arm | `TIGER_2018_hop2diff_rq` |
| Formal Stage2 run | `stage2_622dd46d44774a5999d5aa3a43f2a30e` (deterministic KMeans init) |
| SID | `results/stage2_RQ-VAE/_runs/stage2_622dd46d44774a5999d5aa3a43f2a30e/TIGER_2018_hop2diff_rq/result/item_sids.json` |
| SID sha256 | `8f66adfaf84b1ad65c7a81ccb8b917d03e675bf6c6f54441e60f28654a03965c` |
| Stage3 generation | `results/stage3_T5Train/TIGER_2018_hop2diff_rq/logs/Amazon_2018_Instruments/Dec-01-2026_14-02-05` |
| Stage3 layout | DDP4 (`world_size=4`, global train batch 16,384, infer 1,024) |
| Trace | `decode_trace.npz`, 24,772 rows, `rank_mismatches=0`, captured during the actual test beam |
| Frozen targets | `results/research/issue369/hop2diff_targets.npz`, content digest `396e658b...` |

## Stage2 (1000 epochs, seed 42, four cards)

- three-code collision `0.387321` (< 0.40 gate)
- codebook occupancy L1/L2/L3 `23 / 112 / 245` (L1 degeneration)
- L1 Hard ER `1.5292`; L1 positive/negative hit `0.3458 / 0.2261`
- distinct L2 prefixes `465`; distinct L3 triples `6,079`; L3 refinement gain `4.7497` bits
- quantisation error `0.104` (warning), effective rank `4.14`
- layer record `results/stage2_RQ-VAE/TIGER_2018_hop2diff_rq/stage2_metrics/8f66adfa....json`

## Stage3 (150 epochs, seed 42, beam 20, DDP4)

| Metric | hop2diff | base_rq (R2 119) | beh_rq (R2 123) |
|---|---:|---:|---:|
| `test_R@10` | **0.079525** | 0.084491 | 0.103585 |
| `test_R@5` | 0.068545 | — | 0.082714 |
| final top-10 correct L1 | 15,241 | 5,537 | 7,107 |
| final top-10 correct L2 | 4,995 | 2,427 | 3,051 |
| `L2 \| L1` | 0.3277 | 0.4383 | 0.4293 |
| `L3 \| L2` | 0.4392 | 0.8826 | 0.8538 |
| full SID in top-10 | 1,970 | 2,093 | 2,566 |

Paired user-cluster bootstrap (2,000 draws):

- hop2diff − base: `−0.004965`, 95% CI `[−0.007912, −0.002098]`
- hop2diff − beh: `−0.024059`, 95% CI `[−0.027047, −0.020951]`

Trace (actual test beam):

| Stage first lost | rows | share |
|---|---:|---:|
| step1 (L1) | 4 | 0.00016 |
| step2 (L2) | 13,789 | 0.5566 |
| step3 (L3) | 7,856 | 0.3171 |
| final20 (item map) | 850 | 0.0343 |
| survived all | 2,273 | 0.0918 |

L1 rank median = 1.0.

## Interpretation

The mechanism removed the L1 bottleneck almost completely in beam terms (only 4 rows lost at step 1) and raised
final top-10 L1 presence from 5,537/7,107 to 15,241. But the first-level codebook collapsed to 23 of 256 codes,
so L2 and L3 lost refinement power (`L2|L1` 0.328, `L3|L2` 0.439) and full `R@10` decreased. This is a valid
negative result: L1 retention is not sufficient, and coarse-code over-smoothing trades away hierarchy.

## Run-chain note

- `stage2_9cac1ded...` (collision 0.3439) was the first formal run, but its Stage3 generation mixed rank-0
  best-checkpoint and rank-1..3 final-epoch weights; that generation is invalid and not archived.
- `stage2_af4491e5...` (collision 0.4461) was a forced rerun with a nondeterministic KMeans init; it failed the gate.
- `stage2_622dd46d...` (collision 0.3873) uses `KMeans(random_state=42)` and is the formal run above.
