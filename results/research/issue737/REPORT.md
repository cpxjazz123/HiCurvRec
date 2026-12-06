# Issue #737 — Rotation Trick 对齐版完整 Stage2/Stage3

## Identity
- ARM: `stage2_RQ-VAE/reproduce/TIGER_2018_rot2_rq`
- candidate commit: `7e92c727cb396f37bb81a8ef27b3bbd0346a6ac4`
- source digest: `4467b182020a348c696da6e21ad7ae2fbb1584249a03c431fe44a9217fb785fa`
- config SHA-256: `1a236440215c87051bd920e98bf9828b32e14fec3bbf0919a3f4593e8e35fc19`
- `audit_ten.py`: **10/10 ALIGNED**; Rotation evidence `7e92c727cb39__1a236440215c__issue736.json`.

## Stage2 (single card)
| item | value |
|---|---:|
| run ID | `stage2_e2efdce3ff5b4ba0b03e5bfaa7ba7d4b` |
| protocol | world 1, batch 4096/step (global 4096), 1000 epochs, seed 42 |
| SID SHA-256 | `11f3560f6f3b9a4fb408efc382b0860e6bb7131c6c4da1e1a4a90ef5ea94f226` |
| checkpoint SHA-256 | `a049e3f9abdcc104983b0d3e762b14ab89bf1da5e118128fb8e3fb20801ed745` |
| raw collision | 0.4224955 (raw unique 5,730 / 9,922) |
| three-code collision | **0.4226970** (5,728 / 9,922) |
| layer occupancy L1/L2/L3 | 60 / 93 / 256 |
| full SID unique / width | 9,922 / 4 |
| L1 Hard ER | 4.2730366 |
| L1 positive/negative | 0.1541660 / 0.0360788 |
| distinct L2 prefixes | 1,080 |
| L3 refinement gain | 3.6993785 bits |
| reload | `same_l1=1.0`, `same_l3=1.0`, `differing_items=0` |

## Stage3 (single card)
| item | value |
|---|---:|
| generation | `Dec-06-2026_16-35-49` |
| trainer SHA-256 | `a0780aa6892b694538de2265172e0691fe48cb425c2f2757d4d21c1b1f9ecd96` |
| beam SHA-256 | `22632b0cf42d4cd4c43ca089ab4b5a77e5472aaf00c308d4e87c8449106a8df6` |
| world / batch / infer | 1 / 4096 / 512 |
| epochs / seed / beam | 150 / 42 / 20 |
| n_eval | 24,772 |
| Recall@10 | **1,877** (0.0757710318) |
| Recall@5 | 1,602 (0.0646697885) |
| NDCG@10 / NDCG@5 | 0.0599161273 / 0.0563456925 |
| checkpoint SHA-256 | `94bb506ae95d90b239e7d0432aae9ba19b6f0b42e07adcb817de7f3487d0812c` |
| collision waiver | `true` (0.4227 ≥ 0.40) |

## Artifact note
The fixed snapshot `9956a50d` predates in-test decode tracing; `predictions/` and `test_final.json` exist, but `decode_trace.npz` / `decode_trace_table.csv` were not generated. No replay/backfill was performed.

## Verdict
Stage2 and Stage3 completed under the fixed single-card protocol and are recorded. The SID exceeded the 0.40 collision gate and entered Stage3 only with the explicit waiver; Recall@10 is 1,877. No tuning, repeat run, or metric-driven change.
