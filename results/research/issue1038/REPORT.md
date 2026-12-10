# Issue #1038 — second segment (recip first, early stop)

## Lock
- Code SHA `8498de2aa4`; HEAD `77f38cdff` differs only in `results/research/issue1035` docs:
  `git diff 8498de2aa4..HEAD -- stage2_RQ-VAE tools stage3_T5Train assets` is empty.
- `results/research/issue1036/recip_u1b_target.npz` SHA-256
  `6b75eb83097692d359c7ef79c3d194fe47f93543c44c4cafad0cc3ff5b1a5376` equals the identity
  `target_sha256`. `model/*.py` zero diff stands from #1037 (20/20).

## Stage2 (recip, single card)
| field | value |
|---|---|
| run | `stage2_8efe61a33b0f45bcbf0c7aa5bc4f9306` |
| wall | 142.3 s, 1000 epochs, exit 0 |
| layout | `world_size=1`, micro 1024, accumulation 4, global **4096** |
| deterministic gate | PASSED (2x10 epochs; first_batch/init/epoch_loss/SID hashes equal) |
| SID | `dd7582ca…f317`, 9,922 items |
| L1 / L2 / L3 collision | 0.9756 / 0.4326 / **0.0756** |
| occupancy L1/L2/L3 | 242 / 256 / 256 codes; max bucket 296 / 31 / 25 |
| `l1_hard_er` | **13.4431** (positive 0.09567, negative 0.007117) |
| L2 prefixes / trigrams / full | 5,630 / 9,172 / 9,922 |
| L3 refinement gain | 1.0680 bits |
| kernel | kappa 0.6005, p 0.5913 / 1.0 / 1.6912, 1,952 unique p, 7,156 operator edges, K active |
| target | `recip_u1b_identity.json`, digest `011a4983…`, coverage 0.2068 |

Framework note: `completion_receipt.json` labels `world_size=4`; the trainer
`train_start` record and `graphcoord_summary.json` both say `world_size=1`,
`single_card=true`. The trainer record is authoritative here.

## SID admission
`python -m tools.research.stage2.sid_quality`: `allow=true`, collision 0.0756 < 0.40,
quant_error 0.0526, effective_rank 4.107, no warnings.

## Stage3 (recip, single card, formal)
| field | value |
|---|---|
| generation | `Dec-11-2026_05-18-25` |
| epochs / world | 150 / 1 |
| determinism gate | PASSED (2x2 epochs; loss + checkpoint hashes equal) |
| checkpoint SHA | `f594ed1892eda1724769b351bb70ca91e5feef3b13aca2e45e4636133a1bee3e` |
| `test_recall@10` | 0.0704424 (1,745 / 24,772) |
| recall@5 | 0.0582916 |
| trace | `decode_trace.npz`, shards, manifest, `decode_trace_table.csv`; 24,772 rows, `rank_mismatches=0`, merged r10 equals test_final |
| predictions | `rank0.jsonl`, 24,772 rows |

Two earlier Stage3 launches were count-only and are **diagnostic only**: launch 1 inherited
`GENREC_COUNT_ONLY=1` from the stage3 MCP server environment; launch 2 inherited it from a
stale warm daemon. The daemon was killed and launch 3 ran with `stage3_count_only` absent,
producing the full trace. All three are seed 42 and the formal checkpoint SHA matches the
count-only runs exactly, so no seed/model variation was introduced.

Layer diagnostics from the in-test trace:

| level | survived | first loss (cumulative) | conditional |
|---|---:|---:|---|
| L1 | 9,317 | 15,455 | — |
| L2 | 2,722 | 22,050 | L2\|L1 = 0.2922 |
| L3 | 2,239 | 22,533 | L3\|L2 = 0.8226 |
| full | 1,745 | 23,027 | — |

Zero-hit share by level: L1 0.6239, L2 0.8901, L3 0.9096. `er = 13.4431`.

## Verdict
| metric | value |
|---|---:|
| hits@10 | **1,745** |
| Phase 1 baseline (2136-hit run, traced) | 2,136 |
| S_single | 2,166 |
| delta vs baseline | **-391** |
| delta vs S_single | **-421** |
| label | **NEGATIVE** |

Paired row comparison against the Phase 1 baseline generation
(`TIGER_2018_graphrecip_k64_base_rq/…/Dec-10-2026_05-53-27`): 1,296 shared hits,
449 gained, 840 lost, paired delta -391.

**Early stop executed**: per the issue, no Stage2/Stage3 was run for m4, wedge, ffl or m3.
A next-version first-segment (mechanism) issue is required; U1/U1b must not be tuned or
re-parameterised. No Stage4, no R2, no replay, no alternate seeds.
