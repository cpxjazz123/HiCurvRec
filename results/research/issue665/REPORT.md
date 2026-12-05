# Issue #665 report — FFL v2 migration

## Verdict

**Negative for the directed-FFL motif.** The trace-complete official Stage3 run is **2,253 / 24,772** hits (`R@10 = 0.0909494591`), below the frozen FFL baseline #498 **2,304** by **−51 hits (−0.2059 pp)**. The m4 gain (+98) does not transfer to FFL; the v2 kernel's effect is motif-dependent.

## Stage2

| item | value |
|---|---|
| run | `stage2_bb8019d722534795a83d061eb6f2ca0f` |
| recipe | 4 ranks × 1024, grad-accum 1, global batch 4096, 1000 epochs, seed 42 |
| wall time | 49 s |
| SID | `…/result/item_sids.json`, sha256 `a9ff36aa68536f795b728c540532af6eb4faf2a916eb1f4b3b79bbe34b826204` |
| collision | `0.0746825` (train count), `0.0743802` (layer record) |
| occupancy | `[239, 256, 256]`; L1 max bucket 193 |
| `l1_hard_er` | `11.8158723` |
| prefix hit | positive `0.0896980`, negative `0.0075913` |
| L3 refinement gain | `1.0493688` bits |
| distinct | L2 prefixes `5635`, trigrams `9184`, full `9922` |
| target | `results/research/issue665/graphffl_overlapdamp_v2_coords.npz`, sha256 `26d5e714…`, digest `1bf46a2e…`, coverage `0.7490425` |
| mechanism | `beta_minus=0`, `beta_plus=0.1191657`; Jaccard mean `0.0369574`; kernel weight mean `1.0589368`; motif edges `136,034`; valid nodes `7,432` |

## Stage3

### Validity / rerun disclosure

The first completed generation `Dec-05-2026_20-53-14` used the stale frozen trainer (`stage3_trainer_sha256=a0780…`) and produced **2,141** hits with no `decode_trace_shards`; it is **rejected for archive/verdict** because the required six-piece trace cannot be produced from it (independent replay mismatched 918 ranks). It is retained as a diagnostic only.

The official generation `Dec-05-2026_21-09-24` used the current trainer (`8361…`), wrote four trace shards, and is the only run used below. Both runs are below 2,304, so the sign of the FFL result is robust; the 112-hit run spread is larger than the −51 delta and is recorded as a reproducibility limit.

| item | value |
|---|---|
| generation | `Dec-05-2026_21-09-24` |
| hits / rows | **2,253 / 24,772** |
| R@10 | `0.0909494591` |
| R@5 | `0.0735911513` |
| Stage4 | PASS (`audit_20261205T101920Z`), `archive_ready=true`, `issues=[]` |
| R2 | `r2:genrec/357/` |
| trace identity | `rank_mismatches=0`, four shards, 24,772 rows |

### Paired against references

| reference | hits | delta | delta pp | gained | lost |
|---|---:|---:|---:|---:|---:|
| FFL #498 | 2,304 | **−51** | −0.2059 | 403 | 454 |
| base_rq | 2,093 | +160 | +0.6459 | 828 | 668 |
| R2 163 | 2,550 | −297 | −1.1989 | 388 | 685 |
| R2 123 | 2,566 | −313 | −1.2635 | 540 | 853 |
| #647 graphwedge | 2,578 | −325 | −1.3120 | 403 | 728 |
| #648 graphm3 | 2,301 | −48 | −0.1938 | 448 | 496 |
| #663 graphm4 | 2,404 | −151 | −0.6096 | 414 | 565 |

### First-loss and conditional rates

| item | value |
|---|---|
| first loss L1 / L2 / L3 / full | 12,630 / 7,919 / 1,171 / 799 |
| conditional L2\|L1 | 0.3478010 |
| conditional L3\|L2 | 0.7227090 |
| conditional full\|L3 | 0.7382045 |
| zero-hit share L1 / L2 / L3 / full | 0.5098498 / 0.8295253 / 0.8767964 / 0.9090505 |

## Stage-two summary

| motif | baseline | v2 hits | delta | decision |
|---|---:|---:|---:|---|
| m4 (4-ring) | 2,306 | 2,404 | **+98** | positive |
| m3 (triangle) | 2,468 | 2,301 | −167 | negative |
| FFL (directed) | 2,304 | 2,253 | **−51** | negative |

The v2 kernel is not universally beneficial: positive on m4, negative on m3 and FFL. No tuning or rerun is performed to change the FFL sign.
