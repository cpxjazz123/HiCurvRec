# Issue #570 verdict — RicciSignedKernelRQ

## Outcome

- **Gate A (graphwedge): PASS**, `2,563` hits, `+112` over #501 and `+63` over #567.
- **Gate B (graphm3, zero-hand transfer): FAIL**, `2,173` hits, `−295` versus
  #488 graphm3. The failure is a quality regression, not an implementation or
  Stage4 failure.

## Gate A — graphwedge

| quantity | value |
|---|---:|
| Stage2 run | `stage2_eb01570b7c0a4dc58b6de3f9682a0a36` |
| SID SHA256 | `bdd496020a4fd46162265c2f6c54c4f631eca1de45667f224dafd48d6517b531` |
| collision | `0.0364845797` |
| L1 / L2 / L3 unique | `252 / 256 / 256` |
| Stage3 hits / Recall@10 | **`2,563` / `0.1034635879`** |
| Recall@5 | `0.0827950912` |
| vs #501 / #565 / #567 | `+112 / +93 / +63` |
| vs base_rq / R2 163 / R2 123 | `+470 / +13 / −3` |
| Stage4 | `PASS`, `archive_ready=true` |
| R2 | `r2:genrec/258/` |

Kernel: `gain=0.4050936609`, `beta_minus=0.6374290586`,
`beta_plus=0.2677458604`; `K_hyp ∈ [0.1552401548, 0.9735860198]`,
`K_sph ∈ [1.2021482192, 1.2652099489]`, total `K ∈ [0.1866216757, 1.2269007004]`.

## Gate B — graphm3

| quantity | value |
|---|---:|
| Stage2 run | `stage2_47fa6cd5447745d6ac49a2433140c42e` |
| SID SHA256 | `a0d40b91243a789a22ac8af0d264e30aa74b61232100a5d0b21dfc7b2e2612e0` |
| collision | `0.0750856682` |
| L1 / L2 / L3 unique | `252 / 256 / 256` |
| Stage3 hits / Recall@10 | **`2,173` / `0.0877200065`** |
| Recall@5 | `0.0708864847` |
| vs #488 graphm3 | **−295** |
| vs #551 / multi-scale m3 | `−116 / −188` |
| vs base_rq / R2 163 / R2 123 | `+80 / −377 / −393` |
| Stage4 | `PASS`, `archive_ready=true` |
| R2 | `r2:genrec/259/` |

Kernel: `gain=0.1609216872`, `beta_minus=0` (no negative-curvature pruning),
`beta_plus=0.0952247507`; `K_sph ∈ [1.0788059491, 1.0947006733]`, total
`K ∈ [1.0788059491, 1.0947006733]`.

## Hypotheses

- H37 (signed double kernel passes gate A on graphwedge) **SUPPORTED**.
- H38 (same kernel transfers to graphm3 without regression) **REFUTED**.
- The graphm3 loss is not caused by collapse: collision `0.0751`, Stage4/R2
  pass; it is a target-quality transfer failure. No retry, seed, ablation, or
  reference retraining was performed.
