# PAPER MAIN TABLES — five-motif K_geo v23 vs frozen baselines

All five arms: shared zero-hand-tuned K_geo v23 operator, four-card Stage2 (1000 epochs, global batch 4096, seed 42), frozen Stage3 (150 epochs, beam 20, in-test trace).

## Table A — final results and gains

| motif | arm | baseline (hits) | Δ vs baseline | Stage-1 (hits) | Δ vs Stage-1 | best historical single kernel (hits) | Δ | hits@10 | R@10 | R@5 | NDCG@10 | NDCG@5 |
|---|---|---|---:|---|---:|---|---:|---:|---:|---:|---:|---:|
| graphwedge | `TIGER_2018_graphwedge_geokernel_v22_rq` | #501 (2451) | +46.00 | #604 (Stage-1) (2611) | -114 | v11 #786 (2569) | -72 | **2497** | 0.100799 | 0.080656 | 0.073361 | 0.066875 |
| graphm4 | `TIGER_2018_graphm4_geokernel_v20_rq` | #495 (2306) | +66.00 | #663 (Stage-1) (2404) | -32 | v5 #754 (2368) | +4 | **2372** | 0.095753 | 0.077709 | 0.072294 | 0.066495 |
| graphm3 | `TIGER_2018_graphm3_geokernel_v23_rq` | #653 (3 seeds) mean 2301.33 (seeds 2367/2237/2300) | +112.67 | #579 (Stage-1) (2366) | +48 | v7 #763 (2377) | +37 | **2414** | 0.097449 | 0.077345 | 0.071436 | 0.064917 |
| graphrecip | `TIGER_2018_graphrecip_geokernel_v23_rq` | #719 (3 seeds) mean 2234.33 (seeds 2104/2227/2372) | +54.67 | #729 (Stage-1) (2282) | +7 | v9 #772 (2266) | +23 | **2289** | 0.092403 | 0.074600 | 0.068187 | 0.062449 |
| graphffl | `TIGER_2018_graphffl_geokernel_v23_rq` | #700 (3 seeds) mean 2279.00 (seeds 2307/2206/2324) | +13.00 | #683 (Stage-1) (2321) | -29 | v9 #774 (2437) | -145 | **2292** | 0.092524 | 0.075044 | 0.069756 | 0.064159 |

## Table B — paired win/loss on the same 24,772 rows

| motif | baseline (gained/lost; seed a where 3 seeds exist) | Stage-1 | best historical | base_rq 2,093 | R2 163 2,550 | R2 123 2,566 |
|---|---|---|---|---|---|---|
| graphwedge | +46 (508/462) | -114 (400/514) | -72 (380/452) | +404 (965/561) | -53 (431/484) | -69 (642/711) |
| graphm4 | +66 (454/388) | -32 (382/414) | +4 (431/427) | +279 (896/617) | -178 (406/584) | -194 (634/828) |
| graphm3 | +47 (443/396) | +48 (427/379) | +37 (456/419) | +321 (912/591) | -136 (429/565) | -152 (622/774) |
| graphrecip | +185 (504/319) | +7 (373/366) | +23 (375/352) | +196 (837/641) | -261 (363/624) | -277 (568/845) |
| graphffl | -15 (415/430) | -29 (435/464) | -145 (331/476) | +199 (830/631) | -258 (349/607) | -274 (555/829) |

## Table C — first-loss distribution and conditionals

| motif | L1 | L2 | L3 | full SID | L2\|L1 | L3\|L2 |
|---|---:|---:|---:|---:|---:|---:|
| graphwedge | 12474 | 7727 | 1268 | 806 | 0.3717 | 0.7226 |
| graphm4 | 12419 | 7964 | 1308 | 709 | 0.3553 | 0.7020 |
| graphm3 | 12292 | 8174 | 1047 | 845 | 0.3450 | 0.7569 |
| graphrecip | 12681 | 7343 | 1674 | 785 | 0.3927 | 0.6474 |
| graphffl | 13600 | 7493 | 691 | 696 | 0.3293 | 0.8122 |

## Table D — Stage2 codebook diagnostics

| motif | l1_hard_er | L1/L2/L3 collision | occupancy | P / N | C (bits) |
|---|---:|---|---:|---:|---:|
| graphwedge | 15.3925 | 0.9751/0.3552/0.0419 | [247, 256, 256] | 0.091999 / 0.005977 | 2.1679 |
| graphm4 | 13.0519 | 0.9746/0.3439/0.0364 | [252, 256, 256] | 0.075933 / 0.005818 | 2.9605 |
| graphm3 | 13.2553 | 0.9756/0.4298/0.0790 | [242, 256, 256] | 0.091313 / 0.006889 | 2.2483 |
| graphrecip | 18.9516 | 0.9752/0.3756/0.0519 | [246, 255, 256] | 0.111053 / 0.005860 | 1.7949 |
| graphffl | 11.2370 | 0.9744/0.2685/0.0250 | [254, 256, 256] | 0.058978 / 0.005249 | 2.8696 |

Reference rows: base_rq 2,093; R2 163 2,550; R2 123 2,566 (24,772 rows).

