# Five-motif K_geo v23 — paper-level summary

| motif | arm | Git SHA | issue | run_id | SID sha12 | target sha12 |
|---|---|---|---|---|---|---|
| graphwedge | `TIGER_2018_graphwedge_geokernel_v22_rq` | `5ba9ae1218` | #836 | `stage2_78c61f22fc7b4f4cb5f905fdc5f305d6` | `f7d1faf4dc33` | `59a717cc079a` |
| graphm4 | `TIGER_2018_graphm4_geokernel_v20_rq` | `94caa70ce9` | #828 | `stage2_0ea980d6231c447cbe76278d82c7367e` | `4982fe4a2dea` | `7fbf2a332130` |
| graphm3 | `TIGER_2018_graphm3_geokernel_v23_rq` | `a628e57d0d` | #840 | `stage2_1b0ea505654247c9a775cc3b706c3112` | `2dde0aa605a1` | `d9ae32121a5c` |
| graphrecip | `TIGER_2018_graphrecip_geokernel_v23_rq` | `967e3b6238` | #844 | `stage2_2a9c8e97e6b0424a886855bc812e6728` | `c321a59e24e4` | `e662d6d174a6` |
| graphffl | `TIGER_2018_graphffl_geokernel_v23_rq` | `a29c6a4015` | #848 | `stage2_bd6f081ec34c49bb968de9fcb4b30b71` | `0679167b04ac` | `e2db5b2807ce` |

| motif | l1_hard_er | L1/L2/L3 col | occupancy | P / N | C (bits) | Stage3 hits | R@10 | R@5 | NDCG@10 | NDCG@5 |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| graphwedge | 15.3925 | 0.9751/0.3552/0.0419 | [247, 256, 256] | 0.091999 / 0.005977 | 2.1679 | 2497 | 0.100799 | 0.080656 | 0.073361 | 0.066875 |
| graphm4 | 13.0519 | 0.9746/0.3439/0.0364 | [252, 256, 256] | 0.075933 / 0.005818 | 2.9605 | 2372 | 0.095753 | 0.077709 | 0.072294 | 0.066495 |
| graphm3 | 13.2553 | 0.9756/0.4298/0.0790 | [242, 256, 256] | 0.091313 / 0.006889 | 2.2483 | 2414 | 0.097449 | 0.077345 | 0.071436 | 0.064917 |
| graphrecip | 18.9516 | 0.9752/0.3756/0.0519 | [246, 255, 256] | 0.111053 / 0.005860 | 1.7949 | 2289 | 0.092403 | 0.074600 | 0.068187 | 0.062449 |
| graphffl | 11.2370 | 0.9744/0.2685/0.0250 | [254, 256, 256] | 0.058978 / 0.005249 | 2.8696 | 2292 | 0.092524 | 0.075044 | 0.069756 | 0.064159 |

| motif | generation | checkpoint sha12 | first L1/L2/L3/full | L2\|L1 | L3\|L2 | baseline | Δ hits | Stage4 | R2 |
|---|---|---|---:|---:|---:|---|---:|---|---|
| graphwedge | `Dec-08-2026_00-03-51` | `68efd9ce7f13` | 12474/7727/1268/806 | 0.3717 | 0.7226 | #501 2451 | +46.0 | audit_20261207T131253Z | r2:genrec/428/ |
| graphm4 | `Dec-07-2026_22-24-51` | `a40d50a16e07` | 12419/7964/1308/709 | 0.3553 | 0.7020 | #495 2306 | +66.0 | audit_20261207T113332Z | r2:genrec/425/ |
| graphm3 | `Dec-08-2026_01-12-45` | `aeb1bfc43592` | 12292/8174/1047/845 | 0.3450 | 0.7569 | #653 2301 | +112.7 | audit_20261207T142207Z | r2:genrec/431/ |
| graphrecip | `Dec-08-2026_01-45-51` | `055de36f584b` | 12681/7343/1674/785 | 0.3927 | 0.6474 | #719 2234 | +54.7 | audit_20261207T145532Z | r2:genrec/432/ |
| graphffl | `Dec-08-2026_02-23-32` | `3e815650f32b` | 13600/7493/691/696 | 0.3293 | 0.8122 | #700 2279 | +13.0 | audit_20261207T153214Z | r2:genrec/433/ |

All five arms share the zero-hand-tuned K_geo mechanism, four-card Stage2 (1000 epochs, global batch 4096, seed 42), frozen Stage3 (150 epochs, beam 20, in-test trace) and were audited PASS with archive_ready=true before the six-piece R2 upload.

