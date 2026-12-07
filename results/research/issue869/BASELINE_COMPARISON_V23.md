# BASELINE_COMPARISON_V23 — external tokenizers vs K_geo v23 (frozen 2018 protocol)

Protocol filter: `n_eval = 24,772`, `num_epochs = 150`, completed epochs = 150; beam 20 and seed 42 are the frozen Stage3 constants. The table uses each arm's latest completed generation at the recorded HEAD; the `archived_in_ledger` flag in the JSON records whether that exact SID is in the R2 ledger.

| method | arm | generation | hits@10 | R@10 | R@5 | NDCG@10 | NDCG@5 | Δ vs base_rq | Δ vs v23 best | Δ vs v23 mean |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| base_rq | `TIGER_2018_base_rq` | `Nov-29-2026_17-30-44` | **2093** | 0.084491 | 0.070644 | 0.064968 | 0.060515 | +0 | -404 | -279.80 |
| LETTER (letter5) | `TIGER_2018_letter5_rq` | `Dec-07-2026_21-58-25` | **1704** | 0.068787 | 0.059341 | 0.053650 | 0.050596 | -389 | -793 | -668.80 |
| CoST (cost3) | `TIGER_2018_cost3_rq` | `Dec-06-2026_04-41-45` | **2283** | 0.092161 | 0.077951 | 0.073117 | 0.068550 | +190 | -214 | -89.80 |
| QuaSID (quasid2) | `TIGER_2018_quasid2_rq` | `Dec-06-2026_07-32-13` | **2383** | 0.096197 | 0.078920 | 0.073511 | 0.067944 | +290 | -114 | +10.20 |
| HG-Rec (hgrec3) | `TIGER_2018_hgrec3_rq` | `Dec-08-2026_04-41-36` | **1686** | 0.068061 | 0.056354 | 0.052978 | 0.049228 | -407 | -811 | -686.80 |
| Guided | `TIGER_2018_guided_rq` | `Dec-06-2026_09-31-38` | **2135** | 0.086186 | 0.072259 | 0.066295 | 0.061786 | +42 | -362 | -237.80 |
| DRQ (drqk) | `TIGER_2018_drqk_rq` | `Dec-06-2026_11-08-21` | **2024** | 0.081705 | 0.067899 | 0.063277 | 0.058822 | -69 | -473 | -348.80 |
| R3-VAE | `TIGER_2018_r3_rq` | `Dec-06-2026_14-09-20` | **1922** | 0.077588 | 0.065518 | 0.061809 | 0.057903 | -171 | -575 | -450.80 |
| GRIT (grit3) | `TIGER_2018_grit3_rq` | `Dec-06-2026_15-28-08` | **1982** | 0.080010 | 0.066204 | 0.061072 | 0.056608 | -111 | -515 | -390.80 |
| Rotation Trick (rot2) | `TIGER_2018_rot2_rq` | `Dec-08-2026_03-30-54` | **1735** | 0.070039 | 0.058534 | 0.054974 | 0.051304 | -358 | -762 | -637.80 |
| QINCo (qinco3) | `TIGER_2018_qinco3_rq` | `Dec-05-2026_21-35-59` | **2070** | 0.083562 | 0.072461 | 0.068513 | 0.064934 | -23 | -427 | -302.80 |
| K_geo v23 (wedge) | `TIGER_2018_graphwedge_geokernel_v22_rq` | `Dec-08-2026_00-03-51` | **2497** | 0.100799 | 0.080656 | 0.073361 | 0.066875 | +404 | +0 | +124.20 |
| K_geo v23 (m4) | `TIGER_2018_graphm4_geokernel_v20_rq` | `Dec-07-2026_22-24-51` | **2372** | 0.095753 | 0.077709 | 0.072294 | 0.066495 | +279 | -125 | -0.80 |
| K_geo v23 (m3) | `TIGER_2018_graphm3_geokernel_v23_rq` | `Dec-08-2026_01-12-45` | **2414** | 0.097449 | 0.077345 | 0.071436 | 0.064917 | +321 | -83 | +41.20 |
| K_geo v23 (recip) | `TIGER_2018_graphrecip_geokernel_v23_rq` | `Dec-08-2026_01-45-51` | **2289** | 0.092403 | 0.074600 | 0.068187 | 0.062449 | +196 | -208 | -83.80 |
| K_geo v23 (ffl) | `TIGER_2018_graphffl_geokernel_v23_rq` | `Dec-08-2026_02-23-32` | **2292** | 0.092524 | 0.075044 | 0.069756 | 0.064159 | +199 | -205 | -80.80 |

Archived-generation note (R2 ledger SID differs from the latest completed run): LETTER (letter5): latest 1704 vs archived 2533 (Dec-02-2026_00-58-47); CoST (cost3): latest 2283 vs archived 1567 (Dec-02-2026_19-58-52); QuaSID (quasid2): latest 2383 vs archived 1845 (Dec-02-2026_02-44-49); HG-Rec (hgrec3): latest 1686 vs archived 1838 (Dec-02-2026_18-53-54); Guided: latest 2135 vs archived 1575 (Dec-01-2026_20-32-04); DRQ (drqk): latest 2024 vs archived 1980 (Dec-01-2026_03-56-38); GRIT (grit3): latest 1982 vs archived 1965 (Dec-02-2026_04-53-06); Rotation Trick (rot2): latest 1735 vs archived 2020 (Dec-02-2026_06-08-12); QINCo (qinco3): latest 2070 vs archived 1512 (Dec-02-2026_16-40-57).

base_rq = 2093; K_geo v23 five-arm mean = 2372.80; best v23 arm = 2497.