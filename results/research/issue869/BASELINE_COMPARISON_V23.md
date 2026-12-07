# BASELINE_COMPARISON_V23 — external tokenizers vs K_geo v23 (frozen 2018 protocol)

Protocol filter: `n_eval = 24,772`, `num_epochs = 150`, completed epochs = 150; beam 20 and seed 42 are the frozen Stage3 constants. Roster: `base_rq`, every canonical external-method tree under `stage2_RQ-VAE/reproduce/` with a completed protocol-matching generation (21 arms; `TIGER_2018_hidvae_rq` has no completed `test_final.json` and is recorded as excluded), and the five K_geo v23 arms. One row per arm; `DRQ` and `DRQ+CL` are two separately completed arms of arXiv:2606.01844. The table uses each arm's latest completed generation at the recorded HEAD; the `archived_in_ledger` flag in the JSON records whether that exact SID is in the R2 ledger.

| method | arm | generation | hits@10 | R@10 | R@5 | NDCG@10 | NDCG@5 | Δ vs base_rq | Δ vs v23 best | Δ vs v23 mean |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| base_rq | `TIGER_2018_base_rq` | `Nov-29-2026_17-30-44` | **2093** | 0.084491 | 0.070644 | 0.064968 | 0.060515 | +0 | -404 | -279.80 |
| AdaSID | `TIGER_2018_adasid_rq` | `Dec-07-2026_22-54-16` | **1843** | 0.074399 | 0.062813 | 0.058821 | 0.055091 | -250 | -654 | -529.80 |
| CoST | `TIGER_2018_cost3_rq` | `Dec-06-2026_04-41-45` | **2283** | 0.092161 | 0.077951 | 0.073117 | 0.068550 | +190 | -214 | -89.80 |
| DIGER | `TIGER_2018_diger_rq` | `Dec-07-2026_00-42-46` | **1791** | 0.072299 | 0.064226 | 0.060662 | 0.058082 | -302 | -706 | -581.80 |
| DRQ+CL | `TIGER_2018_drqcl_rq` | `Dec-08-2026_00-43-53` | **1495** | 0.060350 | 0.049855 | 0.046287 | 0.042910 | -598 | -1002 | -877.80 |
| DRQ | `TIGER_2018_drqk_rq` | `Dec-06-2026_11-08-21` | **2024** | 0.081705 | 0.067899 | 0.063277 | 0.058822 | -69 | -473 | -348.80 |
| GHRQ-VAE | `TIGER_2018_geohrq_rq` | `Dec-06-2026_20-20-30` | **1286** | 0.051913 | 0.040853 | 0.037750 | 0.034096 | -807 | -1211 | -1086.80 |
| GRIT-VQ | `TIGER_2018_grit3_rq` | `Dec-06-2026_15-28-08` | **1982** | 0.080010 | 0.066204 | 0.061072 | 0.056608 | -111 | -515 | -390.80 |
| Guided SID | `TIGER_2018_guided_rq` | `Dec-06-2026_09-31-38` | **2135** | 0.086186 | 0.072259 | 0.066295 | 0.061786 | +42 | -362 | -237.80 |
| HG-Rec | `TIGER_2018_hgrec3_rq` | `Dec-08-2026_04-41-36` | **1686** | 0.068061 | 0.056354 | 0.052978 | 0.049228 | -407 | -811 | -686.80 |
| HyperVQ | `TIGER_2018_hypervq_rq` | `Dec-07-2026_03-22-52` | **1849** | 0.074641 | 0.065558 | 0.062272 | 0.059355 | -244 | -648 | -523.80 |
| HypRQ-VAE | `TIGER_2018_hyprq_rq` | `Dec-06-2026_18-32-09` | **2032** | 0.082028 | 0.067092 | 0.062352 | 0.057545 | -61 | -465 | -340.80 |
| LETTER | `TIGER_2018_letter5_rq` | `Dec-07-2026_21-58-25` | **1704** | 0.068787 | 0.059341 | 0.053650 | 0.050596 | -389 | -793 | -668.80 |
| MME-SID | `TIGER_2018_mmesid_rq` | `Dec-07-2026_20-39-08` | **2188** | 0.088326 | 0.073753 | 0.069016 | 0.064356 | +95 | -309 | -184.80 |
| QINCo | `TIGER_2018_qinco3_rq` | `Dec-05-2026_21-35-59` | **2070** | 0.083562 | 0.072461 | 0.068513 | 0.064934 | -23 | -427 | -302.80 |
| QuaSID | `TIGER_2018_quasid2_rq` | `Dec-06-2026_07-32-13` | **2383** | 0.096197 | 0.078920 | 0.073511 | 0.067944 | +290 | -114 | +10.20 |
| R3-VAE | `TIGER_2018_r3_rq` | `Dec-06-2026_14-09-20` | **1922** | 0.077588 | 0.065518 | 0.061809 | 0.057903 | -171 | -575 | -450.80 |
| ReSID | `TIGER_2018_resid_rq` | `Dec-08-2026_02-23-27` | **2422** | 0.097772 | 0.083239 | 0.077205 | 0.072542 | +329 | -75 | +49.20 |
| Rotation Trick | `TIGER_2018_rot2_rq` | `Dec-08-2026_03-30-54` | **1735** | 0.070039 | 0.058534 | 0.054974 | 0.051304 | -358 | -762 | -637.80 |
| RQ-OPQ | `TIGER_2018_rqopq_rq` | `Dec-07-2026_02-02-20` | **2014** | 0.081301 | 0.068020 | 0.064012 | 0.059762 | -79 | -483 | -358.80 |
| SDQ-VAE | `TIGER_2018_sdq_rq` | `Dec-06-2026_22-21-32` | **1909** | 0.077063 | 0.065558 | 0.061817 | 0.058120 | -184 | -588 | -463.80 |
| SimVQ | `TIGER_2018_simrq_rq` | `Dec-06-2026_23-10-52` | **1992** | 0.080413 | 0.069918 | 0.064804 | 0.061422 | -101 | -505 | -380.80 |
| K_geo v23 (wedge) | `TIGER_2018_graphwedge_geokernel_v22_rq` | `Dec-08-2026_00-03-51` | **2497** | 0.100799 | 0.080656 | 0.073361 | 0.066875 | +404 | +0 | +124.20 |
| K_geo v23 (m4) | `TIGER_2018_graphm4_geokernel_v20_rq` | `Dec-07-2026_22-24-51` | **2372** | 0.095753 | 0.077709 | 0.072294 | 0.066495 | +279 | -125 | -0.80 |
| K_geo v23 (m3) | `TIGER_2018_graphm3_geokernel_v23_rq` | `Dec-08-2026_01-12-45` | **2414** | 0.097449 | 0.077345 | 0.071436 | 0.064917 | +321 | -83 | +41.20 |
| K_geo v23 (recip) | `TIGER_2018_graphrecip_geokernel_v23_rq` | `Dec-08-2026_01-45-51` | **2289** | 0.092403 | 0.074600 | 0.068187 | 0.062449 | +196 | -208 | -83.80 |
| K_geo v23 (ffl) | `TIGER_2018_graphffl_geokernel_v23_rq` | `Dec-08-2026_02-23-32` | **2292** | 0.092524 | 0.075044 | 0.069756 | 0.064159 | +199 | -205 | -80.80 |

Archived-generation note (R2 ledger SID differs from the latest completed run): AdaSID: latest 1843 vs archived 1979 (Dec-07-2026_13-28-25); CoST: latest 2283 vs archived 1567 (Dec-02-2026_19-58-52); DRQ+CL: latest 1495 vs archived 1735 (Dec-07-2026_17-16-44); DRQ: latest 2024 vs archived 1980 (Dec-01-2026_03-56-38); GHRQ-VAE: latest 1286 vs archived 2103 (Dec-06-2026_19-55-18); GRIT-VQ: latest 1982 vs archived 1965 (Dec-02-2026_04-53-06); Guided SID: latest 2135 vs archived 1575 (Dec-01-2026_20-32-04); HG-Rec: latest 1686 vs archived 1838 (Dec-02-2026_18-53-54); LETTER: latest 1704 vs archived 2533 (Dec-02-2026_00-58-47); MME-SID: latest 2188 vs archived 1936 (Dec-07-2026_15-10-14); QINCo: latest 2070 vs archived 1512 (Dec-02-2026_16-40-57); QuaSID: latest 2383 vs archived 1845 (Dec-02-2026_02-44-49); Rotation Trick: latest 1735 vs archived 2020 (Dec-02-2026_06-08-12).

base_rq = 2093; K_geo v23 five-arm mean = 2372.80; best v23 arm = 2497.