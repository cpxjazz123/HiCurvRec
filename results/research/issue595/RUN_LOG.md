# Issue #595 run log
`FROZEN`. Trees copied from `TIGER_2018_graphwedge_riccisigned_v3_rq` and
`TIGER_2018_graphm3_riccisigned_v3_rq`; target files are the existing `#579` artifacts.
Tests: wedge 49 passed/1 skipped; m3 56 passed. Four-rank gloo smokes report
`DDP_OK world=4` and bitwise equal codebooks/head across ranks.
Stage2 A `stage2_2c4dd2edebaa4fcd9b26e94cb1d4a070`, collision 0.0362830.
Audit weights: kappa 0.660948, r_plus 0.858158, w 0.23546/0.42872/0.33582;
audit_cb 0.131697/0.169065/0.228953.
Stage3 A `Dec-04-2026_10-13-25`, hits 2545, R@10 0.10273696108509607, gate A PASS; Stage4 PASS; R2 292.
Stage2 B `stage2_755ecb8732024685a25c39105fcca9e9`, collision 0.0684338, l1_hard_er 12.4056.
Stage3 B `Dec-04-2026_10-28-47`, hits 2288, R@10 0.092362; gate B FAIL; Stage4 PASS; R2 293.
A first failure 12143/8202/1163/719; B 11494/9131/1085/774. H1 REFUTED; H2/H3 SUPPORTED.
