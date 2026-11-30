# Issue #347 verdict

Mechanism: dual-graph GGNN fusion (original behaviour graph + triangle-supernode propagation) placed before the
residual quantiser, trained end to end with the frozen RQ-VAE recipe (1000 epochs, single card, global batch 4096,
behaviour-contrastive ramp 500->1000 at 0.2).

| quantity | value |
|---|---|
| Stage2 run | `stage2_1f2f12b7ae99433d9c9dd58ddde855f9` |
| SID sha256 | `cf05f5062433c9c8eecffc1bee3539e264e1d38f68720eaffdb9f581c996ca77` |
| checkpoint sha256 | `24584d3e17bbfc37b75f6f8e6c47d6d6f2a66895b559f59008264917980b6dd2` |
| sid_quality | collision 0.0135 (< 0.40), quant_error 0.248 (warning), effective_rank 6.77 (<= 8) |
| test_R@10 | **0.078839** (threshold 0.065 -> passes the absolute bar) |
| paired vs `TIGER_2018_beh_rq` | delta **-0.024746**, 95% CI [-0.027935, -0.021516], net hits -613 -> **FAILS** the paired rule |

Conclusion: the graphlet-supernode fusion does not help and significantly hurts. Evidence on the task question
("do different graphlet classes need their own geometric treatment?") is negative for plugging graphlet
propagation into the quantiser input; the fixed Euclidean behaviour baseline remains better.
