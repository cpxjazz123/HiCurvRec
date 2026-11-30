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

## Stepwise decode history (decode_trace.npz, rank_mismatches = 0)

| stage | candidate | baseline (beh_rq) |
|---|---|---|
| correct L1 enters the beam | 0.3915 | 0.5109 |
| L2 survives given the beam | 0.1235 | 0.1737 |
| L3 survives | 0.1006 | 0.1335 |
| full SID in the final beam | 0.0971 | 0.1247 |
| Top10 hit | 0.0788 | 0.1036 |
| first drop step1/2/3/final20/survived | 15074 / 6639 / 567 / 87 / 2405 | 12117 / 8353 / 995 / 219 / 3088 |
| L2 survival on the common L1 sample (7,386 rows) | 0.3795 | 0.4578 |

Where the loss is: the correct L1 enters the 20-beam only 39.1% of the time versus 51.1% for the baseline, and on the
7,386 rows where both models keep the correct L1 the candidate still converts fewer to the correct L2 (0.3795 vs 0.4578).
The degradation is therefore led by the first code, i.e. by the quantiser's L1 assignment of the fused representation,
not by a downstream beam-width effect.

## Mechanism activation (read-only supernode-off intervention, same checkpoint)

`INTERVENTION_347.json` (checkpoint sha `24584d3e…`): 1,797 triangle-member items.
Off vs on: 3.4% of items change L1, 10.5% change the L1-L2 prefix, 15.6% change any of the first three codes;
encoder-input shift mean 0.00745 / max 0.115; encoder-output shift 0.0411 on members versus 2.6e-10 on non-members
(the propagation is exactly local, as designed). The mechanism is therefore active and local, not inert.

Prefix sharing (group size on the exported SID): triangle members L1 16.36 mean / 14 median versus degree-matched
non-members 14.96 / 11; L2 group 1.65 versus 1.34. Members sit in slightly larger L1/L2 groups, i.e. the
supernodes pull triangle members toward shared prefixes; that is a structural effect, not a recall win.
Codebook occupancy: L1 203/256, L2 254/256, L3 256/256.

## Closure checks (CLAUDE.md 6.4)

| question | answer | evidence |
|---|---|---|
| production code implemented | YES | `model/dugraph.py` sha `fbbc1d5c…`, `model/model.py` sha `ba8d4327…`, `train_rqvae.py` sha `70b8d54c…` |
| tests executed | YES | 8 deterministic cases (`stage2_RQ-VAE/TIGER_2018_dugR_rq/tests/test_dugraph.py`), checkpoint reproduction check, smoke PASS |
| prescribed training done | YES | Stage2 run `stage2_1f2f12b7…` (1000 epochs), Stage3 generation `Nov-30-2026_19-18-43`, decode trace `cc724d46…` |
| infra boundary (FROZEN) | YES | no edits under `tools/`; arm tree + `results/research/issue347/` only |
| executable work remains | NO | all issue items have evidence above |

Archive: `results/research/issue139/upload_stage3.py TIGER_2018_dugR_rq` -> `r2:genrec/138/` (42 files, recall block 23 keys).
