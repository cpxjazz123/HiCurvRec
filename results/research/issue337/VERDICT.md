# Issue #337 — VERDICT

## Bindings (C1)

| R2 | stage2 run | SID sha16 | SID bytes | checkpoint |
|---|---|---|---|---|
| 123 | stage2_dcb688995daf439fa1d4dbf6e7784253 | a4aae887 | result/item_sids.json | result/rqvae_best.pth |
| 119 | stage2_d53fd9d9f0424bf7aa96268ca69b4f39 | c2421a21 | result/item_sids.json | result/rqvae_best.pth |

Both are the 2018 sub-catalogue (9,922 items), the frozen valid/test splits and the #277 prefix
definitions. The two runs are the archived beh_rq vs base_rq groups; the exact per-file hashes are
in the SID files and the run dirs. **The pair is not a single-variable control** (the base's SID is
much coarser: the collision 0.0825 vs 0.0464; the training configs/losses differ beyond the
behavior contrastive); the results are presented as the archived-group difference.

## The #308 values verified (C2)

| value | dcb (123) | base (119) | #308 initial | verdict |
|---|---|---|---|---|
| L1 positive prefix share | **0.1534394** | **0.0921605** | 0.153439 / 0.092161 | exact |
| full-SID collision | **0.0463616** | **0.0825438** | 0.046362 / 0.082544 | exact |
| L1–L2 positive share | **0.0581705** | **0.0359277** | 0.058171 / 0.035928 | exact |
| legal-negative L1 share (sampled 5/anchor) | 0.006976 | 0.008897 | N 0.007450 / 0.009135 | same direction; the small gap is the sample vs the uniform expectation |

## The identical pairs (C2; the anchor bootstrap 2,000)

| level | dcb | base | Δ [95 % CI] | never→shared / shared→never / unchanged |
|---|---|---|---|---|
| L1 | 0.15344 | 0.09216 | **+0.06128 [+0.05716, +0.06560]** | 2,212 / 694 / 21,866 |
| L1–L2 | 0.05817 | 0.03593 | **+0.02224 [+0.02010, +0.02450]** | 689 / 138 / 23,945 |
| full first-3 | 0.05030 | 0.01877 | **+0.03153 [+0.02927, +0.03379]** | 813 / 32 / 23,927 |

The net changes are positive at every level (the never→shared exceeds the shared→never by 1,518 /
551 / 781). Conditional L2 on the rows where both arms keep the L1 (1,589 rows): the dcb 0.5588 vs
the base 0.5330 (+2.58 pp) — the gain is **mostly the L1 coverage**, not the conditional L2.

The legal negatives (the same 5-anchor sample, the unobserved pairs): the dcb shares **less** —
the L1 −0.00192 [−0.00256, −0.00131]; the L1–L2 −0.00010; the full −0.00005 (all CIs < 0).

## The behavior edges (C3; the 2018 graph, the fixed 80/20 holdout, seed 42)

| set | edges | L1 Δ [95 % CI] | L1–L2 Δ | full Δ |
|---|---|---|---|---|
| holdout (the main) | 23,072 | **+0.03810 [+0.03415, +0.04200]** | +0.00204 [+0.00074, +0.00334] | +0.00013 [−0.00043, +0.00069] |
| fit (exposed) | 92,292 | +0.04022 [+0.03827, +0.04220] | +0.00126 [+0.00063, +0.00186] | −0.00034 [−0.00061, −0.00005] |

The held-out L1 gain (+3.8 pp) matches the exposed (+4.0 pp) — the prefix sharing generalizes to the
unseen behavior edges, not only the training edges. The full-SID sharing of the behavior edges stays
tiny (~0.1 %), so the effect is a prefix-level organization, not a full-SID identity.

## The encoder distances (C4)

The two latent spaces are **not absolutely comparable** (the dcb's distances are larger everywhere:
the positives 0.2279 vs 0.1473, the negatives 0.2955 vs 0.1723, the holdout edges 0.2149 vs 0.1550)
— a scale difference. The within-space **relative** separation (the negative/positive ratio) is
1.297 (the dcb) vs 1.169 (the base): the behavior training increased the relative positive–negative
separation, consistent with the prefix results. Absolute-distance claims are not made.

## Conclusion (C5)

* The #308 values are verified exactly (the collision, the positive L1/L1–L2 shares).
* The behavior-contrastive group shares the positive pairs' prefixes more at every level (the L1
  dominating: +6.1 pp on the valid positives, +3.8 pp on the independent held-out behavior edges),
  shares the legal negatives' prefixes less (−0.19 pp), and keeps the full-SID sharing tiny; the
  encoder's relative separation increases.
* The effect is a **prefix-level organization**, generalizing to the held-out behavior edges; the
  Stage3 Recall@10 (0.103585 vs 0.084491) is background only — the prefix change is not proven to
  cause it, and the archived groups are not a single-variable control (the non-mechanism differences
  remain: the base's much coarser SID, the training configs).

## Limits

The negative sample (5 per anchor) approximates the uniform expectation (the N gap above); the
behavior-edge holdout is a fixed 80/20 split (seed 42); the encoder comparison is relative only; the
two archived runs are not a single-variable ablation.

Artifacts: `ANALYSIS_337.json`, `DISTANCES_337.json`, `analysis_337.py`, `encoder_embed.py`,
`distances_337.py`, `RUN_LOG.md`.
