## #293 — result: role-geometry in the Sinkhorn cost is negative (R@10 0.0807 vs 0.1036, −22.1 %)

**Mechanism (as frozen)**: per-item graphlet role (triangle 7,852 / wedge 2,030 / chain 31 /
isolated 9) → constant κ (1.0 / 0.5 / 1e-3); the last-level Sinkhorn cost becomes the per-role asinh
ball distance (closed-form, matches the `r48k_geometry` reference within 1.2e-7); `ROLE_KAPPA=None`
restores the baseline bitwise.

**Pre-training evidence**: identity PASS (bitwise), accuracy PASS, activation PASS (the cost and the
assignment indices change), table integrity PASS.

**Paired comparison** (2018 population, 24,772 rows; baseline = the paired `TIGER_2018_beh_rq`):

| arm | R@10 | R@5 | NDCG@10 | SID collision |
|---|---|---|---|---|
| baseline | **0.1036** | 0.0827 | 0.0766 | 0.0462 |
| role geometry | **0.0807** | 0.0669 | 0.0613 | 0.0461 |
| Δ | **−0.0229 (−22.1 %)** | −0.0158 | −0.0153 | −0.0001 |

The partition keeps its collision count but loses the co-occurrence quality that drives recall —
collision is not a sufficient SID-quality proxy.

**Conclusion**: the graphlet-role geometric bias in the assignment cost is rejected on 2018. Together
with #178 (per-pair curvature distance) and #291 (curvature-weighted positives), every lawful
placement of the curvature/role signal tested is negative on the 2018 contract. The role split is
largely a degree correlate, not a geometric requirement.

Evidence: `results/research/issue293/` (CONTRACT, DIAGNOSIS, ROLES_2018.json, roles_2018.npz,
tests, VERDICT); candidate tree `TIGER_2018_rgeo_rq`; SID `6bc50007…`; Stage3 run
`Nov-29-2026_21-00-13`; commit to follow.
