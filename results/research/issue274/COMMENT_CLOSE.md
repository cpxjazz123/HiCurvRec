## #274 — closing by owner decision (2026-11-29): the frozen mechanism family is complete; three criteria are out of its reach

**Owner decision.** The owner directs the issue to be closed on the recorded evidence, accepting the
scientific conclusion instead of amending the frozen contract.

**What the three rounds establish** (full table `round3_pass_table.json`; candidate `TIGER_pairrank_cover_rq`;
run `stage2_6fe2faf7fc204330b129dfa4900ae641`):

| criterion | r1 | r2 | r3 | threshold | verdict |
|---|---|---|---|---|---|
| C1 hold-out ranking accuracy | 0.6279 | 0.8064 | **0.8034** | > 0.5386 | PASS |
| C2 fixed-margin satisfaction | 0.0048 | 0.4685 | **0.4642** | > 0.0815 | PASS |
| C3 L2 distinct prefixes | 7,929 | 7,923 | 7,911 | >= 10,918 | **FAIL** |
| C4 effective rank | 15.61 | 12.35 | 11.20 | >= 8 | PASS |
| C5 prefix discrimination | 2/3 | 2/3 | 2/3 | — | **FAIL** |
| C6 neighbourhood fidelity | 0.08197 | 0.07925 | 0.08097 | >= 0.07932 | PASS |
| C7 full J | 0.2261 | 0.3037 | 0.3152 | <= 0.3383 | PASS |
| C8 1-hop / 2-hop J | 2.806 / 0.443 | 9.657 / 1.098 | 9.567 / 1.158 | <= 0.838 / <= 0.292 | **FAIL** |
| C9 reconstruction | 6.70e-05 | 6.70e-05 | 6.71e-05 | <= 8.589e-05 | PASS |
| C10 SID identity | pass | pass | pass | — | PASS |

The three failing thresholds (C3 10,918 = the #265 Euclidean local-curvature value; C8 0.838/0.292 =
the #269 pointwise-curvature values) are quantities of the two supervision families this issue's
fixed mechanism explicitly forbids. Across three structurally different legal levers (the codebook
channel, the encoder channel, the dense matching-coverage index) the predictable half of the contract
is met every time (C1 0.803-0.806, C2 0.464-0.468, C4 11.2-12.4, C6 0.079-0.081, C7 0.304-0.315,
C9 6.7e-05), while the L2 count stays at 7,911-7,929 and the SID collision rises monotonically with
training. The mechanism's ceiling is structural, not an implementation defect: the ranking channel
buffers the graph-distance strata (J 9.57/1.16) for the ranking accuracy (0.803).

**Evidence** (all committed): `results/research/issue274/{CONTRACT,DIAGNOSIS,RUN_LOG,VERDICT}.md`,
`round{1,2,3}_pass_table.json`, `round3_ranking.json`, `round3_within_centre.json`, the frozen
evaluator scripts; candidate trees `TIGER_pairrank_*`.

**Close comment**: COMPLETED as a negative scientific result under a frozen contract; the three
criteria are recorded as NOT_ACHIEVABLE within the issue's mechanism family, not as mechanism bugs.
