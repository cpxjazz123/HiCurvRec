## #294 — result: the L1 soft-consistency auxiliary is negative (M5 fail; indistinguishable from both controls)

**Calibration (training only, frozen)**: T 0.004693973809480667; bounds [0.30119, 0.67846];
lambda 0.00215164595283568 (aux encoder gradient = 2 % of recon+behaviour); coverage 68.26 %.
Implementation tests 5/5: the JS reference match, the L1 codebook gradient frozen with encoder
gradients alive, the bound monotonicity, the missing-percentile exclusion, the coefficient-0 switch.

**Three 1000-epoch runs** (aux active from epoch 500, the shared pair stream):

| arm | P | N | C | distinct L2 |
|---|---|---|---|---|
| native (`beh_rq`) | **0.153439** | 0.007450 | 0.046362 | 6,658 |
| candidate (curvature bounds) | 0.150654 | 0.007000 | 0.044850 | 6,775 |
| co-occurrence control | 0.151219 | 0.006818 | 0.049284 | 6,787 |
| shuffled curvature control | 0.149847 | 0.006674 | 0.046765 | 6,798 |

| comparison | ΔP | 95 % CI | ΔN | ΔC |
|---|---|---|---|---|
| candidate vs native | **−0.002785** | [−0.005732, +0.000001] | −0.000450 | −0.001512 |
| candidate vs cooc | −0.000565 | [−0.003431, +0.002220] | +0.000181 | −0.004435 |
| candidate vs shuffled | +0.000807 | [−0.001938, +0.003755] | +0.000326 | −0.001915 |

**M5 FAIL**: no positive lower bound for ΔP (the point estimate is negative), and the curvature arm
is indistinguishable from both matched controls (both CIs contain zero) — no curvature increment.
The auxiliary does act on the partition (L2 6,658 → 6,775, C down, N down) but not on the positive
sharing.

**Conclusion**: with #178 (contrast distance), #291 (positive weights), #293 (Sinkhorn cost), #292
(near-tie L1) and this issue (L1 soft-consistency bounds), the curvature signal has been tested in
five lawful placements under the 2018 contract and never improves the measured objective. The
behaviour baseline (P 0.153439, R@10 0.1036) remains the frontier.

Evidence: `results/research/issue294/{RUN_LOG,VERDICT}.md`, `CALIBRATION_294.json`,
`aux_percentiles.npz`, `EVAL_294.json`, `tests/`; trees `TIGER_2018_aux{c,k,x}_rq`; SIDs
`93415c67…` / `ed60be77…` / `8cab00d4…`.
