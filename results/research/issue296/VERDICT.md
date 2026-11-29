# Issue #296 — VERDICT

## Mechanism

After the native init (Xavier + KMeans), the L1 codebook moves toward each bucket's
percentile-weighted latent centroid by the pre-registered `rho = 0.25`; buckets with fewer than 3
supported items keep the native vectors; executed once under `torch.no_grad`; only the L1 codebook
is touched. The per-item score = the mean conditional percentile over its same-bucket training
neighbours (signal: curvature | cooc | shuffled). L2/L3 init, training data, losses, codebook
updates, selection, budget and export rules unchanged.

## Pre-training evidence

* the off switch reproduces the native init bitwise (test PASS);
* the movement changes only L1; L2/L3 stay bitwise at the native init (test PASS);
* the real-path record (`init_l1_curvature`): applied, **129/256 codes moved**, 127 kept (support
  below 3), **1,756 items supported** — the mechanism activates on the real path.

## Evaluation (2018 population, 24,772 rows; paired bootstrap 2,000)

| arm | P | N | C | distinct L2 |
|---|---|---|---|---|
| native | **0.153439** | 0.007450 | 0.046362 | 6,658 |
| candidate (curvature init) | 0.147707 | 0.006432 | 0.053820 | 6,850 |
| co-occurrence init control | **0.157517** | 0.007682 | 0.049083 | 6,537 |
| shuffled curvature init control | 0.155256 | 0.007233 | 0.054928 | 6,520 |

| comparison | ΔP | 95 % CI | ΔN | ΔC |
|---|---|---|---|---|
| candidate vs native | **−0.005732** | [−0.008558, −0.002866] | −0.001018 | **+0.007458** |
| candidate vs cooc | −0.009809 | [−0.012797, −0.006821] | −0.001250 | +0.004737 |
| candidate vs shuffled | −0.007549 | [−0.010254, −0.004602] | −0.000801 | −0.001109 |
| cooc vs native | **+0.004077** | [+0.001211, +0.006984] | +0.000232 | +0.002721 |
| shuffled vs native | +0.001817 | [−0.001251, +0.004642] | −0.000217 | +0.008567 |

## Verdict

* **O1 implementation**: PASS (the off switch bitwise; L2/L3 invariant; no_grad).
* **O2 activation**: PASS (129 codebooks moved; 1,756 supported items; the movement is visible in
  the L2 count 6,658 → 6,850 and the collision 0.0464 → 0.0538).
* **O3 downstream**: **FAIL** — the curvature init is significantly **worse** than the native
  (−0.005732, CI entirely negative) and than **both** controls (CI entirely negative in each); C
  rises by +0.00746 against the native.

## Knowledge increment

The curvature-weighted L1 initialization is **anti-correlated** with the objective: the same
movement machinery driven by the co-occurrence percentiles **improves** P significantly
(+0.004077, CI [+0.001211, +0.006984]), while the curvature weights make the worst arm of the
three. This is the **seventh** lawful curvature placement under the 2018 contract and the seventh
negative. The curvature percentile predicts behaviour persistence but is *anti-aligned* with the
L1-sharing objective in every role tested: distance, weight, assignment cost, near-tie selection
(L1/L2), consistency bound, and initialization. The behaviour baseline (P 0.153439, R@10 0.1036)
remains the frontier; the co-occurrence-driven init is the only arm in this series that beat the
native on P and is recorded as a lead for a future (non-curvature) mechanism.

## Status

O1–O2 PASS, O3 FAIL. Closed as a **negative scientific result** per the issue's closing rule.
