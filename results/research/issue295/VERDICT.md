# Issue #295 — VERDICT

## Mechanism

Re-export of the frozen `TIGER_2018_beh_rq` checkpoint. The native L1 codes are locked; for the
1,985 items whose L2 residual's two nearest codes differ by `gap <= tau2` (`tau2 = 0.0001348475052509457`,
the 20th percentile of the training L2 gap distribution) the two codes are ranked by the mean
conditional BFS percentile over the item's **same-L1** native training neighbours grouped by their
native L2 codes (direction HIGHER, #291 study AUC 0.6962); missing group or tied scores keep the
native code. L3 recomputed from the chosen L2 residual by the frozen argmin rule. No training.

## Evidence (EXPORT_295.json, EVAL_295.json)

* **N1 identity**: the off mechanism reproduces the frozen native SID bitwise (code level and the
  full residual chain `True`); the checkpoint/SID hashes recorded.
* **Changes**: candidate changed **27** L2 codes, the within-cell shuffled control **28**, the
  co-occurrence control **0** (it never prefers the alternative code).
* **N2**: the L1 codes are **identical item by item** across all four arms (and P is consequently
  identical: 0.153439).
* **N3**: the full SID collision C does not rise — candidate 0.045757 vs native 0.046362.

## Evaluation (2018 population, 24,772 rows; paired anchor bootstrap 2,000)

| arm | LR2 (L2 sharing among L1-shared rows) | P | N | C | L2 positive hit | L2 negative hit |
|---|---|---|---|---|---|---|
| native | 0.379111 | 0.153439 | 0.007450 | 0.046362 | 0.058171 | 0.00018353 |
| candidate (curvature) | 0.376743 | 0.153439 | 0.007450 | 0.045757 | 0.057807 | 0.00018359 |
| co-occurrence control | 0.379111 | 0.153439 | 0.007450 | 0.046362 | 0.058171 | 0.00018353 |
| shuffled curvature control | 0.380163 | 0.153439 | 0.007450 | 0.045757 | 0.058332 | 0.00018528 |

| comparison | ΔLR2 | 95 % CI | ΔC | Δ(L2 negative) |
|---|---|---|---|---|
| candidate vs native | −0.002368 | [−0.005525, +0.000789] | −0.000605 | +6.1e-8 |
| candidate vs cooc | −0.002368 | [−0.005525, +0.000789] | −0.000605 | +6.1e-8 |
| candidate vs shuffled | −0.003420 | [−0.006577, −0.000789] | 0.000000 | −1.7e-6 |

## Verdict

* **N1 implementation**: PASS (real path; shapes; off-switch identity; synthetic eligibility and
  the fallback rules exercised by the export statistics).
* **N2 L1 identity**: PASS (item by item, all arms).
* **N3 collision**: PASS (candidate C below native).
* **N4 primary**: **FAIL** — the L2 sharing rate (conditional on the shared L1) does not improve:
  the point estimate is below the native/co-occurrence arm and *significantly below* the shuffled
  control (CI [−0.006577, −0.000789] entirely negative); the L2 negative hit probability is
  marginally **above** the native (+6.1e-8), so the "negative not risen" criterion also fails.

## Knowledge increment

The L2 near-tie resolution by curvature **fails in the same direction as the L1 one** (#292): the
curvature-selected changes are worse than a within-cell random permutation of the same percentiles.
This is the **sixth** lawful curvature placement under the 2018 contract — #178 (contrast distance),
#291 (positive weights), #293 (Sinkhorn cost), #292 (L1 near-tie), #294 (L1 soft consistency), #295
(L2 near-tie) — and all six are negative. The curvature signal predicts persistence (AUC 0.696) but
does not identify which items should share an SID prefix; the behaviour baseline (P 0.153439,
R@10 0.1036) remains the frontier.

## Status

N1–N3 PASS, N4 FAIL. Closed as a **negative scientific result** per the issue's closing rule.
