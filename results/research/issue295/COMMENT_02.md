## #295 — result: L2 near-tie curvature resolution is negative (N4 fails on all three sub-criteria)

**Setup**: the frozen checkpoint re-export with the native L1 locked (identical item by item; P
0.153439 in every arm). tau2 = the 20th percentile of the L2 gap distribution = 0.00013485; 1,985
eligible; the curvature rule changed **27** L2 codes, the within-cell shuffled control 28, the
co-occurrence control 0. The off switch reproduces the frozen SID bitwise; C does not rise
(candidate 0.045757 vs native 0.046362).

**Primary metric** — the L2 sharing rate among the rows whose native L1 prefix is shared:

| arm | LR2 | L2 positive hit | L2 negative hit |
|---|---|---|---|
| native | 0.379111 | 0.058171 | 0.00018353 |
| candidate (curvature) | 0.376743 | 0.057807 | 0.00018359 |
| co-occurrence control | 0.379111 | 0.058171 | 0.00018353 |
| shuffled curvature control | 0.380163 | 0.058332 | 0.00018528 |

| comparison | ΔLR2 | 95 % CI | ΔC | Δ(L2 negative) |
|---|---|---|---|---|
| candidate vs native / cooc | −0.002368 | [−0.005525, +0.000789] | −0.000605 | +6.1e-8 |
| candidate vs shuffled | −0.003420 | [−0.006577, −0.000789] | 0.000000 | −1.7e-6 |

**N4 FAIL**: no positive CI lower bound against either control; against the shuffled control the
candidate is **significantly worse**; the L2 negative hit is marginally above the native.

**Conclusion**: the L2 curvature resolution fails in the same direction as the L1 one (#292). This
is the sixth lawful curvature placement under the 2018 contract (#178, #291, #293, #292, #294,
#295) — all negative. The curvature signal predicts persistence but does not decide SID prefix
membership; the behaviour baseline (P 0.153439, R@10 0.1036) remains the frontier.

Evidence: `results/research/issue295/{RUN_LOG,VERDICT}.md`, `EXPORT_295.json`, `EVAL_295.json`,
`sid_{native,candidate,cooc,shuffled}.json`, `rexport295.py`, `eval295.py`; SIDs `e3965b15…` /
`e3bc8fa0…` / native `116f5cec…`.
