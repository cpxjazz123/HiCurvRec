## #296 — result: curvature-weighted L1 initialization is negative; the co-occurrence init beats the native

**Pre-training**: the off switch reproduces the native init bitwise; L2/L3 stay at the native init;
the real-path record shows the mechanism activates (129/256 L1 codes moved, 127 kept below support,
1,756 items supported).

| arm | P | N | C | distinct L2 |
|---|---|---|---|---|
| native | 0.153439 | 0.007450 | 0.046362 | 6,658 |
| candidate (curvature init) | 0.147707 | 0.006432 | 0.053820 | 6,850 |
| co-occurrence init control | **0.157517** | 0.007682 | 0.049083 | 6,537 |
| shuffled curvature init control | 0.155256 | 0.007233 | 0.054928 | 6,520 |

| comparison | ΔP | 95 % CI | ΔN | ΔC |
|---|---|---|---|---|
| candidate vs native | **−0.005732** | [−0.008558, −0.002866] | −0.001018 | **+0.007458** |
| candidate vs cooc | −0.009809 | [−0.012797, −0.006821] | −0.001250 | +0.004737 |
| candidate vs shuffled | −0.007549 | [−0.010254, −0.004602] | −0.000801 | −0.001109 |
| cooc vs native | **+0.004077** | [+0.001211, +0.006984] | +0.000232 | +0.002721 |

**O3 FAIL**: the curvature init is significantly worse than the native and than **both** controls,
and C rises (+0.00746). The same movement machinery driven by the co-occurrence percentiles
**improves P significantly** (+0.0041, CI [+0.0012, +0.0070]) — the curvature weights make the
worst arm of the three.

**Conclusion**: the seventh lawful curvature placement under the 2018 contract, the seventh
negative. The curvature percentile predicts persistence but is anti-aligned with the L1-sharing
objective in every role tested. The co-occurrence-driven initialization is the only arm in this
series that beat the native on P; it is recorded as a lead for a future non-curvature mechanism.

Evidence: `results/research/issue296/{RUN_LOG,VERDICT}.md`, `EVAL_296.json`, `tests/`;
trees `TIGER_2018_init{c,k,x}_rq`; SIDs `56e5f028…` / `add08b31…` / (shuffled id in EVAL_296.json).
