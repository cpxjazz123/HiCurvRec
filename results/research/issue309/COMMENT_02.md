## #309 — result: the high-recall advantage is not carried by retained-code relations

**Verification**: all 7 prediction streams complete (24,772 rows); recomputed R@10 == published
(base 0.084491, rq 0.081665, beh/2ad 0.077184, beh/dcb 0.103585, rgeo 0.080656, brM2 0.080817,
brLH 0.078274); SID sha256 bound; protocol-inconsistent eighth excluded.

**Main contrast** beh_rq/dcb68899 (H, 0.103585) vs brLH_rq (L, 0.078274), anchor = history[-1],
L1-prefix classes:

| class | n | cov | H hit | L hit | Δ contrib | H-only hits | L-only hits |
|---|---|---|---|---|---|---|---|
| both shared | 2,763 | 11.2 % | 0.4238 | 0.3753 | +0.005409 | 254 | 120 |
| only H shared | 701 | 2.8 % | 0.1369 | 0.0870 | +0.001413 | 53 | 18 |
| only L shared | 768 | 3.1 % | 0.1003 | 0.0534 | +0.001453 | 55 | 19 |
| neither shared | 20,540 | 82.9 % | 0.0595 | 0.0389 | +0.017035 | 741 | 319 |
| **total** | 24,772 | | 0.103585 | 0.078274 | **+0.025311** | 1,103 | 476 |

Σ class contributions = ΔR@10 exactly; user-level paired bootstrap 95 % CI
[+0.022041, +0.028379].

**Findings**: (1) the low-recall model retains *slightly more* exclusive relations (only-L 768 vs
only-H 701) yet loses in every class — the advantage is not relation retention; (2) 82.9 % of
samples share no L1 code under either SID, and that class carries 67 % (+0.017035) of the
difference; (3) within retained classes the per-sample advantage is larger (+0.047…+0.050) but on
few samples; (4) replication: the direction holds for all higher-R@10 models (base +0.006207, rq
+0.003391, rgeo +0.002382, brM2 +0.002543) and flips for the only lower model (beh/2ad97bf6
−0.001090).

**Cannot answer from this data**: which individual relation/geometric operation causes a hit
(observational classes only; models differ beyond the curve operation; no beam internals in the
archive). Evidence: `results/research/issue309/{ANALYSIS_309.json,analysis_309.py,VERDICT.md}`.
