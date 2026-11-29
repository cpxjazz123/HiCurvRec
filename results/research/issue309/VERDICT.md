# Issue #309 — VERDICT

## Verification

* All seven protocol-comparable 2018 prediction streams are complete (24,772 rows each) and
  reconstruct the published test R@10 exactly from the archived target_rank (see
  `ANALYSIS_309.json` → reconciliation): base 0.084491, rq 0.081665, beh/2ad97bf6 0.077184,
  beh/dcb68899 0.103585, rgeo 0.080656, brM2 0.080817, brLH 0.078274.
* SID tables bound by sha256 to each model (same identities as #308); the protocol-inconsistent
  eighth model excluded.

## Main contrast — beh_rq/dcb68899 (H, 0.103585) vs brLH_rq (L, 0.078274)

Per sample anchor = history[-1] → target; classification by each SID's L1 prefix:

| class | n | coverage | H hit | L hit | Δ contribution | H-only hits | L-only hits |
|---|---|---|---|---|---|---|---|
| both shared | 2,763 | 11.2 % | 0.4238 | 0.3753 | +0.005409 | 254 | 120 |
| only H shared | 701 | 2.8 % | 0.1369 | 0.0870 | +0.001413 | 53 | 18 |
| only L shared | 768 | 3.1 % | 0.1003 | 0.0534 | +0.001453 | 55 | 19 |
| neither shared | 20,540 | 82.9 % | 0.0595 | 0.0389 | +0.017035 | 741 | 319 |
| **total** | 24,772 | 100 % | 0.103585 | 0.078274 | **+0.025311** | 1,103 | 476 |

Σ class contributions = +0.025311 exactly. User-level paired bootstrap (2,000 draws over users):
ΔR@10 95 % CI [+0.022041, +0.028379].

L2 prefix (secondary): both shared n=993 (H 0.8792 / L 0.8338, +0.001817); only H 173; only L 174;
neither 23,432 (+0.022727).

## Findings

1. **The high-recall advantage is not carried by retained-code relations.** The low-recall model
   retains *slightly more* relations exclusively (only-L shared 768 vs only-H 701), yet loses in
   every class. 82.9 % of samples share no L1 code under either SID, and that class alone accounts
   for **+0.017035 of +0.025311 (67 %) of the difference**.
2. **Where relations are retained, the advantage is larger per sample** (both +0.0485;
   only-H +0.0499; only-L +0.0469) but on far fewer samples; the broad "neither" class carries the
   bulk because of its size (+0.0206 within-class).
3. **Replication**: against brLH, the direction holds for every model with higher R@10 — base
   +0.006207, rq +0.003391, rgeo +0.002382, brM2 +0.002543 — and flips for the only model below
   brLH (beh/2ad97bf6, −0.001090), as expected. The class structure is the same in every pair.
4. **Observational, not causal**: the models differ in branch mechanism, codebooks and training;
   the relation classes are measured under each model's own SID, so a shared/absent code cannot be
   separated from the model's overall scoring. The archived predictions do not contain beam
   internals or the relation-level decoder state, so *why* the "neither" samples differ cannot be
   answered from this data.

## What the data cannot answer

* Which individual relation or geometric operation causes a hit — only which SID-prefix classes
  co-occur with hits.
* The net effect of curvature (SIDs differ in more than the curve operation; #308's inverse
  correlation between SID-layer metrics and R@10 makes this explicit).
* Any counterfactual for models without archived predictions.

## Artifacts

`ANALYSIS_309.json` (reconciliation, class tables, bootstrap, replication, exploratory
earlier-history sharing), `analysis_309.py` (recomputation).
