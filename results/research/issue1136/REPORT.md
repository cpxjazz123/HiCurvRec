# Issue #1136 relative Ollivier–Ricci prior screening

## Question

Can one training-only prior decide which motif benefits from edge-level Ollivier–Ricci curvature weighting before RQ-VAE training? This issue tests only relative ORC as a tie-breaker among early edges with similar raw weights.

## Result

**0/5 motifs pass.** Four have `NO_EVIDENCE`; directed `ffl` has `COVERAGE_INSUFFICIENT`.

| motif | direction | resolvable | sources | pairs | raw [95% CI] | ORC [95% CI] | shuffle q95 | conclusion |
|---|---|---:|---:|---:|---|---|---:|---|
| m3 | undirected | 0.0400 | 20 | 111 | 0.3243 [0.0556,0.5758] | 0.4000 [0.2580,0.5570] | 0.5318 | NO_EVIDENCE |
| wedge | undirected | 0.0340 | 20 | 116 | 0.5133 [0.3386,0.7604] | 0.5862 [0.4455,0.7834] | 0.6211 | NO_EVIDENCE |
| m4 | undirected | 0.0363 | 20 | 464 | 0.0000 [0.0000,0.0000]* | 0.4547 [0.3140,0.5906] | 0.6039 | NO_EVIDENCE |
| ffl | directed | 0.0162 | 9 | 36 | 0.6087 [0.2222,0.8333] | 0.6389 [0.3889,0.8182] | 0.6944 | COVERAGE_INSUFFICIENT |
| recip | undirected | 0.0247 | 20 | 339 | null** | 0.4818 [0.3933,0.5512] | 0.5854 | NO_EVIDENCE |

\* m4 raw contrast has only 2 non-tied pairs; the point estimate is not interpretable.
\** recip has no non-tied raw-weight pairs; only ORC differences exist.

## What blocks a pilot

- ORC does not beat both the raw weight and the same-source shuffle control on any motif.
- Structural adjustability is low: only 1.6–4.0% of items have at least two computed incident ORC values with a non-zero range; `degree>=2` is high but curvature is nearly flat relative to the sampled variation.
- `ffl` does not reach 20 sources under the directed protocol; it is not silently symmetrised.
- `recip` is structurally sparse (`degree>=2` = 0.3315) and its raw-weight contrast is empty.
- The result is a prior-screen negative, not a recall claim. No test set was used.

## Protocol and controls

Locked in `PREREGISTRATION.md` (v5). Early graph only; validation labels never enter curvature. Exact `W1` via POT `ot.emd2`. Source-grouped bootstrap (1,000) and 200 within-source curvature shuffles. Runtime caps 20 sources / degree 48 / 50 pairs per source were fixed before m4/ffl/recip outcomes and are above the support floor. Earlier uncapped/looser runs are retained only as sensitivity logs.

## Boundaries

No Stage2, SID export, Stage3, Stage4/R2, replay, multi-seed, test-set tuning, production graph, coordinate, model or codebook change.

## Reproduction

```bash
python3.10 results/research/issue1136/orc_screen.py
```

Final wall time: 86.5 s; `ORC_PRIOR.json` is the machine-readable table.
