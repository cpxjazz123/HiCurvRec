# Paper-level claims (single-card, Phase 1–5 freeze)

Source of truth: `results/research/issue1032/FINAL_SINGLE_CARD_SUMMARY.json`
(sha256 recorded in `AE_VERIFICATION.json`). No number below was recomputed.

## Claim 1 — the kernel is motif-dependent

A curvature-kernel graph-coordinate target transform (`v23`, calibrated per motif)
does not generalise across the five graph motifs. Under a same-target comparison
(the only clean mechanism evidence), it is beneficial on the tri-motif, marginal on
the FFL motif, and harmful on the wedge, 4-node-motif and reciprocal-relation
motifs.

## Claim 2 — magnitude and direction

| motif | Phase 1 (Euclidean) | S_single | same-target | Δ vs S_single | Δ vs Phase 1 | verdict |
|---|---:|---:|---:|---:|---:|---|
| m3 | 1,778 | 1,808 | **1,822** | **+14** | +44 | POSITIVE |
| ffl | 1,769 | 1,799 | 1,796 | −3 | +27 | PARTIAL |
| wedge | 1,981 | 2,011 | 1,937 | −74 | −44 | NEGATIVE |
| m4 | 2,021 | 2,051 | 1,861 | −190 | −160 | NEGATIVE |
| recip | 2,136 | 2,166 | 1,802 | −364 | −334 | NEGATIVE |

`hits@10` on the fixed 24,772-row Amazon-2018 Instruments test set. `S_single` is the
signed single-target reference for the same target lineage.

## Claim 3 — failure mechanism

- **wedge / m4**: full-kernel reweighting flattens the dominant retrieval structure;
  both lose hits against their own Euclidean baselines.
- **recip**: the `k64` target has a near-degenerate spectrum — 30 near-degenerate
  directions at `REL_GAP_TOL=0.01`, 92.29% of the spectral energy, only 2 separated
  directions. Kernel reweighting cannot preserve the L1 assignment. The two
  corrective variants also fail and degrade further:
  top-8 spectral split → 1,786; degenerate-subspace protection → 1,742.

## Claim 4 — what is *not* claimed

- Not "5/5 positive"; not a "universal curvature kernel".
- Phase 2 (target-lineage-confounded) is excluded from mechanism claims.
- No ffl-specific kernel was built; ffl stays PARTIAL and is not promoted.
- Old four-card results are historical only and are not used for any verdict.

## Wording for the abstract

> A curvature-kernel target transform improves semantic-ID quality on the
> tri-motif (+44 hits@10 over the signed same-target reference) and is close on
> FFL (+27 over the Euclidean baseline, 3 short of the signed reference), but it
> degrades wedge, 4-node-motif and reciprocal-relation targets. The transform is
> therefore motif-dependent rather than universal, and we report its boundary
> instead of claiming cross-motif generalisation.
