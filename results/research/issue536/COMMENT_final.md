## Issue #536 closed — RicciFlowRQ: zero-bias discrete Ricci-flow motif target

Frozen protocol, one formal run, 24,772 test rows.

**Target**: `results/research/issue536/motif_tri_ricciflow_coords.npz`
(sha256 `4eb317fc…`, digest `92573924…`). Parameter-free Forman-Ricci flow with the
closed-form scale: `gamma_raw = -0.6469`, `gamma* = -0.6095`, multiplier in
`[e^-0.914, e^+1.187]`, support 73,447 edges and coverage 7,852/9,922 exactly preserved.
The sign is data-decided; synthetic clique/bipartite graphs solve `+0.69` / `-0.78`.

**Stage2** `stage2_cd7d982db6be409fb8584a022c8c8fdf`: collision 0.078815, audit_loss
0.040647 (better than graphm3's 0.04151), `l1_hard_er` 13.5116, SID sha
`bfd981a4…`. `model/` byte-identical to graphm3; linear head and full-code Huber
unchanged.

**Stage3** `Dec-03-2026_11-26-54`: R@10 **0.09199903116421766** (2,279 hits), R@5
0.07391410. Paired: graphm3 -189, gyrocurv2 -101, r2_163 -271, r2_123 -287.

**Decomposition**: L1/L2/L3/4th failures 12,892 / 7,830 / 985 / 786; L2|L1 0.3409,
L3|L2 0.7568. The flow improves the fine levels but costs **1,145 L1 first failures**;
the Euclidean diffusion remains the better coarse quantiser.

**Conclusion**: the source-geometry hypothesis is refuted. A better coordinate fit and
non-trivial topology-aware reweighting do not transfer to next-item recall. H1/H3 refuted,
H4 (bitwise zero-curvature degeneracy) and H5 (subspace median cosine 0.9985) supported.
No rerun, ablation or seed sweep.

**Stage4** PASS, `archive_ready=true`, `issues=[]` (`audit_20261203T003750Z.json`).
**R2** `r2:genrec/234/` (49 files, ledger 249). Evidence under
`results/research/issue536/` plus `stage2_metrics/bfd981a4….json`.
