## #678 active-mechanism negative result — m3 expert remains below 2,397

**Official result:** **1,883 / 24,772** hits (`R@10 = 0.0760132408`) vs `baseline_ref = 2,367` → **−484 hits (−1.9538 pp)**; vs `S(m3) = 2,397` → **−514**. The spherical path was active, not a silent Euclidean fallback.

### Activation evidence
- `κ̄_pos = 0.4290848290232162`, `c = 0.4290848290232162`, `R = 1.5267258740644345`.
- All 3 RQ levels `SphericalVQLayer`; startup raises on any fallback.
- `geodesic_assignment_share = 1.0`, `z_over_R_max = 1.6235`, code radius `1.52661`.
- SID admission: collision `0.2770610764` (< 0.40), occupancy `256/256/253`,
  SID `d9a20d79c793182e820225903c4da2f05134b564e440415ffe702a7320e1e8eb`.

### Stage2 implementation finding
The unregularized spherical codebook collapsed to one L1 code (`l1_unique=1`,
collision 0.98). The final generation uses a mean off-diagonal cosine penalty
(`0.1`) and enables Sinkhorn balancing on all spherical levels; that removes
the collapse but leaves a weak L1 (`l1_hard_er = 8.1324`, entropy 7.992 bits).

### Stage3 / Stage4 / R2
- Stage3: `Dec-06-2026_01-21-59`, 4 ranks, 150 epochs, seed 42, beam 20;
  `R@5 = 0.0636605845`.
- Row-level vs 2,367: 240 gained, 724 lost, net −484; 964/24,772 rows disagree.
- Stage4 `audit_20261205T143030Z`: **PASS**, `archive_ready=true`, `issues=[]`.
- R2: **`r2:genrec/361/`**.
- Tests: **57 passed**.

### Verdict
H1/H3/H4 supported; **H2 refuted**. This is an active-mechanism failure, so m3
is **not** passed and ffl must not start. The c=0.05 attempt is retained only as
a rejected diagnostic (it violated `c=clamp(κ̄_pos, c_min, c_max)` by setting
`c_max < κ̄_pos`). The issue remains open for the next m3 iteration.
