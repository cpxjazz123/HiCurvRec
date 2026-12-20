# Round 148 Diagnosis - radial anchor regularization

## Evidence from round 147
- Observed Stage3 R@10 ordering: `A > D > C > B` (`0.0996286 > 0.0970047 > 0.0965606 > 0.0932101`); neither required D-first ordering held.
- Angular isotropy fixed Round 146 collapse (Stage4 effrank 31.34/31.37/30.23 for B/C/D, mean cos 0.00445/0.04300/0.00444, overlap@10 0.378/0.427/0.360) and restored internal ordering `D > C > B`, but fixed A remained 0.2624pp ahead.
- Fixed A has much stronger coarse L1 prefix sharing (L1 distinct 49, L1 Hard ER 0.7997 vs B–D 0.921–0.940 with 213–244 L1 codes; validation L1 prefix deltas -11.3 to -13.2pp). Full radial freedom lowered B/C target quality relative to Round 143 unit-norm angular-isotropic targets (Round 143 B target test top10 0.07833, Stage3 R@10 0.1020; Round 147 B target test top10 0.06739, Stage3 R@10 0.09321).

## Round 148 mechanism
- Keep Round 147 unit-normalized angular directions `u_i`, angular isotropic second-moment penalty weight 1.0 on valid `U`, and decoupled bounded radial scalar `r_i=4*sigmoid(s_i)` initialized at `r_i=1` with `z_i=r_i*u_i`.
- Add fixed radial anchor penalty weight 1.0: `mean over valid items of (log r_i)^2`. Radial deviations from unit radius are therefore admitted only when driven by train-only multigranularity relation supervision; B/C should recover Round 143 unit-norm target quality while D keeps relation-driven radial structure.
- A remains the fixed reused baseline; B/C/D use identical Stage2/Stage3 recipes and differ only in Euclidean/hyperbolic geometry and relation supervision.

## Target training diagnostics (before formal Stage2)
- B: target test top10 0.06788, effrank 31.27, mean cos 0.00265, norm 0.779/1.278/3.910, anchor loss 0 -> 0.1240.
- C: target test top10 0.06662, effrank 31.18, mean cos 0.03950, norm 0.640/1.689/3.777, relation 1.2898 -> 1.2361, anchor loss 0 -> 0.3555.
- D: target test top10 0.07448, effrank 29.86, mean cos 0.00415, norm 0.244/1.308/3.618, relation 1.2955 -> 1.0501, anchor loss 0 -> 0.1892.
- Formal B–D Stage2/Stage3 will complete and be reported regardless of sign.
