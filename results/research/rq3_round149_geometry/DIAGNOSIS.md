# Round 149 Diagnosis - relation-only radial parameter with stop-gradient to ranking

## Evidence from round 148
- Observed Stage3 R@10 ordering after radial anchor: `A > B > D > C` (`0.0996286 > 0.0981350 > 0.0968432 > 0.0955111`); neither required D-first ordering held.
- Radial anchor improved B from Round 147 `0.09321` to `0.098135` and B/D Stage4 validation top-10 were positive vs v3 (`+1.597pp` / `+1.140pp`), but anchor weight 1.0 did not stop next-item ranking gradients from moving radii away from 1 (anchor loss `0.124/0.355/0.189`, norm max `3.62-3.91`). B therefore did not recover Round 143 unit-norm target quality (`0.1020`); D's Stage3 L3 conditional accuracy `86.4%` trailed B `90.9%`.

## Round 149 mechanism
- Retain v3 unit-normalized angular directions `u_i` and angular isotropic second-moment penalty weight 1.0 on valid `U`.
- Keep bounded radial scalar `r_i=4*sigmoid(s_i)` initialized at `r_i=1` (`s_i=log(1/3)`) and `z_i=r_i*u_i`.
- Ranking and candidate logits use `z_rank = r_i.detach() * u_i`; only train-only multigranularity relation loss uses `z_rel = r_i * u_i` and updates radial scalar `s_i` (C/D). B has no relation loss, so `s_i` receives no updates and stays exactly at `r_i=1`, recovering Round 143 unit-norm angular-isotropic target quality.
- C uses identical radial parameterization as Euclidean geometry control; B/D use hyperbolic tangent-space distances; C/D keep scale-free log-ratio relation supervision (`weight 1.0`, 512 pairs/class/level, `eps=1e-6`).
- A remains the fixed reused baseline; B/C/D use identical Stage2/Stage3 recipes and differ only in Euclidean/hyperbolic geometry and relation supervision.

## Target training diagnostics (before formal Stage2)
- B: target test top10 0.07833, effrank 31.95, mean cos 0.00225, norm 1.000/1.000/1.000 (unit); no relation/radial update.
- C: target test top10 0.06723, effrank 29.39, mean cos 0.03175, norm 0.013/1.079/3.710, relation 1.2898 -> 0.8359.
- D: target test top10 0.07031, effrank 28.45, mean cos 0.00673, norm 0.014/1.061/3.691, relation 1.2955 -> 0.8409.
- Notable: relation loss dropped strongly (~35%) under relation-only radial updates, while B exactly preserves unit norm. Formal B-D Stage2/Stage3 will complete and be reported regardless of sign.
