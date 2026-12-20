# Round 146 Diagnosis — decoupled direction-radius tangent target

## Evidence from round 145
- Observed Stage3 R@10 ordering was `A > C > B > D` (`0.0996286 > 0.0947441 > 0.0925238 > 0.0914742`); neither required ordering held.
- Round 145 removed global isotropy and passed raw fusion vectors through bounded radial `apply_norm_control(fuse_normalize=False)`. B/D angular diversity collapsed: target effective ranks `1.21/1.44`, mean cosines `0.933/0.732`, norms near the 4.0 cap; Stage2 L1 distinct fell to `10/15`; Stage3 R@10 fell to `0.0925/0.0915`.
- C retained angular diversity (`effrank 22.63`) but also regressed (`R@10 0.0947`); D relation loss dropped (`1.2909 -> 1.0746`) but downstream ranking did not improve.

## Round 146 hypothesis and six checks
1. Is the change isolated to MotifGraphSID? Yes: only target geometry/readout changes; Stage2/Stage3 configs otherwise inherit v3.
2. Are the fixed group definitions preserved? Yes: A fixed reused; B hyperbolic ranking only; C Euclidean ranking + train-only multigranularity relation; D hyperbolic ranking + train-only relation; fresh r146_B/C/D trees bind frozen targets.
3. Are model/quantizer/training configs unchanged? Yes: 4 GPU, 1000 epochs, seed 42, batch 4096/rank/global 16384; Stage3 150 epochs, beam 20, deterministic.
4. Are labels leakage-free? Yes: relation pools read only from `results/research/rq2_multigranularity_geometry/relation_supervision_pools.npz` with trainer split; valid/test hierarchies are evaluation only.
5. Is the mechanism mathematically well-defined? Yes: unit-normalized angular direction `u_i` from v3 `ControlledViewFusion(fuse_normalize=True)` is multiplied by an independently learned positive bounded radial scalar `r_i = 4*sigmoid(s_i)` initialized at `r_i=1` (`s_i=log(1/3)`), producing `z_i = r_i*u_i`; invalid rows zeroed; global isotropic weight stays `0.0`; C/D use scale-free log-ratio relation loss with `eps=1e-6`; B/D export tangent targets to RQ-VAE.
6. What falsifies the hypothesis? Target ranking collapse or failure of B–D to satisfy `D > C > B > A` / `D > B > C > A` under complete formal Stage2/Stage3.

## Target-training observation (recorded before formal Stage2)
- B: effective rank `4.622`, mean cosine `0.1502`, norms `0.083 / 1.420 / 3.898`, target test top10 `0.07136`.
- C: effective rank `5.103`, mean cosine `0.5330`, norms `0.196 / 1.162 / 3.283`, relation loss `1.2741 -> 0.6932`, target test top10 `0.05179`.
- D: effective rank `2.855`, mean cosine `0.5474`, norms `0.127 / 1.005 / 3.057`, relation loss `1.2800 -> 0.6013`, target test top10 `0.04295`.
- The relation loss now decreased substantially for C/D, but radial logits and angular directions still co-collapsed (low effective rank, high mean cosine) and target ranking accuracy was low; formal B–D Stage2/Stage3 will complete and be reported regardless. Next hypothesis will need an explicit angular-diversity constraint while retaining radial freedom.
