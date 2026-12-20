# Round 145 Diagnosis — radial-free bounded tangent targets without global isotropy

## Evidence from round 144
- Observed Stage3 R@10 ordering: `A > C > B > D` (`0.0996286 > 0.0982965 > 0.0981754 > 0.0979735`); neither required D-first ordering held.
- Fixed A target effective rank `25.314`, mean cosine `0.11481`; Stage2 L1 distinct `49`, L1 Hard ER `0.7997`, Conditional G3 `1.6284`.
- Round 144 isotropic penalty drove B–D target effective ranks to `31.14–31.95`, mean cosines to `0.002–0.047`, Stage2 L1 distinct to `144–255`, and Hard ER to `0.878–0.920`; Stage3 L1 hits were `11707/15533/12399` vs fixed A `21624`.
- C/D scale-free log-ratio relation loss stayed flat/increased (`C 1.2913->1.3352`, `D 1.2973->1.3228`), while D had the strongest validation paired target top10 gain against v3 (`+2.2237pp`, p=6.71e-83) but the lowest Stage3 R@10.

## Round 145 hypothesis and six checks
1. Is the change isolated to MotifGraphSID? Yes: only target geometry/regularization changes; Stage2/Stage3 configs and candidate trees otherwise inherit v3.
2. Are the fixed group definitions preserved? Yes: A fixed reused; B hyperbolic ranking only; C Euclidean ranking + train-only multigranularity relation; D hyperbolic ranking + train-only relation; each B–D arm has a fresh tree and frozen target.
3. Are model/quantizer/training configs unchanged? Yes: 4 GPU, 1000 epochs, seed 42, batch 4096/rank/global 16384; Stage3 150 epochs, beam 20, deterministic.
4. Are labels leakage-free? Yes: relation pools read only from `results/research/rq2_multigranularity_geometry/relation_supervision_pools.npz`, source split `train`; valid/test hierarchies are evaluation only.
5. Is the mechanism mathematically defined? Yes: `apply_norm_control(fuse_normalize=False, max_norm=4.0)` maps `norm -> 4*tanh(norm/4)` preserving direction; global `L_iso` weight is `0.0`; C/D retain scale-free log-ratio relation loss with `eps=1e-6`; B/D still export origin tangent coordinates to RQ-VAE.
6. What falsifies the hypothesis? Target ranking collapse or failure of B–D to satisfy `D > C > B > A` / `D > B > C > A` under the complete formal Stage2/Stage3 protocol.

## Target-training observation (recorded before formal Stage2)
- B: effective rank `1.210`, mean cosine `0.933`, norm mean `3.783`; target test top10 `0.05005`.
- C: effective rank `22.629`, mean cosine `0.0862`, norm mean `3.747`; relation loss `1.2874 -> 1.3141`; target test top10 `0.06893`.
- D: effective rank `1.443`, mean cosine `0.759`, norm mean `3.378`; relation loss `1.2909 -> 1.0746`; target test top10 `0.05531`.
- Radial freedom without angular isotropy collapsed B/D angular diversity and inflated norms near the 4.0 cap; formal B–D Stage2/Stage3 will be completed and reported regardless. Next hypothesis after this round will need angular diversity protection while retaining radial freedom, without returning to the global isotropic flattening penalty.
