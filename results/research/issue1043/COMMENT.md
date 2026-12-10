Issue #1043 U3b **PASS**; closing for white-box review.

- Fixed the uniform component: `d_centered = d - mean(d)` before the clip; m3/ffl now have 4 distinct block scales instead of a uniform `e^0.15`.
- Hard trust region: orthogonal-only Procrustes and raw delta are now the acceptance metrics, with a shared projection factor `alpha` (bisection) enforcing both <= 0.15. Results: m3 0.0380/0.0380, ffl 0.0687/0.0688, wedge 0.1233/0.1238, m4 0.1108/0.1108, recip 0.1499/0.1500 (alpha 0.9936). Sum log s = 0.0/0.0/0.1841/-0.0221/0.0.
- `c=0` or `gamma=0` returns the frozen arrays including digest bitwise; `trcbt.py` SHA-256 `67d1b312…` in all five; targets in `results/research/issue1043/`; `GraphTarget` loads 5/5.
- Tests 52/47/47/49/46 passed; 1-step CPU/CUDA 10 optimizer steps with graph loss > 0; DDP gloo 4-rank and CUDA smokes PASS; `model/*.py` 20/20 zero diff.
- No Stage2/SID/Stage3/Stage4, no training, no replay. `#1042` evidence is left untouched.
