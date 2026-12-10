Issue #1042 TR-CBT first segment **PASS**; closing for white-box review.

- Mechanism: only the four 8-dim target coordinate blocks get a trust-region temperature `s_k = exp(clip(kappa*gamma*d_k, -0.15, 0.15))`, `kappa=||c||/(||c||+1)`; `coords' = coords*s_k`, `raw' = coords'*sd+mu`; graph/model/loss/SID export untouched.
- `c=0` or `gamma=0` returns the frozen arrays including `content_digest` bitwise.
- Scales 0.861-1.162; Procrustes (full, optimal global scale) 0.00000 / 0.00043 / 0.11767 / 0.05467 / 0.13277 ≤ 0.15 for m3/ffl/wedge/m4/recip. Note: orthogonal-only Procrustes of a uniform `s` is `e^0.15-1 = 0.1618 > 0.15` by construction, so the scale-free definition is the only one consistent with the pre-registered bound; raw coordinate deltas are reported too.
- Five trees copied from `graphcoord/<m>_rq`; `trcbt.py` SHA-256 `593e30aa…` identical; targets and identities under `results/research/issue1042/`; `GraphTarget` accepts all five.
- Tests 50/45/45/47/44 passed; 1-step CPU/CUDA reach 10 optimizer steps with positive graph loss; DDP gloo 4-rank and CUDA smokes PASS; `model/*.py` 20/20 zero diff.
- No Stage2/SID/Stage3/Stage4, no training, no replay. Commit follows.
