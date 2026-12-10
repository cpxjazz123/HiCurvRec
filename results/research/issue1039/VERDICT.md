# Issue #1039 verdict

PASS (first segment).

- CALK reweights the frozen graph-coordinate loss only; target, graph and model are unchanged.
- Degenerate curvature/gamma delegates to the frozen loss bitwise.
- Five trees share one `calk.py`; constants are fixed; no motif branches.
- Unit tests, gradcheck, 1-step CPU/CUDA, DDP/CUDA and model zero diff all pass.
- No training, no Stage2/SID/Stage3/Stage4; second segment awaits a separate authorization.
