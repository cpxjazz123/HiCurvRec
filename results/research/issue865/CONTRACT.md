# Issue #865 CONTRACT — complexity and zero-inference-overhead audit (no training)

- issue: #865
- body sha256: fcd8c4a57dafe980ab6a84fc2184f9326f4a16ca1f7cef6c998008c94e54464b
- locked repo SHA: 9d372b450b7fc854327b63b0c46a88afcb332df2
- INFRA_MODE: **FROZEN** (read-only; outputs only in results/research/issue865/)
- training: **NONE** — no Stage2/SID export/Stage3/Stage4

## Acceptance

C1. OVERHEAD_TABLE.json/md and LATEX_OVERHEAD_TABLE.tex with the measured offline kernel
    construction cost (edges, valid, kernel/SVD/total seconds, zero-curvature baseline, relative
    increment, peak RSS) and the parameter accounting.
C2. Zero-inference-overhead verification: RQ-VAE parameter inventory identical on all five arms and
    the source baseline; the Stage3 T5 non-embedding architecture identical; the kernel adds 0
    parameters (the readout head is Stage2-only).
C3. pytest parses the tex and matches every number to the measurement JSONs.
