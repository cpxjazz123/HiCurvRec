## Issue #378 — acceptance checklist frozen; INFRA_MODE = FROZEN

- Issue body: `results/research/issue378/ISSUE.md`, sha256 `de6bcea6c1403b80f54d1928ece8d7e0a05de926ea91b684f938e6c8f70910a4`.
- Acceptance checklist: C1–C12 in `results/research/issue378/RUN_LOG.md` (target recomputation, isolated-row zero update, head/encoder gradients, hard-quantized input, small-graph one-step/two-hop, target swap, aux-off consistency, coverage/occupancy/max bucket, KMeans seed, single-card).
- `INFRA_MODE = FROZEN`: the issue does not authorize public-infra work. Only the candidate tree and `results/research/issue378/` change. `assets/` binaries are read-only; the derived target is mechanism evidence under `results/research/issue378/`.
- Training is required: the title says "Train ..." and C5–C11 need new weights/SID; Stage2 is 1000 epochs, seed 42, single-card, global batch 4096, no early stop. Stage3 uses the frozen 2018 protocol.
- Arm: `stage2_RQ-VAE/TIGER_2018_graphcoord_rq`, copied from the only frozen source `baseline/TIGER_2018_beh_rq`; `TIGER_2018_finehop_rq` was archived, `TIGER_2018_letter4_rq` remains because another worker is actively advancing it for #357.
- Frozen inputs: train `813b24be…`, items `bec0dd07…`, embeddings `92034551…`, graph `21307d05…`, item map `d425d664…`, metadata `7b6ccc7f…`. The 9,922-node graph is symmetric, 230,728 directed entries, 9 isolated nodes; coverage 0.999093.

`results/research/issue378/INFRA_BASELINE.json` pins the protected components at round start (244 files). No public component has been modified.
