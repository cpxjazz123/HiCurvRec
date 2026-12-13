# Issue #1149 contract - v60b evidence-chain repair (owner-corrected, no training)

**INFRA_MODE = FROZEN.** Issue #1149 explicitly forbids training and Stage3
reranking. Only mechanism/evidence code and offline checks are allowed.

## Required repairs

1. `shape_mode` / `offline_precheck` interface must run from clean code (no
   `KeyError: 'delta'`); evidence hashes and pytest counts must agree.
2. `half_split_components` + `permuted_u` + trainer arm selection are present;
   `L2|L1`/`L3|L2` are future-run metrics (no training here).
3. Frozen L1 must `array_equal` the authoritative Phase-1 SID `221404d6...`.
4. A real `optimizer.step()` test must assert L1 tokens and L1 codebook are
   unchanged.
5. `model/*.py` must be 4/4 identical to
   `euclidean_5motif/TIGER_2018_graphrecip_k64_base_rq/model/`.
6. Offline precheck must expose item-level activation and readout absorbability:
   fit a linear `W*` on the first 1,024 valid residual rows and require
   `1 - ||Delta - W* r|| / ||Delta|| >= 0.10`.

## Owner-corrected mechanism

```text
w = exp(clip(F_orth / mean|F_orth|, -3, 3))       # signed, no abs
Delta_i = beta_C * (I - P0_C)[u_C(i) * r_i]       # per item, rank 32
```

`u_C` sign: largest-magnitude entry positive. `P0` uses the exact full-component
mean. The head reads only `r = z - q1`; frozen L1 is never an input.

## Acceptance

- Evidence chain reproducible; no stale hash/count.
- L1 SID equality 0 mismatches; optimizer-step isolation passes.
- Model 4/4 aligned to euclidean reference.
- Offline activation/clip/absorbability reported honestly.
- If absorbability <0.10: report `INERT_READOUT`, do not train, do not tune.
- No Stage2/SID/Stage3/Stage4/R2/training.
