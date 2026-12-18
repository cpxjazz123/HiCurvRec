# MotifGraphSID v78 Diagnostic: Hyperbolic-vs-Euclidean Rank Equivalence and Radial Variation

Status: **diagnostic-only; no formal Stage2/Stage3 training.**
Round: 80/100. Output JSON:
`results/research/motifgraphsid/V78_HYPERBOLIC_RANK_EQUIVALENCE_AUDIT.json`
(sha256 `216a813236e1f2f908dd4b7702bce2aca44fa1dd48b003081af0b4b05430d2b0`).
Script: `results/research/motifgraphsid/diagnose_v78_hyperbolic_rank_equivalence.py`.

## 1. Scope and leakage boundary

- Audited arms: `v3`, `v38`, `v41`, `v54`, `v72`, `v74`, `v75`.
- Inputs read: catalog Stage1 embeddings
  `stage1_GeneEmbedding/output_2018/sentence_t5.npy` (9,922×768), saved frozen
  target `.npz` files, saved Stage2 model and readout-head checkpoints, saved
  SID exports and existing Stage3 result JSONs.
- **No** `train.parquet`/`valid.parquet`/`test.parquet` labels were read; no
  test-set tuning or formal training occurred.
- Deterministic sample: 512 item ids (`np.linspace(0, 9921, 512)`) for
  pairwise distance-rank statistics (130,816 item pairs per comparison).

## 2. Stage4 MCP call (required this round)

Called:

```bash
mcp__stage4_collect --arm TIGER_2018_motifgraphsid_v75_hyperbolic_rq \
  --baseline TIGER_2018_motifgraphsid_v3_rq
```

Exit `0`; bundle unchanged:
`results/research/motifgraphsid/stage4/TIGER_2018_motifgraphsid_v75_hyperbolic_rq/TIGER_2018_motifgraphsid_v3_rq/4e829b73bb92_5ac79efa7647/collect.json`
sha256 `7fdeff9b98df2ea47ef9f598fa02d651c7f4a960c79e2dd905aed3df33a27a55`.

| Stage4 metric (v75 vs v3) | Value |
|---|---|
| validation paired top-10 | `1485 vs 806`, delta **+2.745pp**, `p=2.019e-121`, CI `[2.5026, 2.9636]pp`, discordant `806/127`, `n=24734` |
| top-5 / top-1 | `1337 vs 612` (+2.931pp, p=9.354e-164); `513 vs 270` (+0.982pp, p=5.146e-27) |
| SID layers | L1 `146 vs 46` (collision `.985285 vs .995364`); L2 `6729 vs 4276` (`.321810 vs .569039`); L3 `9587 vs 9482` (`.033763 vs .044346`) |
| migration | L1 `.015723`; L2 `0`; L3 `0`; full `0` |
| target geometry | overlap@10 `.4694`; effrank `24.600 vs 25.313`; mean pair cos `.036604 vs .114722`; mask agreement `1.0` |

## 3. Frozen target rank equivalence

All frozen targets are unit radius on valid rows (`max |norm-1|` ≤ `1.2e-7`).
For every target, on 512 deterministic valid items (130,816 pairs), squared
Euclidean distance and c=1 Lorentz hyperbolic tangent distance have **identical
ordering**:

| Target sha (arms) | Unit-norm max abs error | Norm min / max | Pairwise Spearman rho | Pairwise Kendall tau | Top-10 overlap | Top-50 overlap | Top-1 neighbor change |
|---|---:|---|---:|---:|---:|---:|---:|
| `5ac79efa7647` (v3) | 1.17e-7 | .99999988 / 1.00000011 | **1.000000** | **1.000000** | **1.0** | **1.0** | **0.0** |
| `65e60300480b` (v38) | 1.18e-7 | .99999988 / 1.00000012 | **1.000000** | **1.000000** | **1.0** | **1.0** | **0.0** |
| `4e829b73bb92` (v41, v54, v75) | 1.12e-7 | .99999989 / 1.00000011 | **1.000000** | **1.000000** | **1.0** | **1.0** | **0.0** |
| `3941cd1cc906` (v72) | 2.60e-8 | .99999997 / 1.00000003 | **1.000000** | **1.000000** | **1.0** | **1.0** | **0.0** |
| `7a1f3c3b74c8` (v74) | 1.11e-7 | .99999989 / 1.00000011 | **1.000000** | **1.000000** | **1.0** | **1.0** | **0.0** |

Normalized-direction comparison is likewise exact (rho/tau/top-k overlap 1.0,
top-1 change 0.0). At constant unit radius, c=1 hyperbolic distance is an exact
monotone transform of dot-product/cosine, so it cannot change next-item ranking
order or target-side neighbor structure; all observed v41 target-builder / v72
midpoint / v74 isometry differences came from Euclidean-space target changes,
not hyperbolic ranking order.

## 4. Trained readout prediction norms and rank equivalence

Readout predictions `p = head(q)` were reconstructed from saved final Stage2
`rqvae_best.pth` and `motifgraphsid_head.pth` on catalog embeddings, using each
arm's trained quantization path (Euclidean for all except v75 hyperbolic path).
Norms are not unit-constrained and vary moderately: mean ~0.50–0.62, std
~0.12–0.17, min ~0.24–0.34, max ~1.00–1.14 (max/min ~3–4×).

| Arm | q-path metric | Norm mean / std / min / max | Raw Spearman | Raw Kendall | Raw top-10 overlap | Raw top-50 overlap | Raw top-1 change | Normalized rho/tau/top10/top50/top1-change | Token match framework / trainer backup |
|---|---|---:|---:|---:|---:|---:|---:|---|---|
| v3 | euclidean | .6115 / .1164 / .340 / 1.006 | .999594 | .983113 | .9740 | .9833 | .0371 | 1 / 1 / 1 / 1 / 0 | True / — |
| v38 | euclidean | .6012 / .1502 / .246 / 1.125 | .999262 | .977224 | .9684 | .9760 | .0352 | 1 / 1 / 1 / 1 / 0 | True / — |
| v41 | euclidean | .6191 / .1640 / .269 / 1.079 | .999174 | .976061 | .9697 | .9734 | .0488 | 1 / 1 / 1 / 1 / 0 | True / — |
| v54 | euclidean | .4963 / .1622 / .244 / 1.003 | .999844 | .990196 | .9904 | .9890 | .0176 | 1 / 1 / 1 / 1 / 0 | True / — |
| v72 | euclidean | .6094 / .1570 / .252 / 1.071 | .999272 | .977367 | .9689 | .9757 | .0352 | 1 / 1 / 1 / 1 / 0 | True / — |
| v74 | euclidean | .6239 / .1665 / .246 / 1.143 | .999179 | .976343 | .9641 | .9732 | .0449 | 1 / 1 / 1 / 1 / 0 | True / — |
| v75 | hyperbolic | .6203 / .1645 / .275 / 1.089 | .999197 | .976509 | .9678 | .9736 | .0449 | 1 / 1 / 1 / 1 / 0 | False / True |

Findings:

- **Normalized readout directions** again give exact hyperbolic-Euclidean rank
  equivalence (rho/tau 1, top-k overlap 1, top-1 change 0) for every arm.
- Raw prediction radial spread is the **only** source of non-equivalence:
  Spearman rho remains `.99917–.99984`, Kendall `.976–.990`, top-10 neighbor
  overlap `.964–.990`, top-50 `.973–.989`, and top-1 neighbor changes on
  `1.8%–4.9%` of sampled items. Thus even with radial spread ~3–4× max/min,
  hyperbolic distance changes only a small boundary set of ranking neighbors;
  it does not create a new global hierarchy geometry.
- v41 and v74 (largest radial spread) show the largest raw top10 neighbor
  shifts (`.9697` / `.9641`), while v54 (smallest max norm and lower mean)
  shows the smallest (`.9904`); matched with v73/v74 results, all observed
  Stage3 deltas track discrete assignment/readout perturbations rather than
  hyperbolic radius ordering capacity.

## 5. Existing Stage3 reference metrics (no new formal run this round)

- Best overall: **v41**, R@10 `.106168`, R@5 `.084733`, NDCG@10 `.077928`, full
  hits `2630`.
- v3 baseline: R@10 `.1041095`, R@5 `.0836428`, NDCG@10 `.0759519`.
- Historical base/beh: base_rq R@10 `.094663`; beh_rq R@10 `.103585`.
- v38 best NDCG@10 `.078136`; v54 best clean hyperbolic readout R@10 `.105482`.
- v75 formal Stage3 R@10 `.100840` remains flagged invalid for hyperbolic SID
  export evaluation (framework Euclidean re-export, 182 differing items); its
  trainer hyperbolic token match is confirmed again (`token_match_backup=True`,
  `token_match_framework=False`).

## 6. Decision and next step

- At unit radius (all frozen targets in the best MotifGraphSID arms), hyperbolic
  and Euclidean distance orderings are mathematically identical; hyperbolic
  next-item ranking adds no ordering capacity.
- Trained readout predictions have moderate radial variation and produce only
  1–5% boundary neighbor changes between Euclidean and hyperbolic ordering;
  normalized directions are again exactly equivalent. Combined with prior
  failed radial/curvature/readout-loss candidates (`v6–v22`, `v50–v68`, etc.),
  no structurally non-order-isomorphic, non-tunable hyperbolic mechanism is
  currently supported by evidence.
- **Current hyperbolic target/rank/quantization-metric branch is closed.**
  v41 remains best; no duplicate mechanism/seed rerun will be launched.
- Next round (v79, diagnostic-only): audit historical radial/hyperbolic arms'
  saved readout prediction norm spread vs Stage3 outcomes where checkpoints/heads
  are available, plus verify the candidate-level export-fidelity regression
  requirement; document a final branch-closure evidence table without formal
  training. Keep loop `status="continue"` until max rounds.
