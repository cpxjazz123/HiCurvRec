# Issue #342 — VERDICT

Mechanism experiment (training required): the encoder-only graph midpoint-deviation auxiliary on the
frozen beh_rq baseline vs its within-layer permuted-target control. INFRA_MODE `FROZEN`. 2018 only,
seed 42, Stage2 1000 epochs, frozen Stage3.

## C1 — the quadruple asset (frozen from the training graph)

`build_midpoint_342.py` → `midpoint_342.npz` + `MIDPOINT_342.json` (the graph sha256
`21307d05…`, the baseline checkpoint `94f5e9e2…`). 39,528 training quadruples from the frozen 2018
training graph (`behavior_graph_2018`, 9,922 nodes / 115,364 undirected edges); Δ_graph by the
unweighted shortest paths; 0 unreachable; **93.7 % of the M nodes are graph geodesic midpoints of
B, C** (37,050/39,528); the reference point A is a geodesic midpoint of (B, C) in 14 rows. Held-out
quadruples: 19,764, disjoint from training (0 overlap). Δ_graph: mean 2.2836, std 3.0318, range
[−6.75, 10.0].

## C2 — the mechanism (frozen contract)

`Δ_d = d(A,M)² + d(B,C)²/4 − (d(A,B)²+d(A,C)²)/2` on the pre-quantization encoder; the normalized
Huber (δ=1) against the frozen z-scored graph targets (μ_g/σ_g from the graph; μ_e/σ_e from the
frozen baseline encoder on the same quadruples: 0.01613/0.03197). The model/sampling/codebook/SID
export/Sinkhorn unchanged (the tree diff: the ARM_NAME + the midpoint module + the trainer
integration). The pre-registered gradient balance: the encoder-only auxiliary gradient is capped at
10 % of the native encoder gradient (`aux_scale`≈1e-3 every epoch) and skipped when the native
gradient < 1e-12.

## C3 — the control (within-layer permutation)

Seed 42; the layer key = the degree quartile of M and A × the frequency quartile of M and A × the
closed-triangle bit × the A–M adjacency bit (1,024 layers; 116 permuted; 119 fixed points; the
mean |Δ target change| 0.756 σ). Per-layer target distributions preserved by construction; the two
trees differ only by ARM_NAME; the quadruples/loss/normalization/gradient path/schedule are
item-identical.

## C4 — pre-training gate

The tests: 12/12 mechanism (the hand-computed Δ known answers 0/−3/−1, the Huber 1.0, the cap and
fallback, the zero-coefficient no-op, the directional gradient decrease, the shape check), 6/6
mutation (every injected error caught by the named assertion), 5/5 data. The real-entry smoke passed
for both arms (`entry` PASS, `behaviour_graph` NOT_APPLICABLE; the smoke collisions 0.0387/0.0385).

## C5 — the runs (seed 42, four-card DDP, 1000 epochs)

| arm | run | checkpoint | full-run collision | aux fired | L1 hard ER | L3 gain (bits) | cond G3 | L1 pos / neg prefix |
|---|---|---|---|---|---|---|---|---|
| midpoint | `stage2_2a2013…` | `6e877c21…` | 0.0616 | every epoch | 42.46 | 1.4316 | 1.2913 | 0.2057 / 0.0214 |
| midpointP | `stage2_684221…` | `df7c0d46…` | 0.0547 | every epoch | 52.16 | 1.3251 | 1.1997 | 0.1800 / 0.0167 |

Both under the §89 collision gate (<0.40); the stage3_start reported the SID quality for both.

## C6 — post-training checks

`posttrain_342.py` (the 19,764 held-out quadruples; the frozen normalization):

| arm | MAE pre-quant | MAE post-quant | corr pre/post | P_L1 / N_L1L2 / C_full |
|---|---|---|---|---|
| baseline_beh | 1.0795 | 1.0753 | 0.0479 / 0.0552 | 0.1480 / 0.0532 / 0 |
| midpoint | 1.3913 | 1.3268 | 0.0481 / 0.0546 | 0.2057 / 0.0563 / 0 |
| midpointP | 1.3902 | 1.3355 | 0.0444 / 0.0475 | 0.1800 / 0.0557 / 0 |

The reload verified the checkpoint identity and the SID hashes; the auxiliary activation is proven by
the metrics (the aux loss/gradient every epoch); the zero-coefficient ablation is the passing
no-op test. **The held-out alignment does not separate the real and permuted targets** (the candidate
1.3913 vs the control 1.3902; the correlation 0.048 vs 0.044; both below the baseline's
scale-matched 1.0795). The L1 same-prefix retention of the train pairs is higher in the candidate
(0.2057 vs 0.1800, vs the baseline's 0.1480).

## C7 — Stage3 (frozen protocol, seed 42)

| arm | DDP generation / R@10 | reproducible single-GPU generation / R@10 | decode trace |
|---|---|---|---|
| midpoint | `16-04-13` / 0.097489 | `16-15-53` / **0.097651** | rank_mismatches 0 |
| midpointP | `16-19-34` / 0.097570 | `16-28-37` / **0.095794** | rank_mismatches 0 |

Both arms' DDP evaluations differ from the single-GPU re-evaluations (the bf16/batch-shape effect,
established in #341: 1,035/24,772 row mismatches on the first arm); the formal reproducible record is
the single-GPU test-only evaluation of the same checkpoints. R2: `genrec/134/` (midpoint) and
`genrec/135/` (midpointP), five pieces each.

## C8 — the formal verdict

**Primary (pre-registered): the paired test Recall@10, real vs permuted.** The candidate 0.097651 vs
the control 0.095794; the paired per-row Δ = **+0.001857**, net +46 hits (386 candidate-only vs 340
control-only); the user-block bootstrap 95 % CI **[−0.000363, +0.004038]** — the lower bound is not
above zero, so **the pre-registered criterion fails**. The mechanism is not confirmed.

**Vs the frozen native baseline (descriptive, no correction frozen):** 0.097651 vs 0.103585;
Δ −0.005934 [−0.008761, −0.002865] — significantly below the baseline.

**Stepwise (the decode traces):**

| stage | midpoint | midpointP |
|---|---|---|
| true L1 in beam | **0.7766** | 0.7083 |
| true L2 in beam | 0.1764 | 0.1796 |
| true L3 in beam | 0.1289 | 0.1297 |
| full SID in final | 0.1180 | 0.1168 |
| item Top-10 | 0.0977 | 0.0958 |
| first drop at step 1 / step 2 | 5,534 / 14,869 | 7,227 / 13,097 |

The candidate's advantage is concentrated at the **L1 retention** (+6.8 pp; the conditional L2 given
the L1 is lower: 0.2272 vs 0.2535), consistent with the SID-side L1 same-prefix retention
(0.2057 vs 0.1800). The final Top-10 difference is +46 net hits with the CI crossing zero.

## Conclusion

- The mechanism's **activation is verified** (the auxiliary fires every epoch under the 10 % cap; the
  zero-coefficient ablation is a no-op; the checkpoint/SID hashes are bound), but its **held-out
  target alignment does not separate the real and permuted targets** (MAE 1.3913 vs 1.3902; corr
  0.048 vs 0.044) and the formal paired recall criterion fails (the CI lower bound < 0).
- The **only reproducible structural effect** is the L1-beam retention (+6.8 pp) and the matching SID
  L1 same-prefix retention (+2.6 pp over the control, +5.8 pp over the baseline), which does not
  translate into a confirmed Top-10 gain.
- Knowledge increment: at this pipeline stage, the capped encoder geometry auxiliary (10 % of the
  native gradient) is too weak to move the final recall visibly; the real-vs-permuted contrast at
  this strength is within the run-to-run batch-shape variance (the DDP vs single-GPU difference on
  the control, −0.0018, is the same order as the paired effect, +0.0019). A stronger coefficient or a
  different supervision stage would be a new mechanism requiring a new issue; the geometry-alignment
  path is not confirmed here.
- Limitations: single seed, one cap value, 2018 only; the DDP/single-GPU evaluation difference
  bounds the resolution of any sub-0.002 recall comparison at this protocol.

## Closing checks (§6.4)

1. Production code implemented: the mechanism module + the trainer integration are real, run through
   the machine smoke and the full 1000-epoch runs. **Yes**
2. Tests executed: 12 + 6 + 5 passed; the smoke passed for both arms. **Yes**
3. Training completed: two Stage2 runs (1000 epochs, seed 42) with checkpoints/SIDs/logs. **Yes**
4. Infra boundary: FROZEN respected — only the two candidate trees + `results/research/issue342/`;
   no changes under `tools/`, `baseline/`, `assets/`, the Stage3 entry. **Yes**
5. Remaining executable tasks: none within the issue scope. **No**
