# Issue #289 — RUN_LOG (frozen 2026-11-29, before R01)

* Issue: #289 `Stage2-only: curvature-guided pair ranking with mandatory Encoder updates and minimum 10 evidence-driven iterations`
* Body sha256: `bedf3acca645662e36c4ed17a93683b90dcefd69d09af62ff8dd1891032e412e`
* Predecessors: #274 (R2/R3 arms), #277 (the evaluator), #287 (7 rounds), #288 (4 completed rounds)

## INFRA_MODE = FROZEN

The issue body states verbatim: "保持单Agent、**INFRA_MODE=FROZEN**、无新公共infra、无新训练基线/多种子、复用冻结TIGER、Stage2-only。"
No clause authorizes building or repairing public infrastructure → FROZEN.

## Does this issue require training? YES

The acceptance metrics (the exported SID's P/N/C) require new checkpoint weights; the issue demands
"至少完成10轮**本Issue新增**有效3000-epoch Stage2候选" with each round's checkpoint-bound evaluation.

## The frozen acceptance checklist

| id | the issue's criterion (verbatim, abridged) | threshold / artifact |
|---|---|---|
| C1 | "每一轮正式候选的曲率选样距离排序 Loss 必须直接、有效地更新 Encoder 的可训练参数，而不是只通过原始重建损失更新 Encoder，或只更新码本" | the Encoder's behavioural gradient non-negligible at the measured scale; no detach/freeze |
| C2 | "以#287 R1为起点…主要改变行为梯度到Encoder的路由。先审查#287 R3的STE实现与失败证据，并提出有可证伪区别的改动" | the R3 audit + a falsifiable routing difference |
| C3 | the gradient measurement: "同一样本、同一参数状态…原始RQ-VAE loss、未加权排序loss及加权排序loss对Encoder和三层码本的梯度范数、余弦、比例；检查实际optimizer参数组、裁剪前后范数和实际参数更新…开启/关闭行为项" | recorded norms/cosines/ratios + the on/off short-step comparison |
| C4 | "验证行为梯度更新后真实z变化、L1硬选码变化、其正负对归属变化及是否发生重建/量化退化；检查梯度冲突、同码字导致零距离梯度、分配边界跨越、梯度爆炸/坍缩。用真实batch和正负翻转、detach/遗漏Encoder的变异测试证实路由有效" | the routing tests (the real batch + the mutations) |
| C5 | "正式训练记录多个阶段（开始/中期/末期）实际行为梯度和参数更新证据…量化Encoder相对码本的运动、桶内行为纯度、L1正负分配、L2/L3细化与重建变化" | the multi-stage gradient records |
| C6 | P > 0.08097285816257246, N < 0.008752316503966327, C < 0.1511367795989751 on one checkpoint-bound SID | the frozen #277 evaluator on the 57,439 validation rows |
| C7 | "至少完成10轮本Issue新增有效3000-epoch Stage2候选…每轮必须满足Encoder有效更新前置要求、提出有证据的主要改动、完成训练及checkpoint-bound统一评估" | ≥10 new rounds unless all pass earlier |
| C8 | "不能降低阈值或凭有限失败宣称不可行" | no threshold changes; no infeasibility claims from finite tests |
| C9 | the inherited #288 protocol: single agent, FROZEN, the curvature only for sampling, the distance ranking the only new supervision, 768-dim input, the 32-dim bottleneck, the three-level 256-code SID protocol, no Stage3 | the frozen protocol |
| C10 | the per-round deliverables: DIAGNOSIS/HYPOTHESES/CONTRACT, the sample/asset manifest, the code+tests, the persistent commands/exit codes/logs, the real gradient/parameter-update evidence, the checkpoint/SID/export identity, the metrics + the PASS table, the frozen #277 predictions (diagnostic), the performance, the VERDICT, the infra zero drift, the commit+push | the evidence files |
| C11 | each round: the commit, the threshold judgment, the failure-cause analysis (the bucket occupancy / the in-bucket purity / the anchor distribution / the L2-L3 collisions), the next-round intervention with the expected P/N/C, and continue immediately | the per-round records |

## Frozen thresholds (re-verified in #287 to the last digit)

R2 `9f6bf673…` P=0.0783613920855168, N=0.008752316503966327, C=0.1511367795989751;
R3 `9d9f3d68…` P=0.08097285816257246, N=0.00901661164455637, C=0.1543498596819457.
The gates: **P > 0.08097285816257246, N < 0.008752316503966327, C < 0.1511367795989751**.

## This round's (R01) scope

Mechanism files only: a new Stage2 candidate tree from the frozen baseline lineage (#287 R1's form,
reused), plus its mechanism tests.  No public infra, no asset rebuild, no TIGER retraining, no Stage3.

## R01 plan (the audit-driven routing change)

The #287 R3 STE audit (the metrics replay): the R3's single λ bound the *L1 codebook* (its
reconstruction gradient 9.72e-06 is the smallest), so the Encoder's weighted behavioural gradient was
λ·0.02679 = 5.43e-08 against its own reconstruction gradient 2.93e-04 — **0.0185 % of the Encoder's
reconstruction gradient, 108× below the intended 2 % budget**: the Encoder was behaviourally starved.
R01 keeps the #287 R1 form (the #274 curvature index, the L1 hard forward, the protocol, the
distance-ranking hinge) and changes the routing to **per-module scaled straight-through**:
`q = stopgrad(c1) + βc·(c1 − stopgrad(c1)) + βe·(z − stopgrad(z))` — the forward is the real hard `c1`,
the codebook receives `βc` and the Encoder `βe`, each calibrated at the training start to 2 % of its
**own** reconstruction gradient (the falsifiable difference from R3: the Encoder at ~2 %, not 0.0185 %).

## R01 dispatch (2026-11-29)

* dispatch_id `stage2_604793caed234224b0a3be9bc1a534a8`, worker PID 1848396, single-GPU mode (A100-40G,
  the §19d0b single-card branch keeps the global batch 4096).
* source hash / the tree snapshot are captured by the launcher's contract; the result directory is
  `results/stage2_RQ-VAE/TIGER_l1_encb_rq/`.
* Test evidence before dispatch: 24 passed (the known answers + the pair rank + the L1 supervision +
  the new encoder routing), the mutation harness M1–M11 all caught by assertions (`MUTATIONS.json`).
* Smoke (the real-entry gate): **PASS** — one epoch + export, levels 256/256/256, collision 0.055802;
  behavior_graph NOT_APPLICABLE; source_digest `7b6e3eecf07d29ec8fda8550091ecdec3dc020162042828cd9353f4e4417fe51`.
  The full 3000-epoch run then started in the run contract snapshot:
  `results/stage2_RQ-VAE/_runs/stage2_604793caed234224b0a3be9bc1a534a8/TIGER_l1_encb_rq/{src,result}`,
  launcher PID 1865324.

## R01 result (frozen #277 evaluation, 57,439 effective rows)

| metric | R01 | threshold | verdict | round 1 (#287) | R2 (#287) |
|---|---|---|---|---|---|
| P | 0.07804801615627013 | > 0.08097285816257246 | **FAIL** | 0.083532 | 0.078361 |
| N | 0.008745179160027223 | < 0.008752316503966327 | **PASS** | 0.009392 | 0.0087523 |
| C | 0.15853906535974294 | < 0.1511367795989751 | **FAIL** | 0.150933 | 0.151137 |

* R01 is the **first candidate below the N ceiling** (0.0087452 vs 0.0087523; the #287 report's
  "N never below 0.009308" is superseded) — the per-module encoder path supplies the N mechanism.
* Diagnostics: `hard_er` 8.9247 (P/N enrichment, the family's best), L2 prefixes 7816, L3 triples 20689,
  refinement gain 2.086 bits, prefix entropy 7.164/12.093/14.179, occupancy 256/256/256,
  positive hit rates 0.078048/0.008235/0.002054, negative 0.008745/0.000347/0.0000251.
* The cost: P −0.0055 and C +0.0076 against the #287 round 1 (the encoder's 2 % path re-partitions the
  L1 codes). The R01 evidence: the encoder budget drives N down monotonically (0.009392 → 0.008745)
  while C rises (0.150933 → 0.158539). Verdict: FAIL (2 of 3 axes), continue with R02.

## R02 dispatch (2026-11-29)

* dispatch_id `stage2_8695c75d94bd4c608922e0d9ddd64096`, worker PID 2056432, single-GPU A100-40G.
* Tree `TIGER_l1_encb10_rq` (R01's exact copy; the single main change = `PAIR_BUDGET_CODEBOOK 0.02 → 0.10`,
  `PAIR_BUDGET_ENCODER = 0.02` unchanged). Tests before dispatch: 27 passed.
* Contract: `results/research/issue289/CONTRACT_R02.md`.

## R02 result (frozen #277 evaluation)

| metric | R02 (`encb10`) | threshold | verdict | R01 (`encb`) | Δ vs R01 |
|---|---|---|---|---|---|
| P | 0.07926670032556277 | > 0.08097285816257246 | FAIL | 0.078048 | +0.00122 |
| N | 0.0088506379235221 | < 0.008752316503966327 | FAIL | 0.008745 | +0.000105 |
| C | 0.15260096799121492 | < 0.1511367795989751 | FAIL | 0.158539 | **−0.00594** |

* The codebook budget ×5 moved the export exactly along the predicted direction: C −0.00594 (the
  export collision 0.158539 → 0.152601, 40 distinct L3 triples short of the ceiling), P +0.00122,
  N +0.000105 (crossing back above the N ceiling). Hard ER 8.956 (the family's best), the L2 distinct
  prefixes 7816 → 7941, the L3 triples 20689 → 20835.
* Verdict: FAIL (0 of 3 axes; each within 1.1–2.2 % of its ceiling). The measurements bracket the
  target from both sides: R01 holds N (0.008745), R02 holds the better P and, nearly, C.

## R03 contract (the two-level supervision)

* Tree `stage2_RQ-VAE/TIGER_l1_enc_l1l2_rq/` (R02's tree with the pair term extended; R02 archived).
* **The single main change: the same hinge also supervises the L2 codewords** (`PAIR_BUDGET_CODEBOOK_L2
  = 0.10`, the same derivable 10 % rule at the second level; the L1 10 % and the encoder 2 % unchanged).
  Evidence: the C is the L3-triple collision; the L2 codewords' geometry carries no behavioural signal
  in R01/R02, and R02's C gain came from the L1 codebook's stronger geometry alone.
* The forward values stay the real hard codewords at both levels; the STE routes each level's budget
  to its own codebook and the encoder; the calibration measures all three modules on the real batches.

## R03 dispatch (2026-11-29)

* dispatch_id `stage2_26543c002a0b4037b673e19469b3513f`, worker PID 2240307, single-GPU A100-40G.
* Tree `TIGER_l1_enc_l1l2_rq`; 27 tests pass before dispatch; contract `CONTRACT_R03.md`.

## R03 result (refuted) and R04 contract

**R03 (the L1+L2 hinge)**: P 0.0781698845731994, N 0.009137138249314135, C 0.15235693659250826.
Against R02: C −0.00024 (no meaningful sharpening), P −0.0011, N +0.00029, hard ER 8.555 (the
worst of the three). The hypothesis "the unsupervised L2 geometry carries the L3 collision" is
**refuted**: the deeper-level supervision only coarsened the L1's behavioural purity.

**R04 contract** (`TIGER_l1_enc_bw_rq`, from R02's tree):
* The single main change: the hinge is **group-weighted by the L1 bucket population of its negative
  pair** — `w_g = mean(bucket_size(neg_d), bucket_size(neg_e))`, the loss `sum(w*hinge)/sum(w)`.
  Evidence: the validation N counts exactly the anchor bucket's random co-sharing, and R02's remaining
  gap is dominated by the crowding of the negative pairs' buckets; the #287 round 7 measured the same
  mechanism at N −5.3 % / C −3.2 % (at a P cost).
* The weights track the partition they target: recomputed from the current L1 codes every
  `BUCKET_REFRESH_EPOCHS = 100` epochs (a constant, not a tuned schedule).
* Everything else is R02's frozen configuration (the codebook 10 %, the encoder 2 %, the index,
  margin, ramp, groups, protocol, seed, 3000 epochs).

## R04 dispatch (2026-11-29)

* dispatch_id `stage2_7a54ae4af39547c6b4adcc72d043a410`, worker PID 2434959, single-GPU A100-40G.
* Tree `TIGER_l1_enc_bw_rq`; 23 tests + the 12-mutation harness pass before dispatch.

## R04 result — the first 2-of-3 axes and the first ER above the requirement

| metric | R04 (`bw`) | threshold | verdict | R02 (`encb10`) | Δ |
|---|---|---|---|---|---|
| P | 0.07696861017775379 | > 0.08097285816257246 | FAIL | 0.079267 | −0.0023 |
| N | 0.008248086155311729 | < 0.008752316503966327 | **PASS** (5.8 % margin) | 0.008851 | −0.00060 |
| C | 0.14885915321104648 | < 0.1511367795989751 | **PASS** (1.5 % margin) | 0.152601 | −0.00374 |

* Hard ER **9.332** — the first candidate in the whole #287/#288/#289 family above the ER the three
  thresholds jointly imply (P/N > 9.25). The bucket-population weighting moved N and C **across**
  their ceilings (the #287 round 7's direction at a much larger magnitude on this host/config);
  the L3 triples 20927 (the ceiling 20873).
* The blocker is now P alone: +4.9 % short while N/C hold 5.8 %/1.5 % margins.

## R05 contract — the same-anchor pair construction on R04's base

* Tree `stage2_RQ-VAE/TIGER_l1_enc_sa_rq/` (R04's tree + the frozen same-anchor index; R04 archived).
* **The single main change: the pair construction.** `results/research/issue287/pairs_same_anchor.npz`
  (40,835 frozen groups of anchor/pos/neg; the positive = a direct training-graph neighbour, the
  negative = a distance-two co-neighbour) replaces the #274 curvature index; the anchor is both the
  positive and the negative pair's first element, so the same hinge evaluates the **anchor-based
  contrast** `d(q_a,q_pos) < d(q_a,q_neg)` with the index's frozen L1-scale margin
  (0.00643804669380188, the #287 round 2's frozen value).
* Preserved: the per-module scaled STE (codebook 10 %, encoder 2 %), the bucket-population weight
  (now the anchor's population, the round-7 rule), the ramp, groups, protocol, seed, 3000 epochs.
* Rationale: the P axis is the only blocker after R04, and the same-anchor contrast is the family's
  strongest measured P form (the #287 round 2: P 0.085064 vs round 1's 0.083532 at the same config).

## R05 dispatch (2026-11-29)

* dispatch_id `stage2_71ce5080a56e4859a97224fed669bc3d`, worker PID 2615465, single-GPU A100-40G.
* Tree `TIGER_l1_enc_sa_rq`; 30 tests pass before dispatch; contract `CONTRACT_R05.md`.

## R05 stopped (user request) and the task closed

* The user asked to end the task while R05 was training (epoch ~1700/3000). `stage2_stop` terminated
  the run (`stopped_at` 1795876889.8841827, PIDs 2623091/2623893/2623915); its smoke had passed
  (collision 0.056371, digest 3812109815a7aea17ac2461310b63fd2ddfd13b7c720f112b3914476a7425457).
  R05 has **no export and no evaluation** and is not counted as a round.
* The task's final state is `STATUS.json`: 4 complete #289 candidates, R04 the first 2-of-3 (N, C)
  with hard ER 9.332; P is the sole failing axis. The issue's ≥10-round clause is not met; the issue
  is left OPEN with this evidence.
