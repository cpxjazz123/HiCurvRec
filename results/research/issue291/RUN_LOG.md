# Issue #291 — RUN_LOG

## Freeze (2026-11-29)

* issue: #291 `Stage2: weight native positive-pair loss by conditional sectional curvature`
* issue body: `results/research/issue291/ISSUE_BODY.md`, sha256
  `581f3b514a7115a0ac231e19425b218a64af7ec075829969acc14545154fc6a5` (1,197 chars)
* captured at: 2026-11-29, from `gh issue view 291 --json body`

### INFRA_MODE

`FROZEN`. The issue text contains no authorization to create or repair public Infra
(no "允许新建/修复 Infra" sentence); the only infra it references is *reuse* of the #290
verified entry and the #277 frozen evaluator.

### Does this issue need training?

**Yes.** The acceptance metrics P/N/C come from the SID of freshly trained weights
(candidate and paired control); they cannot be recomputed from existing artifacts.

### Frozen acceptance list (transcribed verbatim from the issue, then made机械可判)

| id | requirement (verbatim) | Zh判据 | data | 口径 |
|---|---|---|---|---|
| C1 | 实验前定位真实训练代码,检查配置、形状、回退、梯度和 Encoder 实际更新 | code path + config/shape/fallback/gradient/encoder evidence file | candidate tree + `train_rqvae.py` | `results/research/issue291/C1_readout.json` |
| C2 | 全权重为 1 时,在固定 batch 上验证前向与梯度恢复原机制 | bitwise max-abs diff = 0 for forward loss and every parameter gradient | fixed batch (seed 42) from the 2023 loader | `C2_identity.json` |
| C3 | 定向交换权重时,验证梯度响应且样本与负项保持一致 | swapped-weight gradient ≠ unit-weight gradient; the pair pool/negatives byte-identical | same fixed batch | `C3_intervention.json` |
| C4 | 实验后重载保存的 checkpoint,核验全量权重分布、覆盖与退化情况 | weight distribution stats, coverage (has-curvature share), fallback share recorded | final checkpoint + positive-pair table | `C4_weights.json` |
| C5 | 复测定向干预和单位权重消融 | the C2/C3 checks re-run on the final checkpoint's code + the unit-weight ablation arm | final checkpoint | `C5_recheck.json` |
| C6 | 由同一最终 checkpoint 导出 SID 并核验 hash | SID exported by the checkpoint-bound exporter; sha256 recorded | final checkpoint | `C6_sid.json` |
| C7 | 用 #277 冻结评估器和相同验证总体,预注册以 L1 正样本共享率 P 为主指标,报告相对配对对照的 P/N/C 差值和配对 anchor 置信区间 | P/N/C with `tools/issue252/layer_metrics.py` (sha `b739ed1e…`) on valid.parquet sha `48a291d1…` (57,439 rows); paired anchor bootstrap CI | candidate SID vs control SID | `EVAL_291.json` |
| C8 | P 提升的 95% 区间下界大于零 | bootstrap 95% lower bound of ΔP > 0 | as C7 | `EVAL_291.json` |
| C9 | N 和 C 点估计均不高于配对对照 | ΔN <= 0 and ΔC <= 0 | as C7 | `EVAL_291.json` |
| C10 | 沿用 #290 的历史联合门槛判定研究目标是否达成:P > 0.13294103309598007,N < 0.008601498927791409,C < 0.0712978403221215 | same SID absolute values | as C7 | `EVAL_291.json` |
| C11 | results/research/issue<编号>/ 保存代码版本、配置、checkpoint 和 SID 身份、指标及干预证据;分别给出实现、激活和下游效果结论 | files exist and are hashed | repo | `RUN_LOG.md`/`VERDICT.md` |
| C12 | 完成可比评估并提交证据后,可按结果结案;未完成或不可比时保留开放 | all above PASS or a documented non-comparable state | repo + issue | closing comment |

### Frozen data and instrument identities

* 2023 dataset: `results/stage0_build_parquet/{train,valid,items}.parquet` +
  `stage1_GeneEmbedding/output/sentence_t5.npy`; train rows 396,958; eval rows 57,439;
  catalogue 24,587; `valid.parquet` sha256 prefix `48a291d1…` (the #277 frozen population).
* evaluator: `tools/issue252/layer_metrics.py`, sha256 `b739ed1e8b7a3c745dec8d5de06c369464f6b8fb3c65a0eb52a221d33b688816`.
* positives: `(seen_history[-1], target)` from train.parquet — 339,519 pairs, 323,633 distinct
  directed, 0 self-pairs (#290 `VERIFY_ORIGINAL.json` census reproduced 2026-11-29).
* pair curvature: `results/research/issue290/pair_kappa.npz` (134,633 undirected pairs, mean
  curvature over common centres, from `assets/shards/*` valid & bc_dist_sq == 1).
  Coverage of the positive pair set: **156,835 / 339,519 = 46.19 %** (distinct: 142,073/323,633 = 43.90 %).
* direction evidence (training-internal held-out study, reused): `#290 CURVATURE_STUDY.json`
  temporal isolation, AUC **0.6921** 95 % CI [0.6766, 0.7049], both directed patterns HIGHER —
  the ordering direction is fixed to HIGHER curvature.
* frozen r48k2 identity (historical reference, not the paired control):
  SID sha `15011afd…`, P 0.13294103309598007 / N 0.008601498927791409 / C 0.0712978403221215,
  recall@10 0.06476435871098034 (`IDENTITY_290.json`).

### Paired control and candidate

* Base recipe: the archived `TIGER_r48c10_rq` tree (the r48k2 lineage: 2023 data, curvature
  Poincaré distance GEOMETRY_OFF=False, EPOCHS=3000, per-rank batch 16384 → single-card 4096
  with the four-rank accumulated gradient, one pair batch per epoch, pair pool 2048, warmup 50).
* **Control**: copy with `ARM_NAME=TIGER_k291_ctl_rq`, all positive weights identically 1.
* **Candidate**: copy with `ARM_NAME=TIGER_k291_wt_rq`, the same transcription plus the
  curvature weight multiplication on the positive terms of `behavior_contrastive_loss`.
* Both run on this host, same topology (single GPU), seed 42, same data order, same budget;
  one formal run each (no seeds, no tuning).

### Mechanism modification scope (for the dependency-closure analysis)

* candidate tree: `train_rqvae.py` (`behavior_contrastive_loss` weight argument + loader of
  the per-pair weight table), no other file；
* offline artifacts: `results/research/issue291/{build_weights.py,weights_291.npz,WEIGHTS_291.json}`;
* mechanism tests: `results/research/issue291/tests/` (reference, known answers, mutations,
  module check, identity, intervention).

### Reproduction commands

```
python3.9 results/research/issue291/build_weights.py
python3.9 results/research/issue291/tests/test_*.py
# then stage2_start on the control tree, then on the candidate tree
python3.9 results/research/issue291/eval291.py
```

## Instrument sanity (C7 pre-check)

The frozen r48k2 SID (`results/stage2_RQ-VAE/TIGER_r48k2_rq/item_sids.json`, sha `15011afd…`) reproduces
exactly P 0.13294103309598007 / N 0.008601498927791409 / C 0.0712978403221215 with
`tools/issue252/layer_metrics.py` on the frozen valid population — the evaluator and the population are
the same instruments #290 recorded.

## Owner directive 2026-11-29: run on the 2018 dataset, 1000 epochs

* The 2023/3000-epoch control (dispatch `stage2_428610503e90491fb92f12ba5be0867d`) was stopped at
  epoch ~1530 on the owner's instruction.
* The 2018 direction study (BFS estimator): AUC 0.6962, CI [0.6828, 0.7093], HIGHER
  (`STUDY_2018_BFS.json`); the per-item kappa proxy gives 0.4964 [0.4800, 0.5117] — no signal
  (`STUDY_2018.json`). The weights use the BFS estimator.
* weights_2018.npz: 115,364 pairs, 73,447 defined (63.7 %), 35 cells, w ∈ [0.75, 1.25].
* Candidate `TIGER_2018_kwt_rq` from `baseline/TIGER_2018_beh_rq`; 1000 epochs; SID sha
  `1b38dd9bd2a79139…`; collision 0.0430 (control 0.0464).
* Paired evaluation (2018 population, 24,772 rows, catalogue 9,922): control P 0.153439 / N 0.007450 /
  C 0.046362; candidate P 0.144639 / N 0.006436 / C 0.043036. ΔP = −0.008800
  CI [−0.011828, −0.005852]; ΔN = −0.001014; ΔC = −0.003326. C8 FAIL, C9 PASS, C10 N/A.
* Verdict: the curvature reweighting trades L1 positive sharing (P down) for a sharper negative /
  collision partition (N, C down); the mechanism is not supported on the 2018 contract.

## Reference tests extended to both weight tables

`tests/test_weights_reference.py` now verifies, for `weights_291.npz` (2023, #290 pair curvature)
and `weights_2018.npz` (2018, the BFS curvature stored in the npz): common-neighbour counts by set
intersection, the per-cell percentile formula (finite members only), coverage/range, and the
monotone HIGHER direction with exact ties allowed. 4/4 PASS.
