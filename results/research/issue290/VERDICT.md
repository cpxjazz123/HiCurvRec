# Issue #290 — VERDICT (blocked round)

## What is done and verified (before the block)

| item | evidence | verdict |
|---|---|---|
| C1 the real r48k2 restored and identified | `IDENTITY_290.json`: R2 upload ≡ git tree `c268db1f3^` (`train_rqvae.py` d703b0c6…); SID `15011afdc…`; ckpt `a05b9223…`; recall@10 0.06476435871098034; #276 entry 115 | PASS |
| the §2 curvature study (pre-registered, temporal isolation, matched cells) | `CURVATURE_STUDY.json`: AUC 0.6921, 95 % CI [0.6766, 0.7049], both patterns HIGHER | PASS |
| the original sampling/loss/routing verified on real data | `VERIFY_ORIGINAL.json`: 339,519 pairs; the in-batch contrastive; encoder grad 0.5061, codebooks None; one-step encoder delta 0.5509 (w=0.20) vs 0.5024 | PASS |
| the R01 candidate (10 % positive replacement) + its contract tests | `stage2_RQ-VAE/TIGER_r48c10_rq/`: the ratio-0 stream bit-identical, legality/determinism/fallback/manifest tests + the original r48k2 suites | PASS |
| the real-frame sampling manifest (0/10/25/50/75/100 %) | `SAMPLING_MANIFEST.json`: the cell-matched replacement covers 42.2 % of the selected pairs; fallback 57.8 %; 9 cells; 3,579→8,872 candidates | PASS |
| the smoke (the real-entry admission) | one epoch + export, collision 0.045349, digest `3d7120b3…` | PASS |
| the floor's effect on the frozen reference | `FLOORED_REFERENCE.json`: P 0.1329933→0.1324536, N 0.00860266→0.00853370, C 0.07133851→0.07064709 (239 moved items) | MEASURED |

## The block (§6.1A, Issue stays OPEN)

The formal 3000-epoch Stage2 cannot start: the public launcher's admission
(`tools/research/stage2/launcher.py::prepare_floor`, mandatory since **2026-11-19**) requires the
assignment floor inside the frozen source, and the historical r48k2 quantiser (**2026-11-11**) cannot
carry it — `patch_tree.apply_floor` fails with `UnknownTree: model/layers.py: anchor appears 0 times,
expected 1: from distances import build_distance`. The issue forbids changing the assignment
(C2/C4: "保持原始r48k2架构…原有Loss形式、梯度路径…不变" and "仅改变选样策略或替换比例"), and
`INFRA_MODE=FROZEN` forbids changing the launcher/patch_tree. Both legal interfaces
(`stage2_start`, `launcher.prepare_floor` frozen+live, `patch_tree.apply_floor`) were tried; the
failure is reproducible (`INFRA_FAULTS.md`).

**The measured consequence**: with the floor (the only admissible regime), the frozen checkpoint's own
export already clears N (0.00853370 < 0.00860150) and C (0.07064709 < 0.07129784) but lands at
P 0.13245356 — **0.00049 below** the historical P threshold. The acceptance therefore reduces to P
alone, with the floor's P cost fixed.

**Minimal relaxations (owner decision)**
* **A** — an Infra Issue extends `patch_tree` to the r48k2-era quantiser; every candidate then carries
  the floor; the comparison base is the measured floored re-export (`FLOORED_REFERENCE.json`), and the
  acceptance still requires the *historical* P > 0.13294103309598007, N < 0.008601498927791409,
  C < 0.0712978403221215 on the candidate's own SID.
* **B** — the owner authorizes the research tree to carry the framework-equivalent floor guard
  (implemented from `tools/research/stage2/anticollapse/floor.py`); the same comparison base applies.
* **C** — the owner re-scopes the issue's starting point to the current (already floored) baseline
  lineage, where `stage2_start` passes the admission without any deviation.

## The four closing questions (§6.4)

1. All production code implemented? The mechanism code is real (the sampler, tests, evidence) — but the
   **formal training did not run**: NO.
2. All necessary tests executed? Yes (the unit/contract tests); the formal admission smoke passed.
3. All prescribed training completed? **No** — blocked by F1.
4. Infra boundary respected? Yes — `FROZEN`: no public component was modified; `tools/`, `assets/`,
   the launcher, the evaluator are untouched; only research trees/evidence were written.
5. Remaining executable tasks? The formal rounds require the owner's relaxation (A/B/C); no legal
   in-scope next step exists under FROZEN.
