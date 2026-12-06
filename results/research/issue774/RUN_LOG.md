# Issue #774 — graphffl directed K_geo full run (Stage2/3/4)

## Issue identity
- Issue: #774 — 【图结构监督迭代】授权 K_geo 有向扩展（5/5）graphffl 完整运行 Stage2/3/4
- Body sha256: `cd857a57c70f218142e55bf24e9d8b6a5c13b4c1961a03404447858c81bd13bd`
- Saved at `results/research/issue774/ISSUE_BODY.md`
- Start HEAD: `102c45fb7a13cb7cf3749996f5f44c2877c4bada`

## INFRA_MODE
**FROZEN.** The issue authorizes running Stage2/3/4 for one locked candidate; it contains no
sentence that authorizes creating or repairing public Infra. `tools/iteration/`,
`tools/research/stage2/`, `tools/research/verification/`, `assets/`, the Stage3 trainer and
`CLAUDE.md` are read-only for this issue. The frozen TIGER baselines are not retrained.

## Training decision (issue text → action)
The acceptance metrics (`test_R@10` hits over 24,772 test rows) cannot be computed from any
existing Stage3 generation for this arm, so Stage2 (already complete, see below), Stage3 and
Stage4 are required. No new mechanism is designed or tuned; the implementation is locked at
`c61390c0de`.

## Acceptance checklist (verbatim from the issue, with judgement fields)

| id | issue requirement (verbatim) | threshold / judgement | data | 口径 / output |
|---|---|---|---|---|
| C1 | 锁定代码版本核验：基于 `c61390c0de` 运行，核心核逻辑与 `model/*.py` 零改动；登记冻结目标 `e2db5b28…` | model files byte-identical to `c61390c0de`; core kernel (`geokernel_ffl.py`, `curvdiff_ffl.py`, `graphcoord.py`, `graphffl.py`) byte-identical; target sha256 `e2db5b2807cecc35ee3d6fe13445e976d5880666317a04d268e1c661768e4cbd` | `stage2_RQ-VAE/TIGER_2018_graphffl_geokernel_rq`, `results/research/issue773/graphffl_geokernel_coords.npz` | `sha256sum` + `git diff c61390c0de`; recorded in `C1_LOCKED_VERSION.json` |
| C2 | Stage2（4 卡 DDP，1000 epochs，seed=42）；登记 SID SHA-256、三层碰撞率、逐层占用、P/N/C、`l1_hard_er`（非 `null`）及核权重分布审计 | `world_size=4`, per-rank 1024, accum 1, global 4096, 1000 epochs, seed 42, KMeans `random_state=42`; `l1_hard_er != null`; collision recorded | 2018 train/valid; run `stage2_3e15705f89f74534b43ca5f4e30f0794` | `completion_receipt.json` + `training_metrics.jsonl`; metrics in `stage2_metrics.json` and canonical `results/stage2_RQ-VAE/<arm>/stage2_metrics/<sid_sha>.json` |
| C3 | SID 准入：既有闸门给出 `allow = true` 与全部精确数值（`collision_rate < 0.4` 等全绿） | `allow == true`, hard collision `< 0.4`, quant/rank measured | SID `d2e901be…` | `python3 tools/research/stage2/sid_quality.py <sid>`; output `C3_SID_QUALITY.json` |
| C4 | Stage3（洁净 MCP 4 卡 DDP，per-rank=1024，global=4096，T5 150 epochs，beam=20）；同一次运行逐步 beam，禁止 replay；`test_final.json` 含 `archive_binding` / `archive_binding_sha256` / `stage3_checkpoint_sha256`；同轮 `predictions/`、`decode_trace.npz`、`decode_trace_manifest.json`、`decode_trace_table.csv`、`meta.json`（`rank_mismatches = 0`） | `stage3_world_size=4`, `stage3_input_config.batch_size=1024`, 150 epochs, seed 42, beam 20; trace `rank_mismatches=0` | SID + Stage2 checkpoint | `stage3_start` via MCP; generation directory under `results/stage3_T5Train/<arm>/logs/Amazon_2018_Instruments/` |
| C5 | Stage4：`verdict=PASS`、`archive_ready=true`、`issues=[]`，完成 R2 归档 | exact three values; R2 six-entry upload | Stage3 generation | `stage4_audit` MCP + `results/research/issue139/upload_stage3.py <arm>` |
| C6 | 对照报告：Recall@10、配对差与行级互换、L1/L2/L3/full-SID 首失、条件 `L2\|L1` / `L3\|L2`、`er`、逐层零命中占比；`baseline_ref(ffl) = 2,279.00` 必须严格高于；通过后给五模体统一总览与下一步建议 | hits `> 2279` (strict); also compare #683 2,321, base_rq 2,093, R2 163 2,550, R2 123 2,566 | same 24,772 test rows | `tools/iteration/analysis.py` + `replay.py`; `STAGE3_ANALYSIS.json` + `REPORT.md` |

## Mechanism modification scope for this issue
No mechanism change. The Stage2 run already existed and is bound to source digest
`7c0d7ee3…` of the locked tree.

One archive-declaration repair is required and does **not** touch the mechanism: the tree's
`target_identity.json` used the legacy keys `target_path`/`target_sha256`, while
`tools/stage4/target_identity.py::declared_target` (used by Stage4 and R2 upload) requires
`path`/`sha256`. It also carried stale `weights` (a pre-final normalisation). The file is not
read by training (`train_rqvae.py` reads `results/research/issue773/graphffl_geokernel_identity.json`),
not part of the kernel and not under `model/`. The repair adds the two canonical keys and
replaces `weights` with the kernel's actual `c/Σ|c|`; core kernel and `model/*.py` stay
byte-identical to `c61390c0de`. The executed run snapshot keeps the original file, so the run
identity is unchanged.

## Evidence index
- `CONTRACT.md` — frozen mechanism + acceptance contract
- `DIAGNOSIS.md`, `HYPOTHESES.json` — root-cause inheritance (no new mechanism)
- `infra_snapshot_start.json` / `infra_snapshot_end.json` — public component hashes
- `C1_LOCKED_VERSION.json`, `C3_SID_QUALITY.json`, `stage2_metrics.json`
- `STAGE3_ANALYSIS.json`, `REPORT.md`, `VERDICT.md`
