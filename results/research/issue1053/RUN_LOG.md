# Issue #1053 run log

**Issue:** #1053 — 【图结构监督迭代】v23 根因诊断 + 安全退化门设计（禁训）
**Title hash:** body sha256 `09a079a2a0f229778bdf5b468659713bb5fcd15e11a6b63e363f966abd9a9731`
**Started:** 2026-12-11T03:30Z · **HEAD:** `d0931bf73`
**INFRA_MODE:** `FROZEN`

## INFRA_MODE justification

The issue body says: "只读归档证据；**不得运行 Stage2/SID/Stage3/Stage4，不得训练**."
It contains no authorization to create or repair public infrastructure. Therefore
`FROZEN`: only read-only analysis, issue-local scripts, tests and evidence were
added. No file under `tools/`, `tools/research/`, `assets/`, `stage2_RQ-VAE/`,
`stage3_T5Train/`, `CLAUDE.md` or the skill was modified.

## Training decision

**No training.** The issue's acceptance criterion 5 forbids Stage2/SID/Stage3/
Stage4/training. All numbers were recomputed from archived targets, SIDs, traces
and run-source snapshots. No benchmark or performance run was needed because no
compute path was changed.

## Acceptance checklist

| id | issue requirement | evidence |
|---|---|---|
| C1 | Diagnosis covers 5 motifs with complete numbers and at least one distinguishable signal (or explicitly "none"). | `V23_HARM_DIAGNOSIS.md` / `.json`; signal table in §D; condition number separates the observed labels but is explicitly not validated. |
| C2 | Safe gate design has pre-registered thresholds and an OFF/ON table; OFF is bitwise Euclidean. | `SAFE_FALLBACK_DESIGN.md` §2–§3; `gate.py`; `tests/test_gate.py::test_off_target_bitwise_all_five`. |
| C3 | No motif names / per-motif switches; no test-hit tuning. | `gate.py` contains no motif name; `test_no_motif_names_in_gate_source`; thresholds documented in `CONTRACT.md` §4. |
| C4 | Read-only scripts/unit tests pass; `model/*.py` 20/20; target unchanged. | `pytest_gate.log` (13 passed); `model_zero_diff.json` (20/20); target hashes below unchanged. |
| C5 | No Stage2/SID/Stage3/Stage4/training. | No such command was run; this log and `PROGRESS.json` record the boundary. |
| C6 | Evidence under `results/research/issue1053/`; close awaiting white-box review. | This directory; closing comment. |

## Commands executed

| command | result |
|---|---|
| `python3 results/research/issue1053/diagnose_v23_harm.py` | wrote `V23_HARM_DIAGNOSIS.json`; exit 0 (`diagnose.log`) |
| `/home/wlia0047/ar57_scratch/wenyu/genrec_env_v2/bin/python3.9 results/research/issue1053/build_codebooks.py` | wrote the derived `codebooks.npz`; exit 0 (`build_codebooks.log`) |
| `python3 -m pytest results/research/issue1053/tests/test_gate.py -q` | **13 passed**; `pytest_gate.log` |
| model comparison script | **20/20** byte-identical; `model_zero_diff.json` |

No Stage2/SID/Stage3/Stage4 command was executed.

## Timeline

| phase | wall time | note |
|---|---:|---|
| Issue reading and artifact inventory | ~10 min | read issue #1053, #1016/#1017/#1019/#991/#1004 |
| Read-only diagnosis | ~8 min | target spectra, branch values, wiring audit, SID/trace reduction |
| Gate prototype + tests | ~10 min | `gate.py`, `gate_reference.py`, 13 tests |
| Evidence and closure | ~5 min | documents, hashes, issue comment |

The 100-minute budget was not exceeded. No training was run, so the Stage2/Stage3
budget lines do not apply.

## Reuse and non-repetition

- Phase 1 targets, calibration NPZs, SIDs, test_final and decode traces were
  reused by hash; they were not regenerated.
- Phase 3 targets/identities/SIDs/test_final were reused by hash.
- Phase 1/Phase 3 10-epoch determinism probe hashes were reused from
  `issue991/PHASE1_RAW.json` and each Phase 3 `completion_receipt.json`.
- The only new derived file is `codebooks.npz` (gitignored), extracted from the
  archived Phase 1 checkpoints for the target-space L1 proxy.

## Target immutability

The 15 reused targets/calibrations (5 Phase 1 targets, 5 Phase 3 g=0 targets,
5 calibration NPZs) were hashed before and after; all hashes match the archived
values in `INFRA.md`. No target was written, renamed or rebuilt.
