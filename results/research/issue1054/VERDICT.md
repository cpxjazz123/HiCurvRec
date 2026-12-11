# Issue #1054 verdict

**Verdict: COMPLETED (implementation + micro validation; no formal run).**
The five Phase 3 candidates now have a real, gated v23 kernel path. The formal
2×≥520 graph-regime probe and the formal Stage2/SID/Stage3 runs are the next
segment and were not run here.

## Acceptance table

| id | issue requirement | actual result | evidence | verdict |
|---|---|---|---|---|
| C1 | 5 candidates wired; ON target non-Phase1; OFF target bitwise Phase1. | 5/5 trainers call `GT.build_gated_target` with `GK.build_target`; direct kernel builds differ from frozen for all 5; gated ON for m3/ffl; gated OFF bitwise for all 5; recip uses `geokernel_v23_recip` and the undirected lineage. | `wiring_probe.json`, `wiring_probe.log`, `tests/test_wiring.py` | **PASS** |
| C2 | `gate.py` 5 copies SHA identical; decisions match #1053; no motif names/lookup. | Five identical copies, SHA `330b7943…`; decisions m3/ffl ON, wedge/m4 OFF condition, recip OFF coverage; source contains no motif name. | `artifact_sha256.json`, `wiring_probe.json`, `tests/test_gate.py` | **PASS** |
| C3 | graph-regime probe harness exists; micro self-test passes; formal 2×520 not run. | `probe_harness.py` compares ordered losses, graph losses, SID and checkpoint tree hash; micro 2×2 with `ramp_start_epoch=0` sees graph loss; micro receipt rejected for production. | `tests/test_probe_harness.py`, `pytest.log` | **PASS** |
| C4 | `model/*.py` 20/20; target SHA unchanged (OFF). | 20/20 byte-identical; 5 Phase 1 + 5 Phase 3 g=0 targets unchanged and bitwise equal. | `model_zero_diff.json`, `target_sha.json`, `tests/test_model_unchanged.py`, `tests/test_target_unchanged_off.py` | **PASS** |
| C5 | No formal Stage2/SID/Stage3/Stage4; only 1-2 step smoke + micro probe. | No training command; gloo 4-rank + CUDA 2-step smoke; candidate model DDP smoke 1 step; micro probe self-test. | `smoke_gated.json`, `smoke_gated.log`, `ddp_smoke_m3.log` | **PASS** |
| C6 | Evidence under `results/research/issue1054/`; close awaiting white-box review. | All deliverables in that directory. | directory listing | **PASS** |

## Implementation

- `gate.py` (five identical copies): fail-closed OFF/ON, default OFF, no motif
  names, pre-registered thresholds from #1053.
- `gated_target.py` (five identical copies): OFF returns the frozen Phase 1
  target bitwise; ON calls the tree's `GK.build_target(gain>0)`, checks
  `gain>0` / `kernel_active` / `kernel_weight_all_one=false` / digest != Phase 1,
  writes a rank-local ON target and loads it.
- `probe_harness.py` (five identical copies): 2-run comparison of ordered losses,
  graph losses, SID and checkpoint tree hash; formal receipt requires
  `epochs >= 520`, `ramp_start_epoch == 500`, `graph_loss_seen`.
- Trainer wiring: `graph_regime_probe_passed` is read from
  `RESULT_DIR/graph_regime_probe.json`; absent → OFF. The gate identity is
  recorded in `train_start` and `graphcoord_summary.json`.
- Recip: `geokernel_v36_recip` (forced `gain=0`) replaced by
  `geokernel_v23_recip`; the ON target uses the undirected Phase 1 k64 lineage
  and `GC.*` identity hashes.

## Closure checks (§6.4)

| question | answer | evidence |
|---|---|---|
| All production code implemented? | **Yes** — real gate, gated target, probe harness, trainer wiring. | five candidate trees |
| All necessary tests executed? | **Yes** — 18 passed, exit 0; wiring probe exit 0; smoke exit 0; DDP smoke exit 0. | `pytest.log`, `wiring_probe.log`, `smoke_gated.log`, `ddp_smoke_m3.log` |
| All specified training completed? | **N/A / Yes** — the issue forbids formal training; no formal run was specified for this segment. | issue body, `RUN_LOG.md` |
| Infra boundary respected? | **Yes** — `FROZEN`; public hashes start = end; `model/*.py` 20/20; targets unchanged. | `INFRA.md`, `artifact_sha256.json`, `target_sha.json` |
| Any executable unfinished task? | **No** within this issue; the formal probe and formal runs are the next segment. | `PROGRESS.json` |

## Deliverable hashes

| artifact | sha256 |
|---|---|
| `wiring_probe.json` | `6f06740616a9dc749f9d7739e312360d412fe724f9ec4410700be3494964aeb7` |
| `wiring_probe.log` | `7beaf06c39c57ad7f51612e4f600660388cf1cb3e6c3c343fc12d56e6f0f7b52` |
| `artifact_sha256.json` | `a80b117f004df16728f63b1e4e8dfa54aee315f083fa5157bd0bf7816bef09cc` |
| `model_zero_diff.json` | `14e1f3705b964ac954511b188067be932d8658d670c07391ed9482e06bdcd13d` |
| `target_sha.json` | `898a15bf9970af7bedf460f3b6283118f3c8c88c011ec4b0614290bf28fed8ae` |
| `smoke_gated.json` | `b62f831f2d7e256f2f90524605c2c21fb451139d9e9393b31dd5398191ea4452` |
| `pytest.log` | `3164293340f05df777a16ff6a6d93c653ecf459579bcc20442444859d1220177` |
| `ddp_smoke_m3.log` | `5f2fc455d6d7308ef471be9f0d9dcc5d3f9ee707d8aadb213d8d8e894920337d` |
| `RUN_LOG.md` | `5d8ff44d966ba007beabe0959c947444524eaa4c328404cd903c1c731583aea0` |
| `DIAGNOSIS.md` | `2b23d72c3a40a1748206b6e9bd50cf857ec85c8edd0aedc1c413aa94be5d0c7e` |
| `CONTRACT.md` | `555555481dfa2148257a86111013b5f5ab357eabdf1d0381c9c0bea733992709` |
| `INFRA.md` | `5945fdd3d2394fcbba5c39082e4a9dff8876d05ef7b0d399a25cbf41ef6e2edc` |
| shared `gate.py` | `330b79430b93ced0c8fdfadcb70b5f87abcc2677525b87548b8c1c6cb0f5e0a3` |
| shared `gated_target.py` | `ecddd94fe4d6052d470caa1b2f09d002d9d79371c34a53054de1cc4038f7808c` |
| shared `probe_harness.py` | `02c92a5d174c0fd29bc1eba38977ee5f4a4241616d5380f89df21235b9791475` |

## Boundary statement

No formal Stage2, SID, Stage3, Stage4, R2, replay or training was run. The
production gate remains OFF until a formal graph-regime probe receipt exists.
No frozen target was modified; `model/*.py` remains 20/20 byte-identical to the
Phase 1 sources. The next segment must run the formal 2×≥520 probe before any
gated v23 formal run.
