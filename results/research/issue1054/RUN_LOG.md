# Issue #1054 run log

**Issue:** #1054 — 【图结构监督迭代】gated v23 实施（禁训）
**Body sha256:** `d3f232e606f15aa3d12b7fc0d3965e850a7947ff825a14a950a46c62d5ae7850`
**Started:** 2026-12-11T03:47Z · **HEAD at start:** `e77d057bc4`
**INFRA_MODE:** `FROZEN`

## INFRA_MODE justification

The issue is a candidate-tree implementation task. It explicitly forbids changes
to `tools/`, `stage3_T5Train/`, `assets/`, `model/*.py` and the frozen targets,
and contains no authorization to create or repair public infrastructure.
Therefore only the five Phase 3 candidate trees and issue-local evidence/tests
were changed.

## Training decision

**No formal Stage2/SID/Stage3/Stage4.** The issue says "不得运行正式
Stage2/SID/Stage3/Stage4" and "只做 1-2 step smoke 与微型 probe 自测". The only
executions were:

- a five-motif wiring probe (target construction and gate decisions);
- a 4-rank CPU gloo smoke and a 2-step CUDA smoke;
- the probe-harness micro self-test (2 epochs, synthetic);
- unit tests.

The formal 2×≥520 graph-regime probe is **not** run here; it is the next segment.

## Acceptance checklist

| id | issue requirement | evidence |
|---|---|---|
| C1 | 5 candidates wired; ON target non-Phase1; OFF target bitwise Phase1. | `wiring_probe.json`: 5/5 direct kernel builds differ from frozen; gated OFF bitwise; m3/ffl gated ON. |
| C2 | `gate.py` 5 copies SHA identical; decision table matches #1053; no motif names/lookup. | `artifact_sha256.json` (`330b7943…`, identical); `test_gate.py`; `gate.py` source. |
| C3 | graph-regime probe harness exists; micro self-test passes; formal 2×520 not run. | `probe_harness.py`; `test_probe_harness.py`; `pytest.log` 18 passed. |
| C4 | `model/*.py` 20/20; target SHA unchanged (OFF). | `model_zero_diff.json` (20/20); `target_sha.json` (all_equal); `test_model_unchanged.py`, `test_target_unchanged_off.py`. |
| C5 | No formal Stage2/SID/Stage3/Stage4; only 1-2 step smoke + micro probe. | `smoke_gated.json`, `ddp_smoke_m3.log`; no training command in this log. |
| C6 | Evidence under `results/research/issue1054/`; close awaiting white-box review. | this directory. |

## Commands executed

| command | result |
|---|---|
| `/home/wlia0047/ar57_scratch/wenyu/genrec_env_v2/bin/python3.9 results/research/issue1054/wiring_probe.py` | exit 0; `wiring_probe.json`; wedge/m4/recip OFF, m3/ffl ON; all direct kernel builds differ from frozen (`wiring_probe.log`). |
| `python3 -m pytest results/research/issue1054/tests -q` | **18 passed** (`pytest.log`). |
| `/home/wlia0047/ar57_scratch/wenyu/genrec_env_v2/bin/python3.9 results/research/issue1054/smoke_gated.py` | exit 0; gloo world=4 OK, CUDA 2-step OK (`smoke_gated.json`, `smoke_gated.log`). |
| `python3.9 -m torch.distributed.run --standalone --nproc_per_node=4 stage2_RQ-VAE/.../scripts/ddp_smoke.py` | exit 0; `DDP_OK world=4` (`ddp_smoke_m3.log`). |
| `python3 results/research/issue1054/collect_evidence.py` | wrote `artifact_sha256.json`, `model_zero_diff.json`, `target_sha.json`. |

## Implementation notes

- **Wiring:** each Phase 3 trainer now calls `GT.build_gated_target(...)` with
  `build_target=GK.build_target` and `GK.load_calibration()`. The production
  probe receipt is `RESULT_DIR/graph_regime_probe.json`; absent → OFF.
- **Recip fix:** the Phase 3 recip tree imported `geokernel_v36_recip` (the k=64
  **Euclidean** baseline with forced `gain=0`). It now imports
  `geokernel_v23_recip`. The v23 recip `build_target(gain>0)` identity hashes were
  aligned to the Phase 1 undirected lineage (`GC.GRAPH_SHA256` / `GC.ITEMS_SHA256`)
  and the build uses the undirected graph, matching the frozen k64 base target.
- **Gate:** five byte-identical copies of the #1053 `gate.py`; default OFF.
- **ON target path:** rank-local (`on_target.rank{rank}.npz`) to avoid a
  multi-rank write race.
- **Probe harness:** compares ordered losses, graph losses, SID hash and
  checkpoint tree hash; `load_probe_passed` rejects micro receipts.

## Reuse and non-repetition

Phase 1 targets/calibrations, Phase 3 g=0 targets and the existing kernel modules
were reused by hash; no frozen target was rebuilt or modified. The only new
target files are issue-local ON evidence under
`results/research/issue1054/{on_targets,direct_on_targets}/`.

## 2026-12-11 relocation note

`stage2_RQ-VAE/graphcoord/` was moved to `stage2_RQ-VAE/_archive/graphcoord/`.
The issue-local Phase 1 model reference now points to
`stage2_RQ-VAE/euclidean_5motif/...` (the archived single-card baselines;
`model/*.py` byte-identical to both the source trees and `_archive/`).
Re-ran after the move: `pytest tests -q` -> 18 passed; five candidate
`test_model_files_byte_identical_to_phase1_source` -> 5/5 passed; k64
`test_model_files_byte_identical_to_copy_source` -> 1/1 passed.

## Target immutability

`target_sha.json` records all 5 Phase 1 targets and all 5 Phase 3 g=0 targets;
the SHA-256 values are unchanged and every array is bitwise equal. The five
frozen target hashes match the #1053 baseline.
