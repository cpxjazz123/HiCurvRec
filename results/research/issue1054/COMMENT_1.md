## #1054 scope freeze — candidate-tree implementation, no formal run

- **Issue body sha256:** `d3f232e606f15aa3d12b7fc0d3965e850a7947ff825a14a950a46c62d5ae7850`
- **INFRA_MODE:** `FROZEN`. The issue is a candidate-tree implementation; it
  forbids changes to `tools/`, `stage3_T5Train/`, `assets/`, `model/*.py` and the
  frozen targets. No public Infra work is authorized.
- **Formal training:** none. The issue says "不得运行正式 Stage2/SID/Stage3/Stage4";
  only the 1-2 step smoke and the micro probe self-test are run.

Frozen acceptance checklist:

| id | requirement |
|---|---|
| C1 | 5 candidates wired; ON target non-Phase1; OFF target bitwise Phase1 |
| C2 | `gate.py` 5 copies SHA identical; decisions match #1053; no motif names/lookup |
| C3 | graph-regime probe harness exists; micro self-test passes; formal 2×520 not run |
| C4 | `model/*.py` 20/20; target SHA unchanged (OFF) |
| C5 | no formal Stage2/SID/Stage3/Stage4; only 1-2 step smoke + micro probe |
| C6 | evidence under `results/research/issue1054/`; close awaiting white-box review |

Evidence directory: `results/research/issue1054/`.
