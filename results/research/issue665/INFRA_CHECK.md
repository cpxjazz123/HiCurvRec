# Issue #665 infra integrity

## Checkpoint 1 → 3

| component | checkpoint 1 | checkpoint 3 | status |
|---|---|---|---|
| `tools/iteration` | `8e56c5d5…` | `8e56c5d5…` | unchanged |
| `tools/research/stage2` | `6f14389a…` | `6f14389a…` | unchanged |
| `tools/research/verification` | `017c85fb…` | `017c85fb…` | unchanged |
| `assets/manifest.json` | `cfbd9d9c…` | `cfbd9d9c…` | unchanged |
| `stage3_T5Train/train_HG-Rec.py` | `a0780aa6…` | `83618216…` | **changed externally at 21:05 local** |
| `CLAUDE.md` | `4cb420be…` | `4cb420be…` | unchanged |
| `complete-open-issue/SKILL.md` | `82639b46…` | `82639b46…` | unchanged |

The Stage3 entry changed after the first Stage3 generation (`Dec-05-2026_20-53-14`, trainer `a0780…`) and before the official generation (`Dec-05-2026_21-09-24`, trainer `8361…`). The first generation is rejected for archive because it produced no trace shards; the official run uses the current `8361…` entry. No Stage2/Stage3 code, asset, Skill, or rule was modified by this issue.

Snapshots: `infra_snapshot_1.json`, `infra_snapshot_3.json`.
