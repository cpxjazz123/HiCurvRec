# Issue #876 CONTRACT — artifact checklist (no training)

- issue: #876 (【图结构监督迭代】论文 Artifact 总检清单归档, 禁训)
- body sha256: f9ce91658bb0673e633853fa2138f61fe1107e7bd6c7378fe0b7fef11df2587f
- locked repo SHA: 5d688441124d334641e635768f2aca7cf4d0dd98
- INFRA_MODE: **FROZEN** — outputs only under `results/research/issue876/`; no edits to
  `stage2_RQ-VAE/*`, `model/*.py`, `tools/`, `stage3_T5Train/`, `assets/` or `issue855..875`.
- training: **NONE**.

## Acceptance

| id | 判据 | 阈值 | 数据 | 口径 |
|---|---|---|---|---|
| C1 | `ARTIFACT_CHECKLIST_V23.json` lists the required components | motif trees + issues 855/857/858/859/860/861/863/865/868/869/872/873/875 | current HEAD worktree | builder hashes every entry |
| C1a | entries carry path, bytes, sha256 | every entry | the files themselves | computed at build |
| C2 | `ARTIFACT_CHECKLIST_V23.md` | summary + per-component tables | the JSON | generated from the JSON |
| C2b | `test_artifact_checklist.py` | every path exists, non-empty, bytes and SHA-256 exactly match | the files | pytest, read-only |

## Scope of changes

Only `results/research/issue876/**`.
