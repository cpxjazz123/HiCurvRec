# Issue #880 CONTRACT — clean release manifest (no training)

- issue: #880 (【图结构监督迭代】论文与 AE 发布清单定稿, 禁训)
- body sha256: 554fdd742aa364cc745f5f289002696dc0f22ece4812c5fdfc94bc67c0f0d90a
- locked repo SHA: ad883b3f1d23212e0e5ad86c3d5aae688304dc5e
- INFRA_MODE: **FROZEN** — outputs only under `results/research/issue880/`; no edits to
  `stage2_RQ-VAE/*`, `model/*.py`, `tools/`, `stage3_T5Train/`, `assets/` or `issue855..879`.
- training: **NONE**.

## Acceptance

| id | 判据 | 阈值 | 数据 | 口径 |
|---|---|---|---|---|
| C1 | release manifest over five motif trees + issue855..879 | suffixes .py/.tex/.pdf/.png/.md/.json | the worktree | builder |
| C1a | exclude caches and compile intermediates | no __pycache__/.pytest_cache/.aux/.log/.out | entries | path filter |
| C1b | per-file bytes + SHA-256 and one deterministic release_tree_digest | digest over sorted (sha256, path) lines | entries | builder |
| C2 | two independent builds agree | identical digest and entry list | builder function | test |
| C2b | `test_release_manifest.py` | paths exist, hashes match, no caches | manifest | pytest, read-only |

## Scope of changes

Only `results/research/issue880/**`.
