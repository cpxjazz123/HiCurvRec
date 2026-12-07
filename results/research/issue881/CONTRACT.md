# Issue #881 CONTRACT — release tarball consistency check (no training)

- issue: #881 (【图结构监督迭代】发布归档包只读一致性验证, 禁训)
- body sha256: c46b6bb5ea27837396567f3670a72d069e6b86fc18a50ba76dfa651a2ec7ee31
- locked repo SHA: f77fbcbb285912a71c7aff21ede155fe1c9b077a
- INFRA_MODE: **FROZEN** — outputs only under `results/research/issue881/`; no edits to
  `stage2_RQ-VAE/*`, `model/*.py`, `tools/`, `stage3_T5Train/`, `assets/` or `issue855..880`.
- training: **NONE**. No tarball is written to the repository.

## Acceptance

| id | 判据 | 阈值 | 数据 | 口径 |
|---|---|---|---|---|
| C1 | in-memory deterministic tar over the manifest | 379 entries, mtime=0, uid/gid=0, sorted | issue880 manifest | tarfile PAX, BytesIO |
| C1a | tar stream SHA-256 identical across two builds | exact equality | the manifest files | builder |
| C1b | extract and re-hash every member | 379/379 match, recomputed digest == b09723bb... | the tar stream | tarfile read |
| C2 | `RELEASE_TARBALL_CHECK.json` | tar bytes, stream sha, verdict | the run | builder |
| C2b | `test_release_tarball.py` | determinism, zero-error restore, no archive in repo | the script + evidence | pytest |

## Scope of changes

Only `results/research/issue881/**`.
