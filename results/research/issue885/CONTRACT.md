# Issue #885 CONTRACT — final 422-file tarball check (no training)

- issue: #885 (【图结构监督迭代】终版 422 文件发布归档包只读一致性验证, 禁训)
- body sha256: 7be3616c68aa862bf6a20cd6fa60200739b86a8068d432f300581798ba831e7e
- locked repo SHA: c292b309cb009b3681d45e3d57452881ae2de840
- INFRA_MODE: **FROZEN** — outputs only under `results/research/issue885/`; no edits to
  `stage2_RQ-VAE/*`, `model/*.py`, `tools/`, `stage3_T5Train/`, `assets/` or `issue855..884`.
- training: **NONE**. Packing/restore happen in memory; no archive is written.

## Acceptance

| id | 判据 | 阈值 | 数据 | 口径 |
|---|---|---|---|---|
| C1 | deterministic in-memory archive over the 422-file final manifest | 422 entries, sorted, mtime=0, uid/gid=0, mode=0644 | issue884 manifest | tar PAX + gzip mtime=0 |
| C1a | two builds byte-identical | exact SHA-256 equality | the archive stream | builder |
| C2 | restore 422/422 with exact hashes | zero mismatches; digest == 6bc8d285... | the stream vs manifest | tarfile read |
| C2a | PDF hash preserved | 4c129a50... | the restored PDF | exact |
| C2b | zero absolute/cache member paths | no leading '/', no '..', no __pycache__/.pytest_cache | member names | scan |
| C3 | `RELEASE_TARBALL_CHECK_FINAL.json`, `REPORT.md`, `VERDICT.md` | produced | the run | builder |
| C3b | `test_release_tarball_final.py` | determinism, restore, metadata, no archive in repo | evidence | pytest |

## Scope of changes

Only `results/research/issue885/**`.
