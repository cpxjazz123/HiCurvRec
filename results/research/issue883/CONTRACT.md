# Issue #883 CONTRACT — final AE entry (no training)

- issue: #883 (【图结构监督迭代】全系列 AE 扩展终验入口归档, 禁训)
- body sha256: d0569a243f5a59ed541e01479b17895d286153105c26cf6a3f0e526273f49bbd
- locked repo SHA: 0376a453a880c5e4a0258f4d26593698789067c0
- INFRA_MODE: **FROZEN** — outputs only under `results/research/issue883/`; no edits to
  `stage2_RQ-VAE/*`, `model/*.py`, `tools/`, `stage3_T5Train/`, `assets/` or `issue855..882`.
- training: **NONE**.

## Acceptance

| id | 判据 | 阈值 | 数据 | 口径 |
|---|---|---|---|---|
| C1 | run 16 read-only suites | 11 base (855/857/858/863/865/868/869/872/873/875/876) + 5 release (878/879/880/881/882) | the test files | pytest, per-suite log + JUnit |
| C1a | keep the release tree stable | issue875 recompiles its PDF; snapshot/restore after that suite | issue880/881 digests stay valid | runner |
| C1b | 0 failed / 0 errors / 0 skipped | AE_FINAL_READY=true | JUnit XML | runner |
| C2 | `AE_VERIFY_FINAL_REPORT.json/md` | 16 suites, per-suite counts + wall time | the run | runner |
| C2b | `test_ae_verify_final.py` | report matches JUnit and logs | report + evidence | pytest |

## Scope of changes

Only `results/research/issue883/**`.
