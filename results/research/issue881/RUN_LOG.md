# Issue #881 RUN_LOG — release tarball consistency check (no training)

- issue: #881 【图结构监督迭代】发布归档包只读一致性验证(禁训):基于 RELEASE_MANIFEST_V23 执行确定性内存打包
  与还原校验(RELEASE_TARBALL_CHECK)
- issue body sha256: `c46b6bb5ea27837396567f3670a72d069e6b86fc18a50ba76dfa651a2ec7ee31`
- locked repo SHA: `f77fbcbb285912a71c7aff21ede155fe1c9b077a`
- INFRA_MODE: **FROZEN** — 原句 "所有产出仅写入 `results/research/issue<编号>/`"、"严禁修改任何既有
  `stage2_RQ-VAE/*`、`model/*.py`、`tools/`、`stage3_T5Train/`、`assets/`" 与 "不改动既有代码树与
  `issue855..880` 文件"。
- training: **NONE** — 原句 "绝对禁训"；不向仓库提交 `.tar.gz` 二进制。
- 修改范围: 仅 `results/research/issue881/` 的验证脚本、证据与测试。

## Results

- tar: PAX in-memory, 6,809,600 bytes, sha256 8d043ad7020fb68366dab25fe3928c1aacc5a86efdb1edeff32eb3c829e402ef.
- Two builds byte-identical; 379/379 restored; recomputed digest matches b09723bb...
- Verdict DETERMINISTIC_MATCH; no archive written.
- PYTEST.log: 4 passed.
