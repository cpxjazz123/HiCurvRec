预跑门禁 **PASS**:

- 首次 graph SHA 检查误用 `forward.npz` 导致失败;改用规范 `undirected.npz`(`21307d05...`)后无代码/target 变更,全部通过。
- target SHA `b781a743...`;digest `fd618d43...`;valid 2,052;rank 32;235 分量;P0 误差通过。
- graph/model 4/4/codebook 256/identity 均匹配。
- Stage2 单卡 1000 epochs,global 4096;Stage3 150 epochs COUNT_ONLY;无 Stage4/R2/replay/multi-seed。
