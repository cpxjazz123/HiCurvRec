第一段完成,白盒 PASS(仅第一段,无训练)。

- v49 退化已消除:零模 235 个、权重严格 1;非零模 1817 个、权重 `0.2418..0.9927`;活跃 top-64 全部为非零模。
- target `results/research/issue1121/target/motif_recip_nonzeroheat_coords.npz`;SHA `7a469de9...`;digest `2bb1a119...`;rank 32;valid 2052。
- 树内测试 **69 passed**;`H_t` 对称/PSD、零模计数 235、`t` 影响非零模、zero-gate 逐位、target SHA、model 4/4、source scan 均通过。
- 未运行 Stage2/SID/Stage3/Stage4/R2,零训练。
- 证据:`results/research/issue1121/CONTRACT.md`、`DIAGNOSIS.md`、`WHITEBOX.md`、`REPORT.md`、`VERDICT.md`。
- 提交 `62bbd5d839`;推送后远端 `main` 与本地一致。
