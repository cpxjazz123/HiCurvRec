第一段实现完成并通过 68 个树内测试,但白盒审查 **REJECTED**:frozen reciprocal graph 的 2,052 个 valid 节点有 **235 个弱连通分量**,`L=I-S` 至少有 235 个零特征值;top-64 热核子空间全部是零模,`t=exp(-κ_mean)` 对该子空间无影响(`max|weight-1|=2.00e-15`,`t`-effect `8.88e-16`)。因此无法作为曲率热核机制进入实跑。

- 目标 SHA `24f9749304e0...`;digest `57fd533be401...`
- 树内测试 `68 passed`
- 未运行 Stage2/SID/Stage3/Stage4/R2,零训练
- 证据:`results/research/issue1120/DEGENERACY.md`、`REPORT.md`、`VERDICT.md`
- 后续需新 issue 定义 connected-graph 或 nonzero-mode 算子;不得在 #1120 静默改写规格
