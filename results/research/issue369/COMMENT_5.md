代码、测试、Stage2/Stage3 证据与阻塞记录已提交：`d3442087b1d112b56e94201add3d85804efdfcd8`（已推送，本地/远端 main 同 SHA）。

- 候选树 `stage2_RQ-VAE/TIGER_2018_hop2diff_rq`
- 证据目录 `results/research/issue369/`
- Stage2 分层指标 `results/stage2_RQ-VAE/TIGER_2018_hop2diff_rq/stage2_metrics/a155a0f0....json`
- 结果：Stage3 `test_R@10 = 0.079041`（vs beh 0.103585，配对 CI 不含 0）；L1 掉队从 17,665 降到 6,736，
  但 L1 码本占用 40/256、`L2|L1` 0.293，负结果已冻结，不调参。
- 归档仍被四卡 generation 的 trace 复现阻塞，见 `INFRA_FAULTS.md` 的 A/B/C。
