# Issue #909 RUN_LOG — K_geo v28(graphm4)第二段全链实跑

Issue body sha256 `b89c9fc7e4950ef4d589796e05da8250cdab7513c6c9bf28a300c6bca08a52bb`.
Locked SHA `0f5fd134d3`; INFRA_MODE=FROZEN; one authorized full run.

## Log

- 2026-12-08: frozen CONTRACT.
- 2026-12-08: owner 指示改为单卡执行(#909):宿主机仅 1 张 A100,框架支持单卡;
  记录实际 world_size/global batch,结论标注单卡口径;冻结协议与证据链不变。
- 2026-12-08 13:25: Stage2 single-GPU 完成(run `stage2_2d94de6cc26d44deb398636b1a242a05`,
  world_size=1, global batch 1024, wall 191.6 s, final collision 0.026406);SID sha
  `01f669d4472371158afc2db79c80220c6ed94ce4e0d123c7d687b67dfd941f8d`;
  L1/L2/L3 collision `0.97692/0.36767/0.026305`,占用 229/256/256,`l1_hard_er 10.3774`。
- 2026-12-08 13:25: SID 准入 allow=true(collision 0.026305, quant 0.098702, effective rank 10.517)。
- 2026-12-08 13:34: Stage3 单卡启动(gen `Dec-08-2026_13-34-07`, batch 1024, global 1024, infer 512);
  首次 warm-daemon 卡死已终止并以新 daemon 重跑成功。
- 2026-12-08 13:57-14:00: Stage3 150 epochs 完成(单卡 ~8.2 s/epoch),same-run final test;
  Test 于 13:58:29 写出,`test_final.json`/`decode_trace.npz` 于 14:00:20 就绪。
- 2026-12-08 14:00: Stage3 结果 hits@10 `1,770`(R@10 `0.071452`)、R@5 `0.061117`;
  `rank_mismatches=0`;checkpoint sha `031e18f9…`。
- 2026-12-08 14:00: Stage4 audit `PASS`(single-gpu, archive_ready, issues=[]),
  `audit_20261208T030049Z.json`。
- 2026-12-08 14:00: R2 上传 -> `r2:genrec/443/`(52 文件,six-piece 齐全)。
- 2026-12-08 14:01: 对照表写出(单卡口径);绝对门禁 0.065 通过,四卡参照不可直接比较。
