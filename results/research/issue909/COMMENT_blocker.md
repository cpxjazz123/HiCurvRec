## #909 暂缓：宿主机 GPU 故障（8 张 A100 仅 1 张可枚举）

- `nvidia-smi -L` 当前只列出 1 张 A100-40GB；`/proc/driver/nvidia/gpus/` 仍有 8 个 PCI 设备。
- `dmesg`：PCI `0000:0f:00` 上 `Xid 13`（Graphics SM Warp/Global Exception, Out Of Range Address）
  后接 `Xid 43`（GPU stopped processing, pid python）；`CUDA_VISIBLE_DEVICES` 未设置。
- `stage2_start` 探测 `visible_count=1, required=4` 后以 `mode=single-gpu` 派发
  `stage2_ed53ebd339e649f08bdcaae65561dda7`；该派发在创建任何 run 目录前被终止,
  **未开始训练、未导出 SID、未启动 Stage3/Stage4**。
- 4 卡 DDP（global batch 4096）是本 Issue 的强制协议;单卡正式训练违反 §19d0,故不降级运行。
- #909 保持 OPEN,待宿主机恢复 ≥4 张 GPU（驱动 reset/节点维护）后按冻结清单重跑。
- 附带发现(未修复,无授权):`stage2_start` 在 `visible_count < required` 时应拒绝正式候选,
  而不是回退 `single-gpu`。

证据:`results/research/issue909/GPU_BLOCKER.md`、`CONTRACT.md`、`RUN_LOG.md`。
