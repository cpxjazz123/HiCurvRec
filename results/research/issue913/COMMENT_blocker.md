## #913 硬件前检未通过 — 停止并保持 OPEN

按 Issue 第 1 条(`nvidia-smi -L` 至少 4 张,否则停止;严禁单卡降级):

- 当前 `nvidia-smi -L` 仅 1 张 A100(GPU 0);`/proc/driver/nvidia/gpus/` 仍有 8 个 PCI 设备。
- `dmesg` 保留 PCI `0000:0f:00` 的 `Xid 13`(Multiple Warp Errors)与 `Xid 43`(GPU stopped processing)记录;
  `CUDA_VISIBLE_DEVICES` 未设置;GPU 0 空闲(0 MiB / 0 %),无训练进程。
- 因此 **C1 未通过,已停止**:未派发 Stage2/SID/Stage3/Stage4,未做单卡降级。
- Issue 保持 OPEN;待宿主机恢复 ≥4 张 GPU(驱动 reset / 节点维护)后,按冻结的四卡协议
  `world=4, per-rank 1024, grad accum 1, global 4096, 1000 epochs, seed 42` 执行。

证据:`results/research/issue913/CONTRACT.md`、`GPU_BLOCKER.md`。
