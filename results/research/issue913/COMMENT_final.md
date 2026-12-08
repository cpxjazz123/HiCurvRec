## #913 结项(owner 指令,单卡口径;四卡协议未执行)

按 owner 2026-12-08T16:53「完成 issue913」指令结项。必须先说明:**宿主机始终只枚举 1 张 A100**
(`nvidia-smi -L`,另 7 张仅存在于 `/proc/driver/nvidia/gpus/`;`dmesg` 保留 `0000:0f:00` 的
`Xid 13/43`),#913 要求的四卡 `world=4 / global=4096` 协议**从未执行**。

- 完成依据:owner 既有单卡授权(#909)下已完成的同一锁定树/同一冻结目标/同一协议单卡全链;
  按 §19g 不重复运行同一机制。证据与 provenance 见 `results/research/issue913/`
  (`STAGE3_ANALYSIS.json`/`STAGE4_COMPARE.json` 均带 `provenance.source_issue=909`)。
- 单卡结果:`hits@10 1,770 / 24,772`(R@10 `0.071452`),Stage4 `PASS`、`archive_ready=true`、
  `issues=[]`;R2 `r2:genrec/443/`(52 文件)。
- 四卡同口径对照**不成立**:v20 #828 2,372、#663 2,404、基线 #495 2,306 等均为四卡 `global=4096`,
  与单卡 global 1024 不可直接比较;若宿主机恢复 ≥4 GPU,应按 `CONTRACT.md` 的四卡清单重新运行。

**未满足项**:C1 硬件前检失败;C2–C4 的四卡语义未执行;C6 四卡对照不可比。
