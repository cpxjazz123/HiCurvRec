# Issue #996 PRQ-KMeans 全量重跑报告(失败:Stage2 入口被 MCP 拒绝)

日期:2026-12-10。ARM `TIGER_2018_prq_rq`;锁定提交 `3514cbad2ea3`;config SHA-256 `75e3c1fb6600…`(k=2、β=15、25 迭代/层、3×256×32、PCA 768→32、seed 42)。按 Issue 要求只走现有 MCP 启动路径,未绕过、未手工开跑。

## Stage2:拒绝启动

`mcp__stage2_start reproduce/TIGER_2018_prq_rq` 返回:

```json
{
  "started": false,
  "refused": "no runnable Stage2 entrypoint in this tree",
  "entrypoint": null,
  "entrypoint_verdicts": [
    {
      "candidate": ".../reproduce/TIGER_2018_prq_rq/train_rqvae.py",
      "accepted": false,
      "reason": "no runnable __main__"
    }
  ]
}
```

完整输出见 `results/research/issue996/refusal.json`。

### 原因

- MCP 的 `tree_entrypoint()` 只接受同时含 `if __name__ == "__main__"` 与 `_launch_via_torchrun` 的 `train_rqvae.py`(或 `scripts/run_stage2*.py` 的已接线启动器)。
- PRQ 是 post-hoc 全量拟合:`train_rqvae.py` 有 `__main__`,但没有 `_launch_via_torchrun`(无梯度、无 DDP,本就不走 torchrun);树内也没有 `scripts/run_stage2*.py`。
- MCP 没有 post-hoc 入口的专门分支,因此按现行规则 fail-closed。

## 未执行项

- Stage2 拟合/导出:**未执行**(无 `item_sids.json`,因此无法记录 SID SHA-256、collision、逐层占用与投影恒等式)。
- Stage3:**未执行**(无 SID 输入)。
- Stage4 / R2:按 Issue 不涉及。
- 未改机制代码/配置/seed,未换启动方式。

## 对照值(仅披露,本次无新值)

| 项 | 值 |
|---|---|
| legacy 旧结果(test_R@10) | 0.077749 |
| 新基线(单卡 base_rq 确定性) | 0.0704 |
| 本次新值 | 无(MCP 拒绝,Stage3 未启动) |

## 结论

本次重跑被框架入口检查阻断,失败原因与完整判决已记录;按 Issue 约定的 fail-closed 语义关闭,不做任何绕过。
