## #957 完成:graphffl 单卡参照已建立

| Run | hits | R@10 | SID sha | 守卫 | Stage4 | R2 |
|---|---|---:|---|---|---|---|
| R1 | 2049 | `0.0827144` | `82bb2996` | OK | PASS | `r2:genrec/477/` |
| R2 | 1925 | `0.0777087` | `93dc3718` | OK | PASS | `r2:genrec/478/` |
| R3 | 1766 | `0.0712902` | `18b7eb0e` | OK | PASS | `r2:genrec/480/` |

- 范围 **min 1766 / median 1925 / max 2049**,span **283**;
- **`baseline_ref_single(graphffl) = 2049`**;**`S_single(graphffl) = 2079`**;
- 四卡历史仅披露:#700 `2,279.00`、v23 `2,292`、#683 `2,321`、#498 `2,304`(单卡最高低 230);
- target `results/research/issue498/motif_ffl_coords.npz` sha `35653c73…` 与冻结声明一致;代码/输入/target 未改;
  执行副本只加梯度累积 plumbing(4×1024→global 4096),全量测试 39 passed;
- 口径风险:三次 span 283 > `+30` 判定余量,`S_single` 是 Issue 规定的参照口径,不等同统计显著性;
- 第一次派发因客户端中断在 epoch 801 终止,无产物,已记录并重跑;最终三次均 1000 epochs/exit 0。
- 证据:`results/research/issue957/`。关闭 #957。
