## 十组 Stage3 终表（commit a674baf76）

| 组 | Stage3 test_R@10 | 状态 |
|---|---|---|
| 1 LETTER | 0.0851 (R2 143) | 过闸 |
| 1b LETTER2 | 0.0893 (R2 149) | 过闸 |
| 1c LETTER-style/usage-KL | 0.0946 (R2 150) | 过闸 |
| 2 CoST | 0.0781 (R2 144) | 过闸 |
| 3 QuaSID | 0.0780 (R2 146) | 过闸 |
| 4 HG-Rec | 0.0778 (R2 147) | 过闸 |
| 5 Guided SID | — | 数据缺口（categories/features 全空） |
| 6 DRQ | 0.0799 (R2 148) | 过闸 |
| 7 R3 | 0.0840 | 越闸 (0.5667) |
| 8 GRIT | 0.0511 | 越闸 (0.9999) |
| 9 Rotation | 0.0803 | 越闸 (0.9995) |
| 10 QINCo | 0.0903 | 越闸 (0.9998) |

- 九组有 Stage3 实测；越闸四组按 owner waiver 运行，`collision_gate_waived=true`，不进入通过集。
- Guided SID 无可用类别属性，Stage3 不可执行（缺口已记录，未以文本替代）。
- baseline TIGER_2018_beh_rq = 0.1036；全部复现低于基线，均为负结果。
- R2 归档：143/144/146/147/148/149/150；越闸臂的 5 件套未上传（按 §6b 只归档通过闸门的）。
