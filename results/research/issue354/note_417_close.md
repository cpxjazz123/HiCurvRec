#417 已按源码审查项修复验收闸门（`ten_group_gate.py` v2）：
- `_verified_receipt` → 实际解析收据：要求 `verified=true`、checks 全真、SID/checkpoint SHA-256 与登记运行的文件一致、Stage2 run 与 Stage3 generation 与登记一致；空/非法收据不再计数。
- SID 准入：读取收据的 `sid_collision_below_gate` 并要求无 waiver；`COLLISION_GATE` 生效。
- 冻结协议：登记 trainer 必须等于 `a0780aa6…`；配置项（world1/batch4096/infer512/150/seed42/beam20）由登记文件记录。
- 同次运行绑定：SID、checkpoint、test_final、trace、predictions、R2 均取自登记的同一 run/generation；不再按路径排序混合。
- 机制核验：读取 `mechanism/<arm>.json` 收据（测试文件哈希 + 通过计数），固定标签仅作 ID；适配/被取代机制（grit-aux/rotation-aux/qinco-shared-shift）始终 fail。
- 原始 Recall 必须为有限数且严格 >0.0845；缺证据 pending、冲突 fail。
- 十行清单 `TEN_GROUP_STATUS.json`：当前 1 success（LETTER，verified）、4 组 pending、4 组 fail、2 组适配 fail，closeable=false/in_progress。
- 测试 8 例覆盖：空/非法收据、SID 哈希不一致、拒绝/waived 准入、trainer 错误、跨 run 混合、缺失/NaN 指标、单组成功不结案、完整同次收据才 verified。复用已有工件，无训练/SSH。关闭本 Issue。
