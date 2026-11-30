按重开意见逐条核对（commit ed622d86c）：

1. **四个未入 Stage3 的臂**：R3 0.0840、GRIT 0.0511、Rotation 0.0803、QINCo 0.0903 —— 均已在 owner waiver（`collision_gate_waived=true`）下完成 Stage3，实测碰撞与越闸状态在 launch 响应与日志中；无豁免时入口确认会拒绝（QINCo 0.999798 拒绝消息为证）。
2. **LETTER 修正**：LETTER2 0.0893（#355/#357 修正，R2 149）、LETTER-style/usage-KL 0.0946（R2 150，#357 复核对齐口径）。
3. **Guided SID**：2018 版 `categories`/`features` 全空（0/9922），无可映射类别属性，Stage3 不可执行；缺口与两次恢复尝试已记录（未以 title 文本替代类别）。
4. **十组总数**：9 组有 Stage3 实测（5 过闸 + 4 越闸测量），1 组数据缺口——与重开意见中已认可的状态一致。
5. 指标隔离（#367）与准入审计（#368）已修复并关闭。

全部数字、R2 143–150、断点与恢复方向在 `results/research/issue354/`。
