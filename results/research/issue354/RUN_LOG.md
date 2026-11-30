# Issue #354 — 冻结清单与执行日志（2026-12-01）

- INFRA_MODE: **FROZEN**（正文无 Infra 授权句；只允许改候选机制与机制专属测试）。
- 是否需要训练: **是**（每组 Stage2→SID→Stage3 只能由新权重产生）。
- 参照：归档 base_rq（R2 119）与 beh_rq/dcb68899（R2 123）；#353 独立，不并入。
- 固定协议：Amazon 2018、seed 42、Stage2 1000 epochs、Stage3 150 epochs/beam 20；SID 码长/词表/导出/碰撞处理沿用框架；
  Sinkhorn 代价保留；内部选码与公共接口冲突时先记录适配。
- 交付：逐组登记代码提交、参数、日志、小样例与非退化证据；重载验证机制启用/哈希/占用/碰撞/P-N-C；
  Stage3 逐样本预测与逐步 beam；十行总表；所有十组 Stage2+Stage3 完成并核验才可关闭。

## 组清单（按正文顺序）
1. LETTER（协同对比 + 码字分配多样性 + 对齐目标）
2. CoST-style（量化保真对比）
3. QuaSID（双塔协同 + CVPM + HaMR）
4. HG-Rec-style（双曲量化移植）
5. Guided SID（类别属性约束首层）
6. DRQ（连续 VAE 重建 + 冻结后逐层残差 K-means）
7. R3-VAE（参考向量引导 + top-K 加权残差 + SC/PD）
8. GRIT-VQ（硬前向 + 可微半径代理 + 共享 integrated transform）
9. Rotation Trick（停止梯度旋转/缩放反传）
10. QINCo-style（前缀调制候选码本）

## 进度
- 2026-12-01: 冻结清单；开始组 1。
