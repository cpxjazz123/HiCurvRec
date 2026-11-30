# Issue #350 — 冻结清单（2026-11-30）
- INFRA_MODE: **FROZEN**（正文无 Infra 授权句）。
- 是否需要训练: **是**（Stage3 `test_R@10` 只能由新权重产生）。
- 唯一机制: 输入与重建目标整体替换为训练图的无向邻居多热向量；逐商品归一化加权 BCE，边/非边两部分固定权重；
  不使用语义向量、商品对采样与二元对比损失；量化/码本/SID/Sinkhorn 不变；基线 dcb68899 复用。
- 判据 C1..C9: 机制唯一性；手算小图/隔离/梯度/非退化；Stage2 1000 epoch；SID 闸门 <0.40；重载激活与哈希/占用/碰撞/P-N-C；
  Stage3 冻结 150 epoch；配对 R@10 95% CI 下界>0；#339 四档 + 无直接边有共同邻居；逐步 beam 分档。
- 本轮改动范围: `TIGER_2018_nbrvec_rq`（neighbors.py + trainer 接线 + 机制测试）、`results/research/issue350/`。
