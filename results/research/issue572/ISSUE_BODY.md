## 规则 B 白盒代码审计实锤：`#570 RicciSignedKernelRQ` 存在 2 处确凿数学实现缺陷

对 `#570`（`6ee6ad708e`，`graphwedge` `2,563` / `+112`、`graphm3` `2,173` / `−295`）的 `riccikernel.py` 与 `riccikernel_m3.py` 进行逐行白盒审计，实锤 **2 处共同存在于两端代码中的数学公式实现缺陷**。按「先审后进」规则 B，**不开新机制 Issue，立即立项修复 `#570` 这 2 处实现缺陷并在完整六段链路下复验阶段一双闸门（先 `graphwedge` 闸门 A，达标后零手改 `graphm3` 闸门 B）**。

---

### 缺陷清单（附精确文件行号与实证证据）

#### 缺陷 1：正曲率块乘积测地距离 $D_+(u, v)$ 漏掉平方 `** 2`
- **位置**：
  - `stage2_RQ-VAE/TIGER_2018_graphwedge_riccisigned_rq/riccikernel.py` L144 与 L205
  - `stage2_RQ-VAE/TIGER_2018_graphm3_riccisigned_rq/riccikernel_m3.py` L144 与 L205
- **错误实现**：
  ```python
  # blocks[:, k] 存储的是未平方的块测地距离 d_k = CD.block_distance(...)
  d_pos = np.sqrt(np.maximum(blocks[:, positive_mask].sum(axis=1), 0.0))
  ```
  实际错算成了 $\sqrt{\sum_{k:c_k^*>0} d_k}$ 而非设计定义的 $D_+(u,v) = \sqrt{\sum_{k:c_k^*>0} d_k^2(u,v)}$！
- **铁证**：在 `graphm3_target_identity.json` 中，4/4 块全为正曲率（`positive_mask = [True, True, True, True]`），理论上必须满足 $D_+ \equiv D_{c^*}$ 即 `positive_sigma_fine == sigma_fine == 0.6581`，但实际输出 `positive_sigma_fine = 1.1174`（误差近 2 倍！）。
- **精确修复**：
  ```python
  d_pos = np.sqrt(np.maximum((blocks[:, positive_mask] ** 2).sum(axis=1), 0.0))
  ```

#### 缺陷 2：正曲率凝聚核 $K_{uv}^{(\text{sph})}$ 的指数项错误乘入了 `-beta`
- **位置**：
  - `stage2_RQ-VAE/TIGER_2018_graphwedge_riccisigned_rq/riccikernel.py` L86–96
  - `stage2_RQ-VAE/TIGER_2018_graphm3_riccisigned_rq/riccikernel_m3.py` L86–96
- **错误实现**：
  `_kernel_pair` 同时服务于 `lower_one=False`（$K_{uv}^{(\text{hyp})}$）与 `lower_one=True`（$K_{uv}^{(\text{sph})}$），在 L91–92 一律写了：
  ```python
  e_coarse = np.maximum(-beta * d * d / (2.0 * coarse * coarse), MAX_EXPONENT)
  e_fine = np.maximum(-beta * d * d / (2.0 * fine * fine), MAX_EXPONENT)
  ```
  把 $\beta_+$ 错误乘进了 $K_{uv}^{(\text{sph})}$ 的指数项中！
- **铁证**：设计公式明确规定：
  - $K_{uv}^{(\text{hyp})} = \frac{1}{2}\exp\!\left(-\beta_- \frac{D_{c^*}^2}{2\sigma_{50}^2}\right) + \frac{1}{2}\exp\!\left(-\beta_- \frac{D_{c^*}^2}{2\sigma_{25}^2}\right)$（指数**含** $\beta_-$）；
  - $K_{uv}^{(\text{sph})} = 1 + \beta_+ \cdot \left[\frac{1}{2}\exp\!\left(-\frac{D_+^2}{2\sigma_{+,50}^2}\right) + \frac{1}{2}\exp\!\left(-\frac{D_+^2}{2\sigma_{+,25}^2}\right)\right]$（指数**不含** $\beta_+$，仅外侧乘 $\beta_+$）。
  在 `graphm3` 中误乘 $\beta_+ = 0.0952$ 将高斯指数衰减压平了 **10.5 倍**，导致 `K_sph ∈ [1.0788, 1.0947]`（近乎常数值，完全丧失正曲率短边凝聚与长边分离的对比度）。
- **精确修复**：
  ```python
  def _kernel_pair(d, beta: float, sigmas: tuple[float, float], *, lower_one: bool) -> np.ndarray:
      d = np.asarray(d, dtype=np.float64)
      if beta == 0.0:
          return np.ones_like(d)
      fine, coarse = float(sigmas[0]), float(sigmas[1])
      scale = 1.0 if lower_one else float(beta)
      e_coarse = np.maximum(-scale * d * d / (2.0 * coarse * coarse), MAX_EXPONENT)
      e_fine = np.maximum(-scale * d * d / (2.0 * fine * fine), MAX_EXPONENT)
      value = 0.5 * np.exp(e_coarse) + 0.5 * np.exp(e_fine)
      if lower_one:
          return 1.0 + float(beta) * value
      return np.maximum(value, MIN_KERNEL_WEIGHT)
  ```

---

## 路径规范与执行顺序（阶段一双闸门复验）
- **第一步（闸门 A：`graphwedge` 修复版）**：
  - 复制起点：`/home/wlia0047/ar57/wenyu/GeneRec/stage2_RQ-VAE/graphcoord/TIGER_2018_graphwedge_rq`（仓库 `stage2_RQ-VAE/graphcoord/TIGER_2018_graphwedge_rq`）
  - 独立候选目录：`/home/wlia0047/ar57/wenyu/GeneRec/stage2_RQ-VAE/TIGER_2018_graphwedge_riccisigned_v2_rq`（仓库 `stage2_RQ-VAE/TIGER_2018_graphwedge_riccisigned_v2_rq`）
  - 仅修复上述 2 处数学实现缺陷，不改任何超参或机制定义；通关门槛 `≥ 2,481`（`≥ +30` vs `#501 graphwedge` `2,451`）。
- **第二步（闸门 B：`graphm3` 零手改修复复验 — 仅当第一步通过 `≥ 2,481` 时执行）**：
  - 复制起点：`/home/wlia0047/ar57/wenyu/GeneRec/stage2_RQ-VAE/graphcoord/TIGER_2018_graphm3_rq`（仓库 `stage2_RQ-VAE/graphcoord/TIGER_2018_graphm3_rq`）
  - 独立候选目录：`/home/wlia0047/ar57/wenyu/GeneRec/stage2_RQ-VAE/TIGER_2018_graphm3_riccisigned_v2_rq`（仓库 `stage2_RQ-VAE/TIGER_2018_graphm3_riccisigned_v2_rq`）
  - 保持完全相同的修复版代码与公式（零手改），通关门槛 `≥ 2,468`（相对 `#488 graphm3` 无负效果）。
- **硬禁止**：严禁修改任何既有基线或 `#570` 历史归档目录；严禁使用 `beh` 行为监督；严禁写死固定曲率；完全移除普通全图扩散坐标；不做重复运行/多种子/消融/置换/重训参照。

---

## 完整六段验收链路（全部完成方可关闭）

1. **实现与专项回归单测**：
   - 登记基线 Git SHA、复制清单与逐文件哈希（`PROVENANCE.json`）、冻结输入 SHA；保持 `model/`、`graphcoord.py`、模体构建文件与对应基线字节一致，携带 `target_identity.json` sidecar。
   - **必加回归单测（针对 2 处缺陷）**：
     - **正曲率 L2 范数恒等单测**：当 4/4 块全正曲率时，断言 `np.allclose(d_pos, full, atol=1e-10)` 且 `positive_sigma_fine == sigma_fine`、`positive_sigma_coarse == sigma_coarse`；
     - **正曲率凝聚核解析精确单测**：构造 `d = [0.0, sigma_coarse, 3*sigma_coarse]`、`beta_plus = 0.1`，断言 `K_sph` 严格等于 `1 + beta_plus * (0.5*exp(-d^2/(2*sigma_c^2)) + 0.5*exp(-d^2/(2*sigma_f^2)))`（误差 `< 1e-12`，指数不含 `beta_plus`）；
     - 零曲率严格退化单测（$c^*=0 \implies K \equiv 1$）、纯正曲率边权 `>= 1.0` 单测、几何恒等式、`gradcheck < 1e-5`、同度拓扑对照、零权重等价、Mutation 测试、真实 `world_size=4` DDP smoke。
2. **Stage2**：四卡单机 DDP、`world_size=4`、1024/rank、梯度累积 1、有效 global batch 4096、1000 epochs、seed 42、所有 KMeans 显式 `random_state=42`。导出 SID 并报告 SID SHA、三层碰撞率、逐层码字占用、P/N/C、`l1_hard_er`、`quant_error`、`effective_rank` 以及核统计量（核验 `graphm3` 上 `positive_sigma_fine == sigma_fine` 且 `K_sph` 恢复完整动态范围）。
3. **SID 准入**：跑既有准入闸门并给出 `allow=true` 与全部数值；被拒绝即停止。
4. **Stage3**：T5 同一架构、四卡、150 epochs、seed 42、beam 20；同一次运行采集逐步 beam，禁止 replay；产出 `predictions/`、`decode_trace.npz`、`decode_trace_table.csv`、`meta.json`。
5. **Stage4**：通过 `tools/stage4` 审计，`verdict=PASS`、`archive_ready=true`、`issues=[]`。
6. **报告与双闸门判定**：
   - 同一 24,772 测试行上报告 Recall@10 相对对应欧氏模体基线、`#570`、`base_rq`（`2,093`）、`R2 163`（`2,550`）、`R2 123`（`2,566`）的配对差与行级互换、L1/L2/L3/4th 首失分解、条件 `L2|L1` 与 `L3|L2`、`er` 与曲率核审计量；
   - 仅当 `graphwedge ≥ 2,481` 且 `graphm3 ≥ 2,468` 同时通过，才正式解锁阶段二（`graphm4` / `graphffl`）。

