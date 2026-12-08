# Issue #955 REPORT — graphrecip v36: k=64 目标坐标系对齐(禁训)

## 结论

**PASS(第一段)**。0.932 的 Procrustes 来自 k 与退化子空间处理:v23 的 top-32 谱在
rank 4–31 形成 28 维近退化组,k=32 `svds` 的基任意旋转;v23 用 k=64 + `DEGENERATE_RTOL`
规范化后再截断,得到固定基。v36 只改目标构造:

- **Procrustes(v36, v23) = `1.13e-13`**,valid/edges `2,052/7,156` 相同,top5 谱相同;
- raw 最大差 `4.24e-13`(独立 SVD 运行的 float64 数值级,低于 float32 ulp);
- v36 目标 sha `aa6e5925…`,digest `2bc00334…`(digest 绑定标量元数据,故与 v23 不同);
- 零曲率 `g=0` 路径使用 **k=64 `k64_coords.build_arrays`**(`DEGENERATE_RTOL=0.01`);
  与 v23 k=64 build 在 float32 精度内一致,逐位相等在独立 SVD 运行间不可达。

## 身份

| 项 | 值 |
|---|---|
| 新树 | `stage2_RQ-VAE/TIGER_2018_graphrecip_geokernel_v36_rq` |
| 复制源 | `graphcoord/TIGER_2018_graphrecip_rq`(16→26:15 恰同、1 修改、10 新增) |
| `model/*.py` | 4/4 逐字节一致 |
| `graphcoord.py` | 与冻结基线逐字节一致(`1bed2b3f…`) |
| 关闭候选文件 | 未保留(`closed_candidate_files_retained=[]`) |
| 核 | 沿用 v35/v23 形状,逐位相同 |

## 验证

| 项 | 结果 |
|---|---|
| 机制+变异+守卫 | 29 passed(6 变异) |
| 全量 | **64 passed** |
| 零曲率 | 与 v36 k64 `build_arrays` 逐位相等(含 `content_digest`) |
| k=32/k=64 切换 | `svd_k=16`(rank=4,n=6),`DEGENERATE_RTOL=0.01` |
| CPU gloo DDP | `DDP_OK world=4` |
| 单卡 CUDA | `CUDA_OK`(A100-40GB) |

## 范围

未启动 Stage2/SID/Stage3/Stage4;未训练;无双核/模体分支/#604/beh/图曲率。
第二段须先跑 k=64 欧氏基线对照(见 issue 预登记)。
