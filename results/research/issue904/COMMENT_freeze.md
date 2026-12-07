## 验收清单冻结(#904 第一段)

- Issue body sha256: `c0cb684a5ebfdfc5060c32f1d420b906956f19b91c33687764543467e49aa52e`。
- `INFRA_MODE = FROZEN`;本段只做机制实施与只读/DDP smoke,**严禁任何 Stage2/SID/Stage3/Stage4 训练**。
- 复制起点 `stage2_RQ-VAE/graphcoord/TIGER_2018_graphwedge_rq`(逐文件);`model/*.py` 必须零 diff。
- 机制:`v28` 的 `1-r` 非负模长评分 + 稳峰强阻尼饱和:`cp=1.85+0.35·tanh(aniso)`,
  `cn=2.60+1.60·nm`,`amp=cp·tanh(max(u,0)/cp)+cn·tanh(min(u,0)/cn)`,`K=exp(clip(gain·amp,-50,50))`;
  `sum(|c|)==0`/`gain==0` → `K≡1` 逐位等价。
- 硬约束:禁 `beh`、无全图共现扩散坐标、`c` 不来自图曲率/度数/Jaccard、无模体分支、无固定曲率、无 `K_-·K_+`。

C1 复制/SHA/零 diff;C2 公式与退化;C3 全量单测;C4 world_size=4 DDP smoke;C5 目标构建+核权审计。
