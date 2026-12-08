## 验收清单冻结(#906 第一段)

- Issue body sha256: `108bf443911978823ec9c2d10cfa205cf808ccd59a551d68f7ad1b04fbe1f813`。
- `INFRA_MODE = FROZEN`;本段只做机制实施与只读/DDP smoke,**严禁任何 Stage2/SID/Stage3/Stage4 训练**。
- 复制起点 `stage2_RQ-VAE/graphcoord/TIGER_2018_graphm4_rq`(逐文件);`model/*.py` 必须零 diff。
- 机制:`score/caps/amplitude/kernel_value` 与 graphwedge v28(`7e5d0decac`)逐位一致;仅绑定 graphm4
  自身冻结流形标定(issue553, sha `b04467a7…`, gain `0.1163752…`)与 `graphm4.square_motif_adjacency`。
- 硬约束:禁 `beh`、无全图共现扩散坐标、`c` 不来自图曲率/度数/Jaccard、无模体分支、无固定曲率、无 `K_-·K_+`。

C1 复制/SHA/零 diff;C2 公式与逐位一致;C3 全量单测;C4 world_size=4 DDP smoke;C5 目标构建(只读)。
