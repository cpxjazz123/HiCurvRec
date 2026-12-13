转场授权文档已交付(未执行 ceiling,未训练):

- 机器契约 `CONTRACT.json`:冻结 checkpoint `e9d01a7f...`、SID `221404d6...`、graph `775f99b7...`、24,772 queries、beam 20、Phase1 full `2,136`。
- ceiling gate:`headroom >= 300` 且 `hits@20 > 2,136`;否则关闭曲率线并转图构造/新表示。
- rerank 契约:带符号 `F_orth` 的 Borda 秩先验;禁用 `|F|` 度代理、带符号指数、可扫描标量;对照为 Phase1 无重排 + 度匹配置换(3 seeds × 200);通过条件 `full > 2,136`、margin `>=8`、pooled `p<0.05`。
- `validate_contract.py` **28/28**;`ceiling_precheck.py --validate-only` 返回 `AWAITING_AUTHORIZATION`,不跑 inference;ceiling 逻辑单测 **2 passed**。
- `PAIRSWAP_PRIOR.json` 的 `"issue": 1143` 元数据瑕疵已记录(冻结证据不改动);消费方应按路径/schema 读取。
- 未运行 Stage2/SID/Stage3/Stage4/R2/replay/training;未改 target/SID;未新建 Stage2 目录。
