## 验收清单冻结（#903 第二段全链）

- Issue body sha256: `f525620cd4b9b0391748fc1fffa0fc78338c24cf706496b52c3bd31404c54797`；锁定 SHA `5d20730d4e`，
  目标树工作树零 diff；启动时 4 张卡空闲。
- `INFRA_MODE = FROZEN`；本 Issue 授权单次完整 Stage2（1000 epochs）+ Stage3（150 epochs），无消融/调参/多种子。
- 锁定文件禁改：`geokernel_v29_wedge.py`、`curvdiff_v29.py`、`zero_diag_v29.py`、`graphcoord.py`、`graphwedge.py`、`model/*.py`。

清单 `C1..C7`：C1 目标坐标+核权审计；C2 Stage2 4 卡全链+四 rank 日志+SID 指标；C3 准入 `allow`；
C4 Stage3 4 卡 150 epochs+in-test trace 全套；C5 Stage4 PASS/archive_ready/issues=[]+R2；
C6 24,772 行对照（2,451/2,497/2,537/2,573/2,611/2,610/2,093/2,550/2,566）；C7 锁 SHA/协议审计。
