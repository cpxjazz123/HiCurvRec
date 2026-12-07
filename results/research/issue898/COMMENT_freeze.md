## 验收清单冻结（#898 第二段全链）

- Issue body sha256: `e50379216e7557707136e7319f34985e8e883677aa8d70bdec6af03884abe082`；锁定 SHA `c564e27248`，目标树工作树零 diff，HEAD 包含该提交；启动时 4 张卡空闲。
- `INFRA_MODE = FROZEN`；本 Issue 授权单次完整 Stage2（1000 epochs）+ Stage3（150 epochs），无消融/调参/多种子。
- 锁定文件禁改：`geokernel_v27_wedge.py`、`curvdiff_v27.py`、`zero_diag_v27.py`、`graphcoord.py`、`graphwedge.py`、`model/*.py`。

清单 `C1..C7`：C1 目标坐标 + 核权审计；C2 Stage2 4 卡全链 + 四 rank 日志 + SID 指标；
C3 既有准入闸门 `allow`；C4 Stage3 4 卡 150 epochs + in-test trace 全套；C5 Stage4 PASS/archive_ready/issues=[] + R2；
C6 24,772 行对照报告（2,451 / 2,497 / 2,611 / 2,610 / 2,093 / 2,550 / 2,566）；C7 锁 SHA/协议审计。
