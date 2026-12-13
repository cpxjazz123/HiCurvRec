## 结论:UNSTABLE

| 项 | 值 |
|---|---:|
| active items / edges | 2,052 / 3,578 |
| `eta` | 59.359652 |
| graph `rho(cut, degree)` | 0.051238 |
| reassigned fraction | **0.515107** |
| cut reduction | 0.558508 |
| global shuffle cut reduction | 0.532488 |
| degree-matched cut reduction | 0.489140 |
| advantage | 0.026020 |
| Jaccard (global / degree-matched) | 0.763423 / 0.859279 |

- 预注册上界 `reassigned <= 0.10` **未通过**(51.51%);度匹配 Jaccard `0.859 > 0.8` 也未通过。
- 曲率降幅主要来自一般非均匀割重排,不是可辨识的曲率信号。
- 全树 **72 passed**;v59 单测 **8 passed**;`eta=0`/零曲率逐位回退通过。
- `model/utils.py` 仅加 `random_state=42`;其余 3/4 字节一致;target 逐位未动;L2/L3 未改。
- 未运行 Stage2/SID/Stage3/Stage4/R2/replay/training;不调 `eta`/`clip`/capacity/阈值,不重跑。
