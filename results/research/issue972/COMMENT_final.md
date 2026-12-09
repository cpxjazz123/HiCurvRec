## #972 完成:PASS(第一段,禁训)

- 从冻结 `graphcoord/TIGER_2018_graphffl_rq` 逐文件复制(16 源 + 7 新增);`model/*.py`、`graphffl.py`、
  `graphcoord.py` 逐字节一致;未从 v37/v38/v39/#683/v23/_archive/已关闭候选复制文件。
- 机制:v37 核作用于有向 FFL 边 → `A_k = out + out^T` → `D^-1/2` + `S+0.5S²` + SVD32。
- target sha `e7e75f94645c5cef…`,digest `2274886ff0b886db…`;
  valid/edges/asym **`7432 / 136034 / 0`**(edges 与冻结 `A` 的 nnz 相同);
  核 min/q50/max/mean `0.820345/0.949840/1.195005/0.965694`。
- **effective rank `31.226868619` > 10**,接近冻结 `31.100766251`;
  有向 v37 为 `4.240253` → #971 的根因诊断得到验证。
- `g=0` 与冻结 builder 逐位相等(含 `content_digest`);对称性 `(a_k-a_k^T).nnz==0`;核统计与 v37 一致。
- 验证:全量 **52 passed**、6/6 变异、CPU gloo `world=4`、单卡 CUDA `CUDA_OK`、容量守卫 3 passed。
- **未启动 Stage2/SID/Stage3/Stage4**。建议第二段单卡 global 4096,判定线 `S_single=2,079`
  (baseline `2,049`,span 283)。证据:`results/research/issue972/`。关闭 #972。
