# CLAUDE.md — 当前仓库执行规则

> 本文件是仓库唯一的执行规则。**规则编号保持稳定**：源码注释与报告会引用 `§19b0`、`§68`、`§89` 这类编号，
> 因此不重排、不重新编号。已失去代码支撑的条款不进正文，统一列在 **附录 A**,并注明废止原因与可追溯的
> git 提交。正文描述的是 **2026-12-10** 的代码现状。
>
> 目录:§0 现状 · §1 仓库边界 · §2 解释器 · §3 数据与产物 · §3a 基础设施资产位置 · §4 训练预算与机制范围 ·
> §5 准入与验证 · §6 R2 归档 · §7 Git 与交付 · §8 MCP 运维 · §9 GPU 授权 · §10 指标与配对 · §11 工程不变量 ·
> §12 临时文件 · §13 提交预检 · §14–§17 Stage3/归档 · §18 确定性门禁与轻量 test · 附录 A 已废止条款

## 0. 现状一览(2026-12-10)

| 项 | 现状 |
|---|---|
| 正式入口 | 训练:`stage2_RQ-VAE/<ARM>/train_rqvae.py`(十机制复现为 `stage2_RQ-VAE/reproduce/<ARM>/train_rqvae.py`)→ `tools/research/stage2/launcher.py::launch`(四卡、端口 50202);Stage3:`stage3_T5Train/train_HG-Rec.py`(端口 50201) |
| MCP 服务 | 四个:`stage2`(`tools/stage2/server.py` → `stage2_start/status/stop` + `stage2_determinism_phase_a`)、`stage3`(`tools/stage3/server.py` → `stage3_start/status`)、`stage4`(`tools/stage4/server.py` → `stage4_audit`,只读检查所有 Stage3 产物)、`genrec`(`tools/genrec-mcp/server.py` → `verification_check`) |
| 确定性 | MCP 子进程默认 `GENREC_DETERMINISTIC=1`;Stage2/Stage3 正式 Popen **之前**跑确定性门禁(§102),失败即 `refused`/`started:false`,不启动训练 |
| 轻量 test | `GENREC_COUNT_ONLY=1` 只写 `test_final.json` 的 `layer_hits`,不写 predictions/shard/派生表/manifest、不 merge、不 replay、不进 R2(§103) |
| `tools/research/` | 只保留启动与准入内核(§94),没有轮次、Agent、差分与科学分析模块 |
| 数据 | **Amazon-2018 Instruments(当前输入)**:`results/stage0_build_parquet_2018/`(items 9,922;train 131,837;valid/test 24,772 用户)+ `stage1_GeneEmbedding/output_2018/sentence_t5.npy`(9,922×768)。2023 版资产保留在 `stage0_build_parquet/` 与 `output/` 供历史臂复现 |
| 活跃臂 | `stage2_RQ-VAE/TIGER_2018_rq`(2018 SID 构建源:r48k2 转录 + 单卡四卡梯度累积 + 行为对比监督;EPOCHS=1000,RAMP_START_EPOCH=500;三码碰撞率 0.0432) |
| Stage3 模型 | 自定义轻量 T5(`T5Config` 随机初始化,**6 层 encoder / 4 层 decoder**,d=128、FFN=1024、6 头,5.48M 参数;非预训练权重) |
| Stage3 推理栈 | 向量化 SID beam search(`stage3_T5Train/sid_beam_search.py`,与 `generate()` 逐 token 一致,实测 0.1–0.15 s/批 vs 7.5–7.9 s);GPU 商品映射/过滤(`gpu_selection.py`,与旧逐用户循环 200 组随机用例一致);warm-fork daemon(`tools/stage3/warm_daemon.py`,冷启动 42 s vs ~5 min)。确定性基线 `compile=False`、infer batch 512;严格模式训练 compile 约 18.6 冷 / 15.6 暖 s/epoch,且数值路径与 eager 不同,不作默认(§104) |
| 冻结基线 | **`stage2_RQ-VAE/baseline/TIGER_2018_beh_rq`(只读,新臂唯一复制来源;2018 欧氏行为对比臂,R@10 0.1036)**+ `baseline/TIGER_2018_base_rq`(纯基线参照,R@10 0.0845) |
| **Infra 资产** | **`assets/`**(仓库根):全量截面曲率 `v4-full-sectional-248` = 28,391,948 行三元组表(13 shard)+ 逐商品曲率分布 + 逐节点精确距离直方图 + 节点矩 + 查询索引 + `manifest.json`(62 项)+ `coverage.json`。详见 §3a |

## 1. 仓库边界

1. Stage2 仅使用冻结基线树(`stage2_RQ-VAE/baseline/TIGER_2018_beh_rq`)或由其派生、单独命名且通过本轮准入的候选树。
2. Stage3 只使用 `stage3_T5Train/train_HG-Rec.py` 作为正式训练入口。
3. 机制专属测试放在候选树的 `tests/` 与 `tools/research/verification/`(后者保留 `admission.py` 与
   `run_suites.py`);**训练与状态查询**走 `tools/stage2/server.py`、`tools/stage3/server.py`,验证走
   `tools/genrec-mcp/server.py`。
4. 新工具放在 `tools/` 下独立子目录。`tools/research/` 不再接收新模块,它的保留清单见 §94。
5. 禁止引用或恢复已清理的研究控制器、旧机制树、旧结果路径和历史任务队列。

## 2. 解释器与配置

6. Stage0、Stage1 和 Stage3 使用 `/home/wlia0047/ar57_scratch/wenyu/genrec_env/bin/python3.10`。
7. Stage2 和机制专属测试使用 `/home/wlia0047/ar57_scratch/wenyu/genrec_env_v2/bin/python3.9`。
8. MCP Server 使用仅依赖标准库的系统 `python3`。
9. 项目超参数、路径和运行模式只能在源码常量中修改,禁止通过命令行参数或环境变量覆写。
10. 项目训练与研究入口默认无参运行;只有内部测试执行器可以使用必要的执行参数(临时文件位置见 §86)。

## 3. 数据与产物

11. Stage0 输出目录按数据集版本化:`results/stage0_build_parquet_2018/`(当前输入,构建脚本 `stage0_build_parquet/build_2018.py`);2023 版在 `results/stage0_build_parquet/` 保留供复现。每个目录只写 `items.parquet`、`train.parquet`、`valid.parquet` 和 `test.parquet`。
12. Stage1 产物按数据集版本化:`stage1_GeneEmbedding/output_2018/`(当前输入,`generate_item_embedding.py` 默认);2023 版在 `output/` 保留。
13. Stage2 模型、SID 与导出文件固定放在 `results/stage2_RQ-VAE/<ARM>/`,不得写入 Stage2 源码树。
14. Stage3 日志和模型产物固定放在 `results/stage3_T5Train/<RQVAE_VARIANT>/`,且目录名必须与 Stage2 臂同名。
15. #117 的研究状态与证据仅写入 `results/research/issue117/`,不得污染正式训练目录。
16. 构建商品 SID 的行为监督只允许使用训练划分中合法可见的交互,禁止读取验证或测试阶段的未来行为。
17. 同一商品在不同用户、批次或推理请求中必须使用相同的全局 Semantic ID。

## 3a. 基础设施资产位置(2026-11-24 owner 指令)

17a. **所有 Infra(基础设施)资产统一存放在仓库根的 `assets/`**,不再按 issue 号分目录。当前 `assets/` 的内容:

| 文件/目录 | 内容 |
|---|---|
| `assets/shards/shard_000..012.npz` | **全量截面曲率三元组表**:28,391,948 行(中心 m、邻居对 b<c、`g(b,c)²`、曲率、有效参考数、有效掩码、无效原因、有向 3 节点结构类) |
| `assets/item_summary.npz` | 逐商品曲率分布:三元组总数/有效无效数/正零负计数与比例/均值/方差/极值/分位数/缺失原因 |
| `assets/distance_histogram.npz` | 逐节点**精确距离直方图**(无损中间量;`S1`/`S2`/偏心距/分量大小全部由它重算) |
| `assets/node_moments.npz` | 逐节点 `S1`/`S2`/偏心距/分量 id 与大小/入出互惠度 |
| `assets/index.npz` | 查询索引:item → (shard, start, count)、shard 名、总行数、逐结构类计数、逐中心期望行数 |
| `assets/manifest.json` | **唯一索引**:62 项,每项含路径、用途(`training`/`evaluation`/`description`)、schema、字节、sha256、来源、生成命令;另含输入哈希、源码哈希、commit、耗时与存储成本 |
| `assets/coverage.json` | 覆盖率、采样声明(4 节点 graphlet 仍为抽样)、shard 清单、运行时与存储成本 |
| `assets/train/` | 可见有向图 forward/reverse/undirected + item-id 映射 |
| `assets/README.md` | 内容说明与读取示例 |

17b. `assets/` 与 `results/research/issue248/assets/` 的文件**逐字节一致**(同一 sha256);后者是 canonical 构建位置,
`assets/` 是对外读取位置,manifest 用 `path` 指向 `assets/`、`copy_of` 指向 canonical、`canonical_root`/`copy_root` 标明两者。
17c. 读取入口:`tools/graph_infra/full_assets.py::FullAssets`(按商品 / 按三元组 / 按结构类查询)与
`tools/graph_infra/interfaces_v4.py`(`TrainingView` 拒读 `evaluation` 资产,`EvaluationView` 只服务 strict bank)。
17d. **禁止重建、覆盖或手工改写 `assets/` 中的二进制**;需要新版本时写入新目录并更新 manifest。禁止把资产
只放在临时目录或机器缓存(§86)。
17e. `assets/` 下的二进制(`.npz`/`.npy`)按 §92 不入库,只提交 `README.md`、`manifest.json`、`coverage.json`;
资产实体保存在共享卷上,`assets/manifest.json` 记录每个文件的 sha256 供核验。
17f. 评估资产(strict bank、held-out support、用户划分)留在冻结的 `results/research/infra246/assets/` 中并按哈希引用,
**不复制进 `assets/`**,以保持训练侧与评估侧隔离。

## 4. 训练预算与机制范围

18. Stage2 训练预算由 `tools/research/stage2/contract.py::FROZEN["epochs"]` 唯一定义:2026-11-29 owner 指令改为 **1000 epochs**(原 3000,随 2018 数据集切换);禁止重新加入基于训练损失或验证指标的提前停止。
19. **机制范围门(Issue #121,文本仍有效)**:新机制必须是**训练只行为信号**与**显式曲线运算**在同一条
    连通计算通路上的耦合,去掉任一侧核心计算即改变;仅行为后缀、仅把欧氏距离换成双曲距离、两个互不相干的
    损失、继承但未使用的双曲代码都判 OUT_OF_SCOPE。提案必须写清:行为信号与算法、曲线运算与作用位置、
    耦合通路与方程、三个开关(行为关/曲线关/both-on)的定义、最小可实现规格。自动范围闸门
    (`rounds/scope.py`)已随轮次删除,改由人工按本节文本判定。
19b0. **源码中禁止绝对路径**:`stage2_RQ-VAE/` 下所有 trainer(含冻结基线)不得出现 `/home/...`、`/fs04/...`、
    `/tmp/...` 字面量,也不得用 `Path(__file__).parents[N]` 数父目录;仓库根由"向上查找含 `stage2_RQ-VAE/`
    的目录"推导,产物写在 `REPO_ROOT/"results"/"stage2_RQ-VAE"/ARM_NAME`,`ARM_NAME` 为单一常量。
19b. **基线固定为冻结树**:每次新机制的**唯一**起点是 `stage2_RQ-VAE/baseline/TIGER_2018_beh_rq`,不继承上一轮实现;
    每个候选新建独立副本,只允许改写 `ARM_NAME` 一个常量,其余源码逐文件一致;副本的输出目录不得与基线或
    其他候选冲突。解析实现见 `tools/research/rounds/baseline.py::baseline_path`(源缺失即失败关闭)。
19d0. **Stage2 派发用冻结配方**:一个候选独占 4 张卡(`world_size=4`、全局 batch 4096、seed 42、1000 epoch);
    禁止为了并发把候选钉在单卡上改变全局 batch。并发只在显式标注"不可比"时作为诊断使用。
19d0b. **Stage2 可并行**:多个 Stage2 候选不必串行,按显存与主机 GPU 数决定并发度;该规则只覆盖 Stage2——
    Stage3 仍按全局单例守卫串行,每臂独占整卡。
19d0c. **多个待训机制必须并行**:已过闸的臂一次全部派发,禁止排队一个一个跑;并行不改变上述优化配方。
19g. **实验政策(硬性)**:一个候选**只跑一次**正式训练(冻结预算:1000 epoch 四卡 + 冻结 Stage3 协议,无早停)。
    **不做消融**——三个开关必须存在于代码且有廉价接线检查,但不训练关闭开关的臂;**不做调参**——权重、clip 界、
    温度等常量必须可推导,不允许试值挑选;**永远不对同一机制跑多个 seed**(2026-11-29 owner 指令;包括正式训练、
    对照、诊断与消融的一切重复运行)——单次运行即定论,不得以"估计噪声"为由对同一机制换 seed 重跑。
    行为类诊断指标只记录、不作准入门槛;Stage3 `test_R@10` 是最终判断。
    **对比与结论只允许使用 2018 数据集**(2026-11-29 owner 指令):禁止以 2023 数据集作为对照、复现或外推证据;
    2023 资产只保留历史追溯用途,不再参与任何新实验的判定。
19h. **Sinkhorn 均衡分配不可替换**:基线一级分配是 Sinkhorn 均衡分配,机制的创新必须**进入其代价矩阵**,
    分配规则本身仍是基线的;用普通 `argmin` 取代均衡分配即 OUT_OF_SCOPE。实测代价:一轮 `argmin` 变体把
    256 个码用到 42 个、L3 碰撞 0.703(参照 0.065)。三处强制:范围文本、规格闸门
    (`evals.py::assignment-keeps-the-balancing`)、机器检查(`checks.py::check_assignment_rule`,现为诊断)。
20. 全新 Stage2 机制在正式训练前必须通过数学、梯度、DDP 和真实入口四类检查(实现方式见 §32b、§71)。
21. 梯度验证必须使用实际模型与训练 batch 检查参与训练的损失、梯度及参数更新,不得只检查合成张量。

## 5. Stage3、准入与验证

19f. **准入是机器检查的结论**:`stage2_start` 派发前执行 `tools/research/stage2/checks.py::run_all`,当前包含
    `check_entry`(真实入口跑通 1 epoch 并导出 SID)与 `check_behavior_graph`(§89b 行为图契约);`FAIL`、
    缺失或 `NOT_RUN` 一律禁止启动。其余检查(`check_constants`/`check_four_rank`/`check_encoder_gradient`/
    `check_assignment_rule`/`check_reference_agreement` 等)在 §87/§88 之后只作独立诊断。
19f0. **正式 run 前的确定性门禁(fail-closed)**:`stage2_worker_main` 在训练 Popen 前对冻结源码跑
    2×10-epoch probe;`stage3_start` 在正式 Popen 前跑 2×2-epoch probe。任一门禁失败即拒绝启动
    (Stage2 `status="refused"`、Stage3 `started:false`),不创建正式训练进程;PASS 才启动,并把
    `determinism_gate` 写入 status/receipt/state。默认确定性由 MCP env + `tools/research/determinism/
    sitecustomize.py` 提供;唯一 opt-out 是 `GENREC_ALLOW_NONDETERMINISTIC=1`,且必须醒目标注。详见 §102。
22. Stage3 固定使用 `NUM_EPOCHS=150`、`EVAL_INTERVAL=5`、`EVAL_START_EPOCH=75`、`EARLY_EVAL_EPOCHS=(25,50,75,100,125)`、`SEED=42`、`BEAM_SIZE=20`、`NO_EVAL=True` 和 `SKIP_TEST=False`。评估路径使用向量化 SID beam search(与 `generate()` token 级一致,禁止更改语义)与 GPU 商品映射。正式/归档 run 使用严格确定性模式(`GENREC_DETERMINISTIC=1`,训练 `compile=False`);`FAST=True + compile` 只允许显式吞吐用途,其结果不得与确定性基线比较(§104)。
23. Stage3 只能更换合法的 SID 输入路径、结果路径和变体标识,禁止修改冻结训练超参数或恢复 early-stop。
23a. **Stage3 启动前冻结 Stage2 结果目录**:`stage3_start` 前一次性完成 `archive_binding.json`、
    `stage2_metrics/<sid_sha256>.json` 及其他归档所需文件的生成;Stage3 运行期间禁止向 Stage2 结果的
    任何目录写入、改名或删除文件。Stage3 的 provenance 校验覆盖 Stage2 目录状态,运行中变更会在
    final test 阶段失败并作废整轮 150 epochs。
23b. **Stage3 启动前先做 Stage4/R2 前置检查**:正式 Stage3 前必须核对 Stage4 audit 的必需字段
    (至少 `stage3_checkpoint_sha256`、`stage3_world_size`、`stage3_completed_epochs`、
    `stage3_input_config`)与 R2 六件套的生成/归档契约(包括 `item_sids.json`、`rqvae_best.pth`、
    `recall.json`、`decode_trace.npz`、`decode_trace_table.csv`、Stage2 源码归档,以及 trace shard/
    manifest 的身份字段)。正式 Stage3 必须由当前 trainer 在同一次 final test 内直接产出全部字段；
    缺少字段即阻断启动或修复 trainer,不得等 150 epochs 跑完再发现 `MISSING` 或用运行后 finalize/
    重放补齐。
23c. **Stage3 使用当前新版 trainer,禁止解码重放**:正式 Stage3 只能使用当前仓库的
    `stage3_T5Train/train_HG-Rec.py`(`RECORD_DECODE_TRACE=True`,在 final test 内写
    `decode_trace.npz`、`decode_trace_shards/`、`decode_trace_manifest.json` 与
    `decode_trace_table.csv`);不得使用旧冻结 trainer 或 `tools/stage3/frozen_run.py` 作为正式入口。
    Stage3 完成后禁止运行 `results/research/issue139/decode_trace.py` 或任何其他独立解码重放来补 trace;
    R2 归档与 Stage4 审计必须直接使用 Stage3 内生成的 trace。缺少 trace/identity/`rank_mismatches=0`
    凭据时判 INCOMPLETE,修复 trainer 或重新运行,不得用重放补齐。
24. Stage2 的端口基数为 `50202`(逐臂叠加确定性偏移 `crc32(ARM)%1000`,保证并行臂互不抢绑定),Stage3 使用端口 `50201`。
25. 当前实验的最终采纳标准为 Stage3 的 `test_R@10 > 0.065`,不得自动套用已关闭研究 Issue 的旧指标门槛。
    (原 §19 的第二条"Stage3 启动不作任何准入检查"已并入 §89:现在只有一个硬门槛,即三码碰撞率。)
26. 每个新候选必须提供数学、梯度、DDP 和真实入口四套可执行测试,不得使用仅返回成功的占位用例。
28. 验证凭据必须绑定冻结数学提案、实际 Stage2 源码哈希、四套测试文件哈希与独立审查结论。
29. 正式训练启动前应重跑四套测试,任一失败、缺失或执行零用例即禁止启动;当前 `stage2_start` 只机器执行
    §19f 的两项,四套测试由人工或 `verification_check` 执行。
30. 正式 Stage2 仅允许调用 `stage2_start`(`tools/stage2/server.py`)或 `train_rqvae.py`(经 `launcher`),
    并在启动后完成一轮真实 Trainer smoke。
31. 旧研究框架的历史 admission 记录不得作为新机制的训练准入凭据。
32. 科研工具不得自行启动 GPU 作业;唯一启动路径是 `launcher.launch`(§68)。
32b. **TDD 是实现与修复的强制形式**:先写一个当前代码会失败的测试(红),再写实现使其通过(绿),最后按本轮
    代码变更的依赖闭包执行受影响测试;只有影响范围无法可靠确定时才跑候选树全量,并记录理由。
    禁止先写实现再补测试,也禁止同义反复的测试。修复缺陷同样先补复现测试。

## 6b. Stage3 完成后必须归档到 R2(2026-11-08 owner 指令;2026-12-02 改为六件套)

每次 Stage3 跑完,必须把该次结果所需的一切上传到 Cloudflare R2,缺一不可:①该次 Stage3 所用的 Stage2 源码
(`train_rqvae.py`、`model/`,打包为 `stage2_source.tar.gz`);②`item_sids.json`;③导出该 SID 的
`rqvae_best.pth`;④完整 Stage3 recall 记录(`test_final.json` 全部键值 + `HG_Rec.log` + `training_metrics.jsonl`);
⑤**解码过程历史记录** `decode_trace.npz`:由当前 Stage3 trainer 在同一次 final test 内直接记录同一测试总体的
逐样本解码轨迹(每步真实前缀的 vocab 排名、按步的 beam 存活/掉出、真实 SID 是否在最终 beam 内及其名次、
商品命中名次、强制真实 L1 的诊断命中),内嵌 `identity_json`(SID/checkpoint sha256、generation、beam、batch、
行数、R@10)与 `summary_json`(分阶段统计)。轨迹必须逐样本复现归档 `target_rank`(0 不匹配)才允许入档;
**禁止事后运行 `decode_trace.py` 或其他独立重放补齐**。缺少 in-test trace 时该次结果判 INCOMPLETE,重新运行
Stage3,不得用重放轨迹替代。
⑥**派生表** `decode_trace_table.csv`(或等价的小 CSV/npz):至少含
`global_row, hit, item_rank, L1_rank, L2_rank, L3_rank, L1_survived, L2_survived,
L3_survived, sid_in_final, sid_final_rank`,并附 `identity_json` 中的 checkpoint/SID SHA;
必须与同一 `decode_trace.npz` 同源生成。

实现:正式 Stage3 使用当前 `stage3_T5Train/train_HG-Rec.py`,在 final test 内生成 `decode_trace.npz`、
shard/manifest 与派生表(注:`GENREC_COUNT_ONLY=1` 只产生计数,不含上述 trace 六件套,永远不能归档或
用于 Stage4,见 §103);`results/research/issue139/upload_stage3.py <ARM>` 只负责归档,不生成轨迹;凭证从
仓库根 `r2_apikey` 读取(已 gitignore,禁止入库);rclone 通过环境变量配置。目标桶 `genrec`,第一层是 `01`、`02`……
编号,每个编号目录下只有五项:`<机制名>/`(Stage2 源码)、`item_sids.json`、`rqvae_best.pth`、`recall.json`、
`decode_trace.npz`、`decode_trace_table.csv`。编号与每个文件的
SHA-256 记在 `results/research/issue139/r2_ledger.json`。**只归档六件齐全的**,缺任一件不上传并在缺口统计里注明
原因;`upload_stage3.py` 默认要求 `test_final.json` 与 `decode_trace.npz` 同时存在,缺件即拒绝上传;`--generation` 用于
多代际臂指定确切 run,`--allow-binding-drift` 仅在基础设施源码在运行后漂移时重新认证并把逐文件漂移写入归档。
`r2_apikey` 的内容不得出现在任何日志、manifest 或提交中。缺少 in-test `decode_trace.npz` 时不得调用重放脚本补齐,
必须重新运行正式 Stage3。

## 7. Git 与交付

41. Git 远端只允许使用 `https://github.com/cpxjazz123/HiCurvRec.git`。
42. 当前开发只向 `main` 提交,不建立长期研究分支。
43. 每次迭代必须提交并成功推送到 GitHub 后才可声明完成。
43b. **分阶段提交(2026-11-30 owner 指令)**:每完成一个修改阶段(脚本、表、候选树、文档等),必须立即
    commit 并 push,不得积压到全部完成后再提交;阶段边界以一次可独立复核的改动为准。任何时候只要拿到
    Stage2、Stage3 或任何分析结果,也必须立即把结果记录 commit 并 push。
44. 禁止未经明确授权执行 `git push --force` 或 `git push --force-with-lease`。
45. 每次推送前必须核对远端地址,推送后必须确认本地 `main` 与远端 `main` 的 Commit SHA 一致。
46. **二进制产物不入库**:Stage2/Stage3 的 `.pth`/`.pt`/`.npy` 不提交(2026-11-01 起,LFS 配额原因);
    它们由入库的 `item_sids.json` 与一次 Stage2 重跑重建。`.gitattributes` 的 LFS 规则保留,不得再引入新的
    二进制提交。

## 8. MCP 运维(改了 `tools/` 源码后必须做)

52. MCP Server 是 harness(`omp`)拉起的 stdio 子进程,只 import 一次代码;改了 `tools/` 下的源码后,
    已在运行的进程仍是旧代码。当前有四个服务:`genrec`、`stage2`、`stage3`、`stage4`。
    52a. Stage2 服务当前暴露 `stage2_start/status/stop` 与 `stage2_determinism_phase_a`;后者用于手动
    2×10-epoch Phase A,正式门禁由 worker 自动执行(§102)。`tools/research/determinism/` 或 MCP 启动
    路径改动后,必须重载对应 server 并实测一次工具调用;新增/删除工具面时在终端 `/mcp reload`。
53. 重载方式:只对目标 server 子进程发 SIGTERM,harness 会按原命令行重新拉起(实测 3 秒内),新进程载入磁盘代码。
54. 定位与重载:

    ```bash
    OLD=$(pgrep -f 'genrec-mcp/server.py' | head -1)   # 或 tools/stage2|stage3/server.py
    ps -o pid,ppid,cmd -p "$OLD"                        # 父进程必须是 omp
    kill -TERM "$OLD"
    for i in $(seq 10); do sleep 3; NEW=$(pgrep -f 'genrec-mcp/server.py' | head -1); \
      [ -n "$NEW" ] && [ "$NEW" != "$OLD" ] && break; done
    pgrep -f 'genrec-mcp/server.py'
    ```

    **新增或删除 server** 时,单个进程重启不会重新发现 `.omp/mcp.json`;需要在终端执行 `/mcp reload`
    (disconnectAll → 重新发现 → 重绑工具),它不重启 omp、不丢上下文。
55. 禁止杀 `omp` 本体或它的 worker:那会连同本会话的上下文与工具挂载一起丢掉。
56. 重载后必须实测一次 MCP 工具调用(不是只看进程号变了),失败或旧行为即视为未生效。
57. 只有确认重载生效后,才可用 MCP 触发依赖新代码的行为;禁止绕过 MCP 直接调用内部函数推进流程。
58. 重载后 MCP 仍拒绝某请求时,那是规则在 fail-closed(例如源码已变、证据哈希对不上);应先修规则或重新
    生成证据,不得靠直接调用内部函数绕过。

## 9. GPU 任务授权(常设授权)

59. 所有者已给出**常设授权**:任何 GPU 任务(Stage2/Stage3 训练、四套测试里的真实 DDP 检验)可自行启动,
    不必逐次询问。
60. 该授权只替代"人工逐次批准",**不放宽任何机器闸门**:§19f 的机器检查必须通过,四套独立测试应真实执行并
    全部通过,source/test SHA 必须与冻结 manifest 一致,Stage3 冻结协议不得改动。
61. `tools/research/integrations/preflight.py` 错误文案中的 "explicit authorization" 指的也是这一层
    (该文件已随 §94 删除,语义保留)。
62. 授权不等于免除记录:每次 GPU 运行仍必须留下真实 run_id、Worker PID、实际模式、checkpoint 与评估工件;
    不得以"已获授权"为由伪造运行结果。

## 10. 指标记录与配对

63. **每个新 Stage2 候选在导出 `item_sids.json` 后、报告质量结论或启动 Stage3 前,必须持久化一份分层指标
    记录**:L1 Hard ER、L1 正/负前缀命中率(仅诊断)、不同二级前缀数、不同三码组合数、L3 Collision、
    L3 Refinement Gain(bits)、Conditional G3,并记录 SID 路径与 SHA-256、训练/验证输入路径与 SHA-256、口径、
    有效样本数、候选身份与输出位置;报告写在 `results/stage2_RQ-VAE/<ARM>/stage2_metrics/<sid_sha256>.json`,
    不得覆盖历史。记录必须在读取 Stage3 成绩前产生。**注意**:自动记录脚本
    (`tools/research/science/sid_layer_analysis.py`)已随 §94 删除,当前需手工复算或重写脚本;失败时标记缺失,
    不得虚构或填 0。
64. **科研审查的准入标准**:只审查冻结提案的数学类型与可定义域、同容量对照是否只差度量、是否使用验证/测试/
    未来行为或预测时用户上下文、损失与目标分布能否唯一复算、反证能否机械判定;提案必须同时注册 Stage3 行为
    检验(指标、方向、mixed/null 分类)。按 §19g 不做多种子实验。Stage2 只构建 SID、从不排序,不得以"Stage2
    指标无法自证 next-item 收益"阻断晋级;行为收益由 Stage3 `test_R@10` 判定。
64b. **SID–recall 配对的准入判据**:结论只在目录同名时成立(唯一等价形式是把 `/` 写成 `__`,大小写一致),
    否则标 `REJECTED_NAME` 并排除。配对表必须由可复算的审计脚本生成(历史脚本与表已不在仓库,新统计需重写并保留产物);关联键只能是
    `sid_sha256`,禁止按 variant 名关联;统计必须同时在 `VERIFIED` 子集与全表上重算并并列报告,并按 Stage2
    父系列报告来源构成(单系列 ≥90% 时只能支持同系列结论)。recall 引入 commit 与时间戳只作风险提示分层
    (`SAME_COMMIT`/`COMMITS_DIFFER`/`NOT_TRACKED`/`SID_AFTER_RECALL`),不是准入条件。

## 11. 工程不变量归框架(候选只改机制)

66. **候选只拥有机制**:可修改行为统计、双曲操作、分配规则、残差更新与新增损失,以及针对这些计算的测试;
    路径、结果目录、日志、SID 导出、GPU/DDP 启动、端口、冻结超参由框架拥有,候选不得自行实现或覆盖。
67. **路径与结果由 `tools/research/stage2/contract.py` 唯一决定**:仓库根用无歧义标记;一次运行绑定
    `results/stage2_RQ-VAE/_runs/<run_id>/<arm>/{src,result}` 的不可变源码快照与独立结果目录,新修订用新目录。
68. **启动只有一条路径**:四卡训练必须调用 `tools/research/stage2/launcher.py::launch`(端口 50202、
    `world_size=4`、cwd 为结果目录);候选源码出现 `--nproc_per_node=` 或 `--master_port=` 即不合格。
71. **准入前执行机器一致性检查**(`tools/research/stage2/checks.py`,按源码摘要缓存)。当前闸门只有
    `check_entry` 与 `check_behavior_graph`(§19f/§88/§89b),其余为诊断;`NOT_RUN` 不是通过。
    **每修好一种工程故障,必须留下一个能重现它的回归测试**(`tools/research/stage2/tests/`)。
72. **状态轮询的间隔上限**:监督长任务时单次等待不得超过 60 秒,拆成多次并每次报告进度;
    禁止把 `sleep N; 检查` 放后台作业再取回。轮询用 status 接口或直接读日志/产物文件。
73. **每个工程问题都必须留下对应的测试文件**:凡出现过的工程故障(集合通信、路径与导出、常量引用、DDP 启动、
    缓存与状态、MCP 重载等),必须新增一个能重现该故障形态的独立测试(含对检测器本身的自测),与修复同一次
    提交入库;已有测试覆盖同一形态时可扩展该文件。

## 12. 临时文件位置(2026-11-10 owner 指令)

86. **禁止在 `/tmp` 下放置任何脚本、数据或文件。** 临时脚本、日志、测试产物与中间数据只能放在仓库目录内
    (例如 `results/research/` 下的专门目录),用完自行清理;任何命令、日志或提交中都不得出现新的
    `/tmp/<name>` 产物路径。

## 13. 提交预检与大文件(2026-11-18)

91. **任何 `commit.draft()` 之前必须先运行 `python3 tools/commit_guard.py`。** draft 会构造 `HEAD → 工作区`
    的完整 diff(含未跟踪文件),`take()` 在 draft 之后才生效。guard 返回非零时,必须先把大文件加入
    `.gitignore`、移出工作区,或对确属证据的路径显式使用 `--max-paths/--max-lines` 并说明理由;不得忽略失败。
92. **`results/research/` 下的生成数据默认不入库**:`*.csv`、`*.tsv`、`*.micro`、`*.npy`、`*.npz`、`*.pth`、
    `*.pt`、`*.bin`、`*.h5`、`*.out`、`*.in` 已被整体忽略;需要入库的小型证据用 `!` 显式放行,
    大体积产物按 §6b 去 R2。
93. **不要用 `d.show()` 查看大 draft**:先 `d.print()` 看摘要,确认路径后再对小子集 `show()`。

## 14. Stage3 入场与行为图

87. **申报公式与代码的自动比对已从准入移除(2026-11-10)**:`check_reference_agreement` 不进 `run_all`;
    `reference_contract.json` 保留为文档,不阻断训练。
88. **Stage2 机器准入只保留真实入口与行为图**:`run_all` 只执行 `check_entry` 与 `check_behavior_graph`(§89b);
    其余检查(冻结常量、四卡、编码器梯度、分配规则、命名、集合通信)保留为独立诊断,不阻断训练。

89. **Stage3 入场:硬门槛只有三层码字碰撞率 < 0.4;量化误差与有效秩是强制记录并告警的诊断值**
    (2026-11-19 指令;2026-11-21 owner 把硬门槛从 0.10 放宽到 0.4)。门槛由
    `tools/stage3/server.py` 的 `stage3_start` 强制执行,逻辑在 `tools/research/stage2/sid_quality.py`
    (以 `genrec_env_v2` 子进程运行,stdout 最后一行 JSON 为判决):**硬条件**
    `collision = 1 − 不同三码三元组数 / 商品数 < 0.4`(只用前三码,第四项是导出时的碰撞计数器);缺 checkpoint、
    缺 `stage1_GeneEmbedding/output/sentence_t5.npy`、或码本宽度与编码器输出不符时仍然拒绝。
    **诊断值**(越界只告警):`quant_error = mean ‖z − Σ 选中码字‖`(`z` 为 `encoder.mlp.*` **含 bias** 的前向输出;
    码字取 `rq.vq_layers.*` 或 `rq.levels.*` 前三级),`effective_rank = (Σλ)² / Σλ²`。为什么只硬卡碰撞率:
    实测 `mixed_rq` 家族的 quant_error 0.028–0.455、effective_rank 1.84–22.86,把向量窗口当硬门槛会让混合
    曲率整条线无法进入 Stage3。研究价值由 Stage3 `test_R@10 > 0.065` 判定;§63 的 `l3_collision` 照记,
    与门槛同一口径并列报告。
89b. **统一无向行为图**:只维护一份无向商品行为图 `results/research/behavior_graph/`,四个文件即契约
    (`edges.parquet`、`graph.npz`、`node_features.npy`、`metadata.json`);AF3、graphlet、结构保真度等一切
    结构监督都必须读它,禁止各自重建。方向不是建模变量:有序序列保留在 `train.parquet`,确需有向图时从它重建。
    **强制执行**:`tools/research/stage2/graph_contract.py::check_behavior_graph` 已并入 `checks.run_all`——
    候选树自建邻接/CSR 即 FAIL,读取非规范图即 FAIL,文件与 metadata 的 sha256/size 不符即 FAIL;
    完全不涉及图的树记 `NOT_APPLICABLE`。
89c. **具名可见图契约(Issue #252 owner 授权)**:当 canonical 图包含专门保留的结构验证/测试用户行为时,
    训练必须使用合法可见图,不得为满足 §89b 引入 held-out 行为。`infra246-visible-v2` 的注册与独立原始交互
    审计固定在 `assets/v7_graph_contract/{contract,audit}.json`;准入核对原始训练输入、用户划分、每条边及整数
    权重、隔离证据、生成源码和资产叶子哈希。新增静态性能缓存必须登记同一图身份、训练用途、输入与源码哈希,
    不得混图、使用评估资产或在候选树重建拓扑。`graph_contract.verify_named_graph` 执行校验;真实入口凭据
    同时绑定候选源码、检查策略与图代际,代际漂移拒绝复用。该具名契约是机器可复验的图协议,不是候选白名单;
    未声明具名协议的树仍按 §89b 检查。
90. **`stage2_RQ-VAE/` 顶层只允许保留一个活跃 Stage2 目录**,外加三个容器目录:
    - `stage2_RQ-VAE/baseline/`:冻结基线。新臂唯一复制来源是 `baseline/TIGER_2018_beh_rq`
      (2026-11-29 owner 指令;2018 欧氏行为对比臂);`baseline/TIGER_2018_base_rq` 保留为纯基线参照。二者只读。
    - `stage2_RQ-VAE/_archive/`:历史树归档,不参与训练或准入。
    - `stage2_RQ-VAE/reproduce/`:**十机制复现(#354)的 Stage2 代码放在这里,每个机制恰好一棵树**,
      保持该机制「符合论文实现且结果最好」的版本(2026-12-02 owner 指令):`reproduce/TIGER_2018_letter5_rq`、
      `reproduce/TIGER_2018_cost3_rq`、`reproduce/TIGER_2018_quasid2_rq`、`reproduce/TIGER_2018_hgrec3_rq`、
      `reproduce/TIGER_2018_guided_rq`、`reproduce/TIGER_2018_drqk_rq`、`reproduce/TIGER_2018_r3_rq`、
      `reproduce/TIGER_2018_grit3_rq`、`reproduce/TIGER_2018_rot2_rq`、`reproduce/TIGER_2018_qinco3_rq`。
      **仅在十机制复现(#354)的后续迭代中,直接在这棵树里改代码,不得重新复制新树**;历史版本由每次运行在
      `results/stage2_RQ-VAE/_runs/<run_id>/<arm>/src` 的源码快照留证。**此原地规则只适用于十机制复现**:
      其他任何新机制仍严格按 §19b 从冻结基线复制独立候选树、不得原地修改或复用已有候选树;`stage2_start`/`stage2_status` 接受 `stage2_RQ-VAE/reproduce/<ARM>/` 这一层
      (解析实现在 `tools/genrec-mcp/server.py::stage2_trees/resolve_stage2_tree`)。
    其余活跃臂必须是 `stage2_RQ-VAE/<ARM>/` 的直接子目录;
    归档用 `git mv`,移动后同步所有引用该树路径的常量、提示词与文档。
## 15. tools/research 的保留范围(2026-11-22 owner 指令)

94. **`tools/research/` 只保留 Stage2/Stage3 启动、状态与准入门槛所需的代码。** owner 要求
    "`tools/research` 可以删掉,但不要动 stage2/stage3 的训练启动"。保留:`stage2/{contract,launcher,checks,
    gpu_alloc,graph_contract,export_policy,export_check,sid_quality,ddp_probe,collapse_watch}.py`、
    `stage2/anticollapse/{floor,artifact,patch_tree}.py`(floor 与 patch_tree 自 2026-11-29 owner 指令起不再接入启动路径)、`determinism/{core,hooks,run_det,sitecustomize}.py`、`rounds/baseline.py`、`stage2/tests/`
    的两个诊断辅助、`verification/{admission,run_suites}.py`、`settings.py`。其余 153 个文件已删除
    (rounds 其余、science、geometry、agents、core、mcp、pipeline_v2、integrations、tests、
    stage2 的诊断模块与其 tests)。**不变**:`stage2_start/status/stop`、`stage3_start/status`、训练入口。
    **随之失效**:全部 `research_round_*` 工具、轮次工具面、自动范围/差分/参考实现检查(见附录 A)。

## 16. 单 agent 迭代流水线(Issue #257 交付)

95. **`tools/iteration/` 是轮次执行的公共入口，不新建第二套 launcher/归档器。** 模块分工：
    `identity.py`(从 SID/test_final/结果目录解析 run 身份，无 issue/arm 硬编码)、
    `timeline.py`(墙钟/CPU/GPU 区间合并计时)、`registry.py`(轮次状态机：
    REGISTERED→VALIDATED→ADMITTED→STAGE2_RUNNING→STAGE2_DONE→STAGE3_RUNNING→STAGE3_DONE→
    ANALYSED→ARCHIVED→CLOSED，禁止跳步，running 相位可幂等重入)、
    `depgraph.py`(依赖感知验证：绝对/多级相对/包 `__init__`/字面量动态导入闭包，资产、配置、测试与
    按单元裁剪的运行时；PASS 仅在指纹与机器证据同时有效时复用；非字面量动态导入判 unresolved 并强制实跑)、
    `execution.py`(持久执行入口：启动前写 `command.json`，stdout/stderr 落盘，记录退出码/耗时/版本；
    非零退出为 FAIL，超时为 INCOMPLETE)、`integrity.py`(保护路径快照与新增/删除/修改比较)、
    `analysis.py`(以 run 身份参数化的 SID 链熵/role 条件/Stage3 指标/独立归约)、
    `replay.py`(只读复算历史 run 并与存档数字比对)、`report.py`(RUN_MANIFEST/TIMELINE/
    VALIDATION_PLAN/RECEIPTS/REPORT/VERDICT/ROUND_RESULT)、`archive.py`(校验 R2 四件套与台账，
    上传仍调用 `results/research/issue139/upload_stage3.py`)。
96. **调用接口**：新轮次先 `Round.register(...)` 冻结合同与 run_id，再 `depgraph.plan(specs, cache=...)`
    得到复用/重验集合（每个 RUN 带原因），长命令用 `execution.run` 或 `execution.run_and_record`
    执行（训练仍只经 `stage2_start`/`stage3_start` 与 `launcher.launch`），跑完由 `run_and_record`
    把指纹、日志、输出 sha256 与退出码写入收据；结束时 `replay` + `report.write_all` + `archive.verify`。
    `report.write_all(..., executions=[...])` 写入 `EXECUTIONS.json` 并在 REPORT 记录执行次数与耗时。
    测试：`python3.9 -m pytest tools/iteration/tests -q`。
97. **凭据失效规则**：指纹覆盖 (a) 测试与被测模块的传递闭包——绝对导入、多级相对导入、包 `__init__`
    链、字面量 `importlib.import_module`/`__import__`；非字面量动态导入记 `unresolved`，plan 强制 RUN；
    (b) 声明的资产、配置与 `extra`（目录递归展开，缺失记 `missing` 并强制 RUN）；(c) 测试文件自身；
    (d) 运行时（解释器/Python/torch/CUDA/可见设备），按 `Spec(runtime_keys=...)` 裁剪。
    **收据分代**：`<unit>/<digest>/<generation>.json`，不覆盖历史；复用前 `Cache.lookup_valid` 校验
    schema/unit/digest/fingerprint/PASS/command/exit=0/日志非空/output sha256，任一不符即失效。
    删除或改名依赖用上一份收据的闭包与 `changed` 求交，触发一次复检；新收据落盘后不再循环。
    真实入口、行为图、admission 等门槛用 `Spec(cacheable=False)`，永不复用。
    已实测场景见 `results/research/issue259/SCENARIOS.json`（11 个固定 fixture），
    回归测试见 `tools/iteration/tests/test_depgraph*.py`、`test_execution.py`、`test_integrity.py`。
98. **失败恢复**：进程中断后用 `registry.Round(root, round_id)` 读回状态与 evidence 继续；
    `results/research/<issue>/PROGRESS.json` 只作断点，不作退出理由。
99. **产物位置**：轮次证据 `results/research/<issue>/rounds/<round>/`，流水线复算
    `results/research/issue257/replay/<run>/`，收据 `results/research/issue257/receipts/`；
    R2 编号与逐文件校验仍在 `results/research/issue139/r2_ledger.json`。

## 17. Stage3 归档契约保护(2026-12-06)

100. **`stage3_T5Train/train_HG-Rec.py` 与 `stage3_T5Train/sid_beam_search.py` 是受保护的生产面。**
    禁止用旧提交或旧备份整文件覆盖它们；issue734 的回归就是把两者覆盖成 #469 之前的版本，导致
    batch 回退到 4096、in-test trace 消失、`stage3_checkpoint_sha256` 缺失，并在 rank0 写完
    checkpoint 前让其他 rank 进入测试。任何修改必须同时保留以下四条归档契约，缺一即不得提交、
    不得启动归档用 Stage3：
    (a) `BATCH_SIZE = 1024`（每 rank；四卡 global 4096；单卡 40GB 允许 1024，80GB 允许
        4096，均 `gradient_accumulation=1`；Stage4 manifest 接受这两种单卡口径）；
    (b) `RECORD_DECODE_TRACE = True`，测试同轮写出 `decode_trace_shards/rank*.npz`、
        逐 rank identity、`decode_trace.npz`、`decode_trace_manifest.json` 与派生表；这些必须是
        final test 同轮产物，禁止事后运行 `decode_trace.py` 或其他独立重放补齐；
    (c) `test_final.json` 写入 `stage3_checkpoint_sha256`；
    (d) rank0 保存 checkpoint 后、每个 rank 执行 `load_state_dict` 前必须有 `dist.barrier()`。
    归档用途的 Stage3 必须经 `stage3_start` 启动仓库规范 `stage3_T5Train`；私有副本只允许做诊断，
    不得作为 Stage4/R2 证据。
101. **修改受保护面的提交门**：每次改动上述两个文件后必须运行
    `python3.10 -m pytest stage3_T5Train/tests results/research/issue420/tests results/research/issue139/test_decode_trace_shards.py tools/stage4/tests -q`
    （用 `genrec_env` 解释器），并把 passed 数量写入当次收据或报告。Stage4 因
    `batch_size`、checkpoint SHA、trace manifest 任一缺失而 FAIL 时，该 Issue 不得标记完成、
    不得上传 R2；先修契约并补回归测试，再重新运行正式 Stage3。回归测试至少覆盖：barrier 必须先于
    `load_state_dict`、`stage3_checkpoint_sha256` 必须存在、`BATCH_SIZE=1024`、trace/manifest 接线。

---

## 18. 确定性门禁与轻量 test(2026-12-10)

102. **正式 run 前的确定性门禁是 fail-closed 的,默认开启。** MCP 子进程默认
    `GENREC_DETERMINISTIC=1`、`DETERMINISM_SEED=42`、`CUBLAS_WORKSPACE_CONFIG=:4096:8`、
    `OMP/OPENBLAS/MKL_NUM_THREADS=1`、`PYTHONHASHSEED=42`,并把 `tools/research/determinism/`
    加入 `PYTHONPATH`,由 `sitecustomize.py` 在 torch 导入前生效、在树自身 `set_seed` 之后再次锁定
    strict/TF32 off/matmul highest,同时固定 sklearn KMeans(`random_state=seed, n_init=1, lloyd`,
    单线程 fit)和 DataLoader generator。唯一 opt-out 是 `GENREC_ALLOW_NONDETERMINISTIC=1`,必须在
    status 中显示 `nondeterministic_opt_out: true`;没有静默降级。
    - Stage2:`stage2_worker_main` 在训练 Popen **之前**对冻结 `run["source"]` 跑 2×10-epoch probe
      (`results/research/issue988/gate/<run_id>/`),比较 `first_batch_sha/init_sha/epoch_loss_sha/sid_sha`;
      失败写 `status="refused"`、receipt/state 的 `determinism_gate`,**不创建训练进程**;PASS 后
      receipt 与 status 均带 gate。正式 run 结束后不再重复 probe。
    - Stage3:`stage3_start` 在正式 Popen **之前**用生成的 2-epoch harness 跑两次,比较有序
      `(epoch, loss)` 哈希与 checkpoint 树哈希;失败返回 `started:false` 并写
      `results/stage3_T5Train/<variant>/determinism_gate.json`,不启动 150-epoch;PASS 才启动,
      state/status 带 gate。
    - `stage2_status`/`stage3_status` 暴露 `deterministic`、`nondeterministic_opt_out`、
      `bootstrap_version=issue987.v1`、`bootstrap_env_sha256`;Stage3 的 `launch` 另报 `fast`/`compile`。
      门禁成本约为 Stage2 2×10-epoch(冷 90 s 级、暖 6 s 级)、Stage3 2×2-epoch(约 1–2 min)。
    - 门禁失败时先修确定性(env/bootstrap/env hash),禁止绕过 MCP 手工启动或伪造 PASS。
103. **`GENREC_COUNT_ONLY=1` 只保留整数层命中,不产生任何归档 trace。** 默认 `False`;开启时强制
    `SID_PREDICTION_DUMP=False`、`RECORD_DECODE_TRACE=False`,`evaluate()` 只累加
    `L1/L2/L3_survived` 与 `hit`,由 rank0 汇总写入 `test_final.json` 的 `layer_hits`(L1/L2/L3/full、
    首失、`L2|L1`、`L3|L2`,分母 0 记 null)。不写 `decode_trace_shards/`、`decode_trace.npz`、派生表、
    manifest、predictions,不调用 `merge_existing_trace.py`/`decode_trace.py`,不 replay,不进 R2/Stage4。
    默认 R2/六件套路径行为不变。计数口径必须有独立对照(现有 `decode_trace.npz` 的
    `L*_survived`/`hit` 求和)并写入 `results/research/issue990/` 类证据目录。
104. **Stage3 加速的默认与边界。** 正式/归档 Stage3 使用严格确定性、训练 `compile=False`、infer batch
    512。Issue #989 的 Phase A 结论:严格 + 训练 compile 自身可复现,但与 eager 基线 loss/checkpoint
    不同(不同数值路径),约 18.6 冷 / 15.6 暖 s/epoch,不是默认;若启用必须重建基线,禁止与旧结果混比。
    推理 compile 的 R@5/NDCG 与 eager 不一致且更慢,禁止使用。infer batch 1024 指标逐位一致、约省
    8% test-only wall,只能作为可选,默认仍 512。`FAST=True + compile` 的 6.65 s/epoch 不与确定性基线
    可比。诊断性 test-only 可用 `NUM_EPOCHS=0 + TEST_ONLY_CKPT`(现有 SID/checkpoint),但必须走
    COUNT_ONLY 或显式关 trace,不得作为 R2/Stage4 证据,也不得为诊断重跑 150 epoch。

## 附录 A:已废止条款

保留编号以便对照历史引用;**全文见 git 历史**(`9ba91c7b^`、`f47caa01^` 等被引用提交之前的版本)。

| 编号 | 原主题 | 废止原因 |
|---|---|---|
| 19c | Issue #121 四类停止分账 | 轮次与 Agent 框架已删除 |
| 19c0 | 一次探索只产出一个机制 | 同上(选择规则依赖 rounds) |
| 19c1 | Issue #122 排序与选题 | 同上 |
| 19c2 | Issue #123 评分前证据探针 | 同上(probes 已删除) |
| 19d | 轮次 MCP 工具面 | `research_round_*` 实现已删除 |
| 19e | 轮次代理分工 | rounds/agents 已删除 |
| 19g 各 Issue 例外段 | #138–#147 的匹配臂例外 | 相关 Issue 已关闭,臂已归档 |
| 27 | 验证角色必须有 OpenCode 执行记录 | OpenCode 路径已删除 |
| 33 | `core/` 持久 DAG | 模块已删除 |
| 34 | `agents/` OpenAI Agents SDK | 模块已删除 |
| 35 | `science/` 行为验证 | 模块已删除 |
| 36 | `workflows/` 冻结 DATA/LITERATURE | 目录已删除(2026-11-22) |
| 37 | Reviewer prompt 一致性 | 审查框架已删除 |
| 38 | 真实 Agent 进程证据 | Agent 框架已删除 |
| 39 | `integrations/` 只用 MCP 接口 | 模块已删除 |
| 40 | Agent 真实进程默认禁用 | 同上 |
| 47·48·49·50·51 | MCP 科研 DAG 调度(`research_*`) | 工具已删除 |
| 65 | Issue #117 机器错误持续修复 | run_id/Worker/DAG 已删除 |
| 69 | Agent 输出契约 | Agent 框架已删除 |
| 70 | 三类失败只恢复出错步骤 | 同上 |
| 74·75·76·77·78·79·80·80b·81·82 | 公式参考实现与差分验证 | `reference.py`、`differential.py`、`compiler.py` 已删除;`reference_contract.json` 仅作文档(§87) |
| 83·84·85 | 统一验证两阶段与 `compiler.verdict` | 同上,无执行器 |

**保留但需人工**:§63(分层指标,脚本已删)、§29(四套测试重跑)、§26/§28(候选自带测试与哈希绑定)。
