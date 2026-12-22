# CLAUDE.md — 当前仓库执行规则

> 本文件是仓库唯一的执行规则。**规则编号保持稳定**：源码注释与报告会引用 `§19b0`、`§68`、`§89` 这类编号，
> 因此不重排、不重新编号。已失去代码支撑的条款不进正文，统一列在 **附录 A**,并注明废止原因与可追溯的
> git 提交。正文描述的是 **2026-12-10** 的代码现状。
>
> 目录:§0 现状 · §1 仓库边界 · §2 解释器 · §3 数据与产物 · §3a 基础设施资产位置 · §4 训练预算与机制范围 ·
> §5 准入与验证 · §6 Stage3 结果留档 · §7 Git 与交付 · §8 MCP 运维 · §9 GPU 授权 · §10 指标与配对 · §11 工程不变量 ·
> §12 临时文件 · §13 提交预检 · §14–§17 Stage3/归档 · §18 确定性门禁与轻量 test · §19 MCP 阶段入口 · 附录 A 已废止条款

## 0. 现状一览(2026-12-11)

| 项 | 现状 |
|---|---|
| 正式入口 | 训练:`stage2_RQ-VAE/<ARM>/train_rqvae.py`(十机制复现为 `stage2_RQ-VAE/reproduce/<ARM>/train_rqvae.py`)→ `tools/stage2_runtime/launcher.py::launch`(四卡、端口 50202);Stage3:`stage3_T5Train/train_HG-Rec.py`(端口 50201) |
| MCP 服务 | 两个:`stage2`(`tools/stage2/server.py` → `stage2_start/status/stop` + `stage2_determinism_phase_a`)、`stage3`(`tools/stage3/server.py` → `stage3_start/status`) |
| 确定性 | MCP 子进程默认 `GENREC_DETERMINISTIC=1`;正式启动不再执行 smoke 或预跑确定性 probe,`stage2_start`/`stage3_start` 直接启动正式训练(§102) |
| 轻量 test | `GENREC_COUNT_ONLY=1` 只写 `test_final.json` 的 `layer_hits`,不写 predictions/shard/派生表/manifest、不 merge、不 replay(§103) |
| `tools/mcp_shared/` | MCP transport、路径/环境、GPU、确定性内核 |
| `tools/stage2_runtime/` | Stage2 启动、准入、SID/export、图契约与运行服务 |
| `tools/stage2_identity/` | Stage2 只读 SID/run/archive 身份边界 |
| `tools/stage3_runtime/` | Stage3 运行、SID quality、harness 与 warm daemon |
| 数据 | **Amazon-2018 Instruments(当前输入)**:`results/stage0_build_parquet_2018/`(items 9,922;train 131,837;valid/test 24,772 用户)+ `stage1_GeneEmbedding/output_2018/sentence_t5.npy`(9,922×768)。2023 版资产保留在 `stage0_build_parquet/` 与 `output/` 供历史臂复现 |
| 活跃臂 | `stage2_RQ-VAE/TIGER_2018_rq`(2018 SID 构建源:r48k2 转录 + 单卡四卡梯度累积 + 行为对比监督;EPOCHS=1000,RAMP_START_EPOCH=500;三码碰撞率 0.0432) |
| Stage3 模型 | 自定义轻量 T5(`T5Config` 随机初始化,**6 层 encoder / 4 层 decoder**,d=128、FFN=1024、6 头,5.48M 参数;非预训练权重) |
| Stage3 推理栈 | 向量化 SID beam search(`stage3_T5Train/sid_beam_search.py`,与 `generate()` 逐 token 一致,实测 0.1–0.15 s/批 vs 7.5–7.9 s);GPU 商品映射/过滤(`gpu_selection.py`,与旧逐用户循环 200 组随机用例一致);warm-fork daemon(`tools/stage3_runtime/warm_daemon.py`,冷启动 42 s vs ~5 min)。确定性基线 `compile=False`、infer batch 512;严格模式训练 compile 约 18.6 冷 / 15.6 暖 s/epoch,且数值路径与 eager 不同,不作默认(§104) |
|冻结基线|**`stage2_RQ-VAE/baseline/TIGER_2018_base_cbkrevive_rq`(只读,当前唯一 TIGER 基线与通用新臂复制来源;2026-12-22 owner 指令;Stage4 R@10 0.0863,通过 issue1209 硬门槛)**。其余旧基线(`TIGER_2018_base_rq`、`TIGER_2018_beh_rq`、`TIGER_2018_graphcoord_rq`、`TIGER_2018_motifgraphsid_G_continuous_rq`、`TIGER_2018_motifgraphsid_dynamicvocab_G_rq`、`TIGER_2018_motifgraphsid_v3_det_rq`)已移动至 `stage2_RQ-VAE/_archive/legacy_2026-12-22/baseline/` 只读存档。 |
| **Infra 资产** | **`assets/`**(仓库根):全量截面曲率 `v4-full-sectional-248` = 28,391,948 行三元组表(13 shard)+ 逐商品曲率分布 + 逐节点精确距离直方图 + 节点矩 + 查询索引 + `manifest.json`(62 项)+ `coverage.json`。详见 §3a |

## 1. 仓库边界

1. Stage2 仅使用冻结 TIGER 基线树(`stage2_RQ-VAE/baseline/TIGER_2018_base_cbkrevive_rq`)或由其派生、单独命名且通过本轮准入的候选树。
2. Stage3 只使用 `stage3_T5Train/train_HG-Rec.py` 作为正式训练入口。
3. 机制专属测试放在候选树的 `tests/`;`tools/stage2_identity/` 只保留只读 SID/run/source 身份接口
   (`admission.py`、`export_policy.py`、`export_check.py`);**训练与状态查询**走
   `tools/stage2/server.py`、`tools/stage3/server.py`。
4. 新工具放在 `tools/` 下独立子目录。Stage2 代码进 `tools/stage2_runtime/` 或
   `tools/stage2_identity/`,Stage3 代码进 `tools/stage3_runtime/`,共享传输/路径/GPU 进
   `tools/mcp_shared/`；新工具按此目录分层。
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
17c. 资产按 `assets/manifest.json` / `coverage.json` 直接读取；读取方式见 `assets/README.md`。
17d. **禁止重建、覆盖或手工改写 `assets/` 中的二进制**;需要新版本时写入新目录并更新 manifest。禁止把资产
只放在临时目录或机器缓存(§86)。
17e. `assets/` 下的二进制(`.npz`/`.npy`)按 §92 不入库,只提交 `README.md`、`manifest.json`、`coverage.json`;
资产实体保存在共享卷上,`assets/manifest.json` 记录每个文件的 sha256 供核验。
17f. 评估资产(strict bank、held-out support、用户划分)留在冻结的 `results/research/infra246/assets/` 中并按哈希引用,
**不复制进 `assets/`**,以保持训练侧与评估侧隔离。

## 4. 训练预算与机制范围

18. Stage2 训练预算由 `tools/stage2_runtime/contract.py::FROZEN["epochs"]` 唯一定义:2026-11-29 owner 指令改为 **1000 epochs**(原 3000,随 2018 数据集切换);禁止重新加入基于训练损失或验证指标的提前停止。
19. **机制范围门(Issue #121,文本仍有效)**:新机制必须是**训练只行为信号**与**显式曲线运算**在同一条
    连通计算通路上的耦合,去掉任一侧核心计算即改变;仅行为后缀、仅把欧氏距离换成双曲距离、两个互不相干的
    损失、继承但未使用的双曲代码都判 OUT_OF_SCOPE。提案必须写清:行为信号与算法、曲线运算与作用位置、
    耦合通路与方程、三个开关(行为关/曲线关/both-on)的定义、最小可实现规格。自动范围闸门
    (`rounds/scope.py`)已随轮次删除,改由人工按本节文本判定。
19b0. **源码中禁止绝对路径**:`stage2_RQ-VAE/` 下所有 trainer(含冻结基线)不得出现 `/home/...`、`/fs04/...`、
    `/tmp/...` 字面量,也不得用 `Path(__file__).parents[N]` 数父目录;仓库根由"向上查找含 `stage2_RQ-VAE/`
    的目录"推导,产物写在 `REPO_ROOT/"results"/"stage2_RQ-VAE"/ARM_NAME`,`ARM_NAME` 为单一常量。
19b. **基线固定为冻结树**:每次新机制的**唯一**起点是 `stage2_RQ-VAE/baseline/TIGER_2018_base_cbkrevive_rq`(2026-12-22 owner 指令:后续 TIGER 基线统一使用该树),不继承上一轮实现;
    每个候选新建独立副本,只允许改写 `ARM_NAME` 一个常量,其余源码逐文件一致;副本的输出目录不得与基线或
    其他候选冲突。解析实现见 `tools/stage2_runtime/baseline.py::baseline_path`(源缺失即失败关闭)。
19b1. **双曲迭代复制基线(2026-12-22 owner 指令)**:今后进行双曲方向的迭代/新候选时,新候选树**唯一复制起点**固定为
    `stage2_RQ-VAE/_archive/legacy_2026-12-22/baseline/TIGER_2018_motifgraphsid_dynamicvocab_G_rq`(只读,已归档;由 G_continuous_rq 复制重命名),不得从
    `baseline/TIGER_2018_base_cbkrevive_rq`、`stage2_RQ-VAE/_archive/legacy_2026-12-22/baseline/` 下其他归档基线树或其他候选树复制;其他非双曲迭代仍按 §19b。
19b2. **分析数据基线(2026-12-21 owner 指令)**:后续**任何分析**——包括机制诊断、对照分析、Stage4/Stage5 汇总、决策与报告——默认必须使用
    `stage2_RQ-VAE/TIGER_2018_motifgraphsid_G_continuous_rq` 的实验数据作为分析来源/参照,即该臂的正式 Stage2/Stage3/Stage4
    产物(对应 `results/stage2_RQ-VAE/...`、`results/stage3_T5Train/TIGER_2018_motifgraphsid_G_continuous_rq/` 与
    `results/research/motifgraphsid/` 中登记的 G 结果);不得默认改用旧 v3/A 或其他历史臂数据替代。若任务需要历史或额外对照,
    可同时列出历史结果,但必须明确标注其仅作补充对照,主分析仍以 G continuous 实验数据为准(该臂原生动态词表 vocab/EOS=784/783,
    Stage4 R@10=0.096359;分析数据路径仍为 `TIGER_2018_motifgraphsid_G_continuous_rq`,复制基线归档于 `_archive/legacy_2026-12-22/baseline/TIGER_2018_motifgraphsid_dynamicvocab_G_rq` 仅为代码副本)。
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

19f. **准入只保留行为图契约与冻结源码快照**:`stage2_start` 派发前检查 `check_behavior_graph`(§89b),
    失败即禁止启动;不再执行 `check_entry` 的一轮真实入口 smoke。其余检查(`check_constants`/
    `check_four_rank`/`check_encoder_gradient`/`check_assignment_rule`/`check_reference_agreement` 等)
    只作独立诊断。
19f0. **正式启动不再有预跑门禁(2026-12-11 owner 指令)**:`stage2_start`/`stage3_start` 在完成源码冻结、
    SID/归档绑定等必要检查后直接 Popen 正式训练,不跑一轮 entry smoke、不跑 2×10/2×2-epoch 确定性 probe。
    默认确定性仍由 MCP env + `tools/mcp_shared/determinism/sitecustomize.py` 提供;唯一 opt-out 是
    `GENREC_ALLOW_NONDETERMINISTIC=1`,且必须醒目标注。手动复核仍可用 `stage2_determinism_phase_a`。详见 §102。
22. Stage3 固定使用 `NUM_EPOCHS=150`、`EVAL_INTERVAL=5`、`EVAL_START_EPOCH=75`、`EARLY_EVAL_EPOCHS=(25,50,75,100,125)`、`SEED=42`、`BEAM_SIZE=20`、`NO_EVAL=True` 和 `SKIP_TEST=False`。评估路径使用向量化 SID beam search(与 `generate()` token 级一致,禁止更改语义)与 GPU 商品映射。正式/归档 run 使用严格确定性模式(`GENREC_DETERMINISTIC=1`,训练 `compile=False`);`FAST=True + compile` 只允许显式吞吐用途,其结果不得与确定性基线比较(§104)。
23. Stage3 只能更换合法的 SID 输入路径、结果路径和变体标识,禁止修改冻结训练超参数或恢复 early-stop。
23a. **Stage3 启动前冻结 Stage2 结果目录**:`stage3_start` 前一次性完成 `archive_binding.json`、
    `stage2_metrics/<sid_sha256>.json` 及其他归档所需文件的生成;Stage3 运行期间禁止向 Stage2 结果的
    任何目录写入、改名或删除文件。Stage3 的 provenance 校验覆盖 Stage2 目录状态,运行中变更会在
    final test 阶段失败并作废整轮 150 epochs。
23c. **Stage3 使用当前新版 trainer,禁止解码重放**:正式 Stage3 只能使用当前仓库的
    `stage3_T5Train/train_HG-Rec.py`(`RECORD_DECODE_TRACE=True`,在 final test 内写
    `decode_trace.npz`、`decode_trace_shards/`、`decode_trace_manifest.json` 与
    `decode_trace_table.csv`);不得使用旧冻结 trainer 或 `tools/stage3_runtime/frozen_run.py` 作为正式入口。
    Stage3 完成后禁止运行 `results/research/issue139/decode_trace.py` 或任何其他独立解码重放来补 trace;
    归档与本地复算必须直接使用 Stage3 内生成的 trace。缺少 trace/identity/`rank_mismatches=0`
    凭据时判 INCOMPLETE,修复 trainer 或重新运行,不得用重放补齐。
24. Stage2 的端口基数为 `50202`(逐臂叠加确定性偏移 `crc32(ARM)%1000`,保证并行臂互不抢绑定),Stage3 使用端口 `50201`。
25. 当前实验的最终采纳标准为 Stage3 的 `test_R@10 > 0.065`,不得自动套用已关闭研究 Issue 的旧指标门槛。
    (原 §19 的第二条"Stage3 启动不作任何准入检查"已并入 §89:现在只有一个硬门槛,即三码碰撞率。)
26. 每个新候选必须提供数学、梯度、DDP 和真实入口四套可执行测试,不得使用仅返回成功的占位用例。
28. 验证凭据必须绑定冻结数学提案、实际 Stage2 源码哈希、四套测试文件哈希与独立审查结论。
29. 正式训练启动前应重跑四套测试,任一失败、缺失或执行零用例即禁止启动;当前 `stage2_start` 只机器执行
    §19f 的行为图契约，四套测试由人工或候选树测试直接执行。
30. 正式 Stage2 仅允许调用 `stage2_start`(`tools/stage2/server.py`)或 `train_rqvae.py`(经 `launcher`)。
31. 旧研究框架的历史 admission 记录不得作为新机制的训练准入凭据。
32. 科研工具不得自行启动 GPU 作业;唯一启动路径是 `launcher.launch`(§68)。
32b. **TDD 是实现与修复的强制形式**:先写一个当前代码会失败的测试(红),再写实现使其通过(绿),最后按本轮
    代码变更的依赖闭包执行受影响测试;只有影响范围无法可靠确定时才跑候选树全量,并记录理由。
    禁止先写实现再补测试,也禁止同义反复的测试。修复缺陷同样先补复现测试。

## 6b. Stage3 结果留档(2026-12-11 owner 指令:取消 R2)

R2 归档已取消。每次 Stage3 跑完,结果保留在 `results/stage3_T5Train/<variant>/`;`test_final.json`、
`HG_Rec.log`、`training_metrics.jsonl`、`decode_trace.npz`、`decode_trace_shards/`、
`decode_trace_manifest.json` 与 `decode_trace_table.csv` 仍由当前 trainer 在 final test 内生成,供
本地复算使用。禁止事后运行 `decode_trace.py` 或其他独立重放补齐;缺少 in-test trace 时
该次结果判 INCOMPLETE,重新运行 Stage3。不再有上传器、bucket、`r2_apikey` 或 ledger。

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
    已在运行的进程仍是旧代码。当前有两个服务:`stage2`、`stage3`。
    52a. Stage2 服务当前暴露 `stage2_start/status/stop` 与 `stage2_determinism_phase_a`;后者只用于手动
    2×10-epoch Phase A,正式启动不再自动跑。`tools/mcp_shared/determinism/` 或 MCP 启动
    路径改动后,必须重载对应 server 并实测一次工具调用;新增/删除工具面时在终端 `/mcp reload`。
53. 重载方式:只对目标 server 子进程发 SIGTERM,harness 会按原命令行重新拉起(实测 3 秒内),新进程载入磁盘代码。
54. 定位与重载:

    ```bash
    OLD=$(pgrep -f 'tools/stage[23]/server.py' | head -1)   # stage2 或 stage3
    ps -o pid,ppid,cmd -p "$OLD"                        # 父进程必须是 omp
    kill -TERM "$OLD"
    for i in $(seq 10); do sleep 3; NEW=$(pgrep -f 'tools/stage[23]/server.py' | head -1); \
      [ -n "$NEW" ] && [ "$NEW" != "$OLD" ] && break; done
    pgrep -f 'tools/stage[23]/server.py'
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
61. 旧 `integrations/preflight.py` 的错误文案中的 "explicit authorization" 属于历史语义,该文件已删除。
62. 授权不等于免除记录:每次 GPU 运行仍必须留下真实 run_id、Worker PID、实际模式、checkpoint 与评估工件;
    不得以"已获授权"为由伪造运行结果。

## 10. 指标记录与配对

63. **每个新 Stage2 候选在导出 `item_sids.json` 后、报告质量结论或启动 Stage3 前,必须持久化一份分层指标
    记录**:L1 Hard ER、L1 正/负前缀命中率(仅诊断)、不同二级前缀数、不同三码组合数、L3 Collision、
    L3 Refinement Gain(bits)、Conditional G3,并记录 SID 路径与 SHA-256、训练/验证输入路径与 SHA-256、口径、
    有效样本数、候选身份与输出位置;报告写在 `results/stage2_RQ-VAE/<ARM>/stage2_metrics/<sid_sha256>.json`,
    不得覆盖历史。记录必须在读取 Stage3 成绩前产生。**注意**:旧的自动记录脚本已删除,当前需手工复算或重写脚本;失败时标记缺失,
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
67. **路径与结果由 `tools/stage2_runtime/contract.py` 唯一决定**:仓库根用无歧义标记;一次运行绑定
    `results/stage2_RQ-VAE/_runs/<run_id>/<arm>/{src,result}` 的不可变源码快照与独立结果目录,新修订用新目录。
68. **启动只有一条路径**:四卡训练必须调用 `tools/stage2_runtime/launcher.py::launch`(端口 50202、
    `world_size=4`、cwd 为结果目录);候选源码出现 `--nproc_per_node=` 或 `--master_port=` 即不合格。
71. **准入前执行机器一致性检查**(`tools/stage2_runtime/checks.py`,按源码摘要缓存)。当前闸门只有
    `check_entry` 与 `check_behavior_graph`(§19f/§88/§89b),其余为诊断;`NOT_RUN` 不是通过。
    **每修好一种工程故障,必须留下一个能重现它的回归测试**(`tools/stage2_runtime/tests/`)。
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
    大体积产物不入库,留在本地 `results/research/` 或共享卷。
93. **不要用 `d.show()` 查看大 draft**:先 `d.print()` 看摘要,确认路径后再对小子集 `show()`。

## 14. Stage3 入场与行为图

87. **申报公式与代码的自动比对已从准入移除(2026-11-10)**:`check_reference_agreement` 不进 `run_all`;
    `reference_contract.json` 保留为文档,不阻断训练。
88. **Stage2 机器准入只保留真实入口与行为图**:`run_all` 只执行 `check_entry` 与 `check_behavior_graph`(§89b);
    其余检查(冻结常量、四卡、编码器梯度、分配规则、命名、集合通信)保留为独立诊断,不阻断训练。

89. **Stage3→Stage4 入场硬门槛(issue1209):整体三层碰撞率 < 0.4 且每个实际量化层码本利用率 ≥ 0.5**
    两项条件逻辑 AND，缺一即拒绝，所有方法/数据集统一在 `tools/stage3_runtime/sid_quality.py`
    和 `tools/stage3_runtime/service.py` 执行。
    - (a) 沿用官方整体 SID collapse 原始定义：`collision = 1 − 不同三码三元组数 / 商品数`
      必须严格小于 0.4（等于 0.4 不合格），只用前三码，不加入消歧列，不重新映射/过滤 SID。
    - (b) 逐个实际 RQ-VAE 量化层 l 检查 `U_l = distinct(c_l) / K_l >= 0.5`，
      其中 `K_l` 是该层完整配置码本大小，`distinct(c_l)` 是正式导出 SID 在该层的不同码字数；
      各层分别判断，不得用平均值、最大值或累计前缀 distinct 代替。当前 3×256 配置要求每层
      至少使用 `ceil(256/2)=128` 个码字；其他层数/容量同样要求 `ceil(K_l/2)`。
    第四列 SID 碰撞消歧 ID 不是量化层，不参与利用率检查，也不改变动态词表派生。空 SID、非法码字、
    数据行不完整、层数/码本大小无法确认、缺失或不一致工件一律 fail closed。
    门槛版本 `issue1209.v1`，判决 JSON 记录 gate 版本、SID/checkpoint SHA256、数据集、候选组、
    每层配置容量/实际使用数/利用率/通过状态、整体 collapse、PASS/FAIL 与修复建议；
    Stage3 正式导出后写可追溯 receipt，Stage4 启动前复核同一 SID/checkpoint 绑定与完整结果，
    旧收据缺新指标时按原始工件重新核验；Stage4 MCP、直接启动、重试及冻结入口均在启动训练前
    Stage3 formal export uses `stage3_start` (`tools/stage3/server.py`); Stage4
    `stage4_start` (`tools/stage4/server.py`) enforces this gate before T5 launch.
    **诊断值**(越界只告警):`quant_error = mean ‖z − Σ 选中码字‖`(`z` 为 `encoder.mlp.*` **含 bias** 的前向输出;
    码字取 `rq.vq_layers.*` 或 `rq.levels.*` 前三级),`effective_rank = (Σλ)² / Σλ²`。量化误差与有效秩
    仍作为强制记录和告警诊断，不作硬门槛（`mixed_rq` 家族实测超出旧向量窗口）。研究价值由 Stage3
    `test_R@10 > 0.065` 判定；§63 的 `l3_collision` 照记，与门槛同一口径并列报告。
89b. **统一无向行为图**:只维护一份无向商品行为图 `results/research/behavior_graph/`,四个文件即契约
    (`edges.parquet`、`graph.npz`、`node_features.npy`、`metadata.json`);AF3、graphlet、结构保真度等一切
    结构监督都必须读它,禁止各自重建。方向不是建模变量:有序序列保留在 `train.parquet`,确需有向图时从它重建。
    **强制执行**:`tools/stage2_runtime/graph_contract.py::check_behavior_graph` 已并入 `checks.run_all`——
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
    - `stage2_RQ-VAE/baseline/`:冻结基线。**只保留 `baseline/TIGER_2018_base_cbkrevive_rq`**
      (2026-12-22 owner 指令;后续 TIGER 基线与通用新臂唯一复制来源;通过 issue1209 硬门槛,Stage4 R@10 0.0863)。
      其余旧基线全部移动到 `stage2_RQ-VAE/_archive/legacy_2026-12-22/baseline/` 只读存档:
      `TIGER_2018_base_rq`、`TIGER_2018_beh_rq`、`TIGER_2018_graphcoord_rq`、
      `TIGER_2018_motifgraphsid_G_continuous_rq`、`TIGER_2018_motifgraphsid_dynamicvocab_G_rq`(双曲迭代复制基线,§19b1)、
      `TIGER_2018_motifgraphsid_v3_det_rq`。以上均只读，不得重新放回 `baseline/`。
    - `stage2_RQ-VAE/_archive/`:历史树归档,不参与训练或准入。
    - `stage2_RQ-VAE/reproduce/`:**十机制复现(#354)的 Stage2 代码放在这里,每个机制恰好一棵树**,
      保持该机制「符合论文实现且结果最好」的版本(2026-12-02 owner 指令):`reproduce/TIGER_2018_letter5_rq`、
      `reproduce/TIGER_2018_cost3_rq`、`reproduce/TIGER_2018_quasid2_rq`、`reproduce/TIGER_2018_hgrec3_rq`、
      `reproduce/TIGER_2018_guided_rq`、`reproduce/TIGER_2018_drqk_rq`、`reproduce/TIGER_2018_r3_rq`、
      `reproduce/TIGER_2018_grit3_rq`、`reproduce/TIGER_2018_rot2_rq`、`reproduce/TIGER_2018_qinco3_rq`。
      **仅在十机制复现(#354)的后续迭代中,直接在这棵树里改代码,不得重新复制新树**;历史版本由每次运行在
      `results/stage2_RQ-VAE/_runs/<run_id>/<arm>/src` 的源码快照留证。**此原地规则只适用于十机制复现**:
      其他任何新机制仍严格按 §19b 从冻结基线复制独立候选树、不得原地修改或复用已有候选树;`stage2_start`/`stage2_status` 接受 `stage2_RQ-VAE/reproduce/<ARM>/` 这一层
      (解析实现在 `tools/stage2_runtime/service.py::stage2_trees/resolve_stage2_tree`)。
    其余活跃臂必须是 `stage2_RQ-VAE/<ARM>/` 的直接子目录;
    归档用 `git mv`,移动后同步所有引用该树路径的常量、提示词与文档。
## 15. 工具分布（2026-12-11 owner 指令）

94. **工具按职责分层。** Stage2 运行、启动、准入、SID/export 与图契约放在
    `tools/stage2_runtime/`;Stage2 的只读 SID/run/source/export 身份接口放在
    `tools/stage2_identity/`;Stage3 运行、SID quality、harness、warm daemon 放在
    `tools/stage3_runtime/`;MCP transport、路径/环境、GPU、确定性内核放在 `tools/mcp_shared/`。
    三个 MCP server 只保留薄入口。旧的 `research_round_*`、`pipeline_v2`、`rounds/compiler`、
    `rounds/pipeline` 与 `verification/run_suites` 已删除,不得恢复。

## 16. 单 agent 迭代流水线（已删除，2026-12-11）

当前流程由 `stage2_start`/`stage3_start` 与 `tools/mcp_shared/`、`tools/stage2_runtime/`、
`tools/stage3_runtime/` 的启动、准入和确定性内核承担。

## 17. Stage3 归档契约保护(2026-12-06)

100. **`stage3_T5Train/train_HG-Rec.py` 与 `stage3_T5Train/sid_beam_search.py` 是受保护的生产面。**
    禁止用旧提交或旧备份整文件覆盖它们；issue734 的回归就是把两者覆盖成 #469 之前的版本，导致
    batch 回退到 4096、in-test trace 消失、`stage3_checkpoint_sha256` 缺失，并在 rank0 写完
    checkpoint 前让其他 rank 进入测试。任何修改必须同时保留以下四条归档契约，缺一即不得提交、
    不得启动归档用 Stage3：
    (a) `BATCH_SIZE = 1024`（每 rank；四卡 global 4096；单卡 40GB 允许 1024，80GB 允许
        4096，均 `gradient_accumulation=1`）；
    (b) `RECORD_DECODE_TRACE = True`，测试同轮写出 `decode_trace_shards/rank*.npz`、
        逐 rank identity、`decode_trace.npz`、`decode_trace_manifest.json` 与派生表；这些必须是
        final test 同轮产物，禁止事后运行 `decode_trace.py` 或其他独立重放补齐；
    (c) `test_final.json` 写入 `stage3_checkpoint_sha256`；
    (d) rank0 保存 checkpoint 后、每个 rank 执行 `load_state_dict` 前必须有 `dist.barrier()`。
    归档用途的 Stage3 必须经 `stage3_start` 启动仓库规范 `stage3_T5Train`；私有副本只允许做诊断，
    不得作为归档证据。
101. **修改受保护面的提交门**：每次改动上述两个文件后必须运行
    `python3.10 -m pytest stage3_T5Train/tests results/research/issue420/tests results/research/issue139/test_decode_trace_shards.py -q`
    （用 `genrec_env` 解释器），并把 passed 数量写入当次收据或报告。契约缺失时，
    先修契约并补回归测试，再重新运行正式 Stage3。回归测试至少覆盖：barrier 必须先于
    `load_state_dict`、`stage3_checkpoint_sha256` 必须存在、`BATCH_SIZE=1024`、trace/manifest 接线。

---

## 18. 确定性与轻量 test(2026-12-11)

102. **正式启动不跑预跑 smoke/probe;确定性环境默认开启。** MCP 子进程默认
    `GENREC_DETERMINISTIC=1`、`DETERMINISM_SEED=42`、`CUBLAS_WORKSPACE_CONFIG=:4096:8`、
    `OMP/OPENBLAS/MKL_NUM_THREADS=1`、`PYTHONHASHSEED=42`,并把 `tools/mcp_shared/determinism/`
    加入 `PYTHONPATH`,由 `sitecustomize.py` 在 torch 导入前生效、在树自身 `set_seed` 之后再次锁定
    strict/TF32 off/matmul highest,同时固定 sklearn KMeans(`random_state=seed, n_init=1, lloyd`,
    单线程 fit)和 DataLoader generator。唯一 opt-out 是 `GENREC_ALLOW_NONDETERMINISTIC=1`,必须在
    status 中显示 `nondeterministic_opt_out: true`;没有静默降级。
    - Stage2:`stage2_start` 的 worker 冻结源码后直接 Popen 正式训练;不跑一轮 entry smoke,不跑
      2×10-epoch probe,不写 `determinism_gate`。
    - Stage3:`stage3_start` 在碰撞率、SID quality 和归档绑定检查后直接 Popen 正式 150-epoch;
      不生成 2-epoch harness,不跑 2×2-epoch probe,不写 `determinism_gate`。
    - `stage2_status`/`stage3_status` 暴露 `deterministic`、`nondeterministic_opt_out`、
      `bootstrap_version=issue987.v1`、`bootstrap_env_sha256`;Stage3 的 `launch` 另报 `fast`/`compile`。
    - 手动复核仍可用 `stage2_determinism_phase_a`;它不再属于正式启动路径。
103. **`GENREC_COUNT_ONLY=1` 只保留整数层命中,不产生任何归档 trace。** 默认 `False`;开启时强制
    `SID_PREDICTION_DUMP=False`、`RECORD_DECODE_TRACE=False`,`evaluate()` 只累加
    `L1/L2/L3_survived` 与 `hit`,由 rank0 汇总写入 `test_final.json` 的 `layer_hits`(L1/L2/L3/full、
    首失、`L2|L1`、`L3|L2`,分母 0 记 null)。不写 `decode_trace_shards/`、`decode_trace.npz`、派生表、
    manifest、predictions,不调用 `merge_existing_trace.py`/`decode_trace.py`,不 replay。
    默认 trace 路径行为不变。计数口径必须有独立对照(现有 `decode_trace.npz` 的
    `L*_survived`/`hit` 求和)并写入 `results/research/issue990/` 类证据目录。
104. **Stage3 加速的默认与边界。** 正式/归档 Stage3 使用严格确定性、训练 `compile=False`、infer batch
    512。Issue #989 的 Phase A 结论:严格 + 训练 compile 自身可复现,但与 eager 基线 loss/checkpoint
    不同(不同数值路径),约 18.6 冷 / 15.6 暖 s/epoch,不是默认;若启用必须重建基线,禁止与旧结果混比。
    推理 compile 的 R@5/NDCG 与 eager 不一致且更慢,禁止使用。infer batch 1024 指标逐位一致、约省
    8% test-only wall,只能作为可选,默认仍 512。`FAST=True + compile` 的 6.65 s/epoch 不与确定性基线
    可比。诊断性 test-only 可用 `NUM_EPOCHS=0 + TEST_ONLY_CKPT`(现有 SID/checkpoint),但必须走
    COUNT_ONLY 或显式关 trace,不得作为归档证据,也不得为诊断重跑 150 epoch。

## 19. MCP 阶段入口(2026-12-21)

105. **强制 MCP 阶段入口(owner 指令)。** 所有新生成、重跑与正式证据必须使用对应编号的 MCP 入口，禁止绕过 MCP 直接调用底层脚本或 trainer：
    - **target 坐标**：必须通过 `stage2` MCP 的 `stage2_generate_target` 生成，并使用其返回的 target 文件 sha256、content digest 与 manifest 作为下游绑定凭证；禁止直接运行本地 target builder 脚本替代。
    - **SID**：必须通过 `stage3` MCP 的 `stage3_start` 启动正式 SID/RQ-VAE 训练，并用 `stage3_status` 监控到完成；禁止直接调用底层 Stage2 trainer 或绕过 MCP。
    - **T5**：必须通过 `stage4` MCP 的 `stage4_start` 启动正式 T5 训练，并用 `stage4_status` 监控到完成；禁止直接调用冻结 T5 trainer 或绕过 MCP。
    - **数据收集/诊断**：使用 `stage5` MCP（`stage5_collect` 等）。
    上述 MCP 编号与仓库历史目录名（`stage2_RQ-VAE`、`stage3_T5Train` 等）解耦；任何绕过对应 MCP 直接生成或启动的结果不得作为正式证据。MCP 未加载时先执行 `/mcp reload` 或重启 omp，不得以未加载为由绕过 MCP。

## 19a. 动态词表(2026-12-21 owner 指令)

106. **Stage4 恢复动态词表机制。** 禁止使用固定 unified vocab/EOS 常量；每个实验组根据自身 SID 文件自动确定
    `max_sid_token = max(raw_sid + 1)`，并据此派生 `semantic_vocab_size=max_sid_token`、
    `base_user_token=semantic_vocab_size+1`、`eos_token_id=base_user_token+n_user_tokens`、
    `vocab_size=eos_token_id+1`。不同 SID 允许拥有不同词表大小；禁止截断 SID、禁止用固定上界挤压低码组、
    禁止为对齐单一词表而重训只作形式一致性的对照。该规则覆盖旧 §19/#1206 中的统一固定 layout 要求。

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
