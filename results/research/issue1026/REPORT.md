# Issue #1026 报告:ReSID 全量重跑(Stage2 被确定性门禁拒绝,未进入正式训练)

日期:2026-12-10。ARM `TIGER_2018_resid_rq`;候选提交 `d4f26d8a1385`;配置 SHA-256
`10a410e1de5a747c4dd77d5dd6fc8b8e262449f3a3317cdfab68e3ba744b4c2f`(与 `config/train_config.json`
逐字节一致);未改机制代码/配置/seed;未做 Stage4、未上传 R2。

## 1. 首次尝试:仓库根解析错误(已排除)
- 第一次 `stage2_start` 在 2×10-epoch 门禁处两次都以
  `FileNotFoundError: results/stage1_GeneEmbedding/output_2018/sentence_t5.npy` 退出。
- 原因:`train_rqvae.py::_repo_root()` 以同时存在 `stage2_RQ-VAE/` 与 `results/` 为根标记;仓库里有一个
  2026-12-06 遗留的**空目录** `results/results`(0 文件、0 跟踪),使运行快照
  `results/stage2_RQ-VAE/_runs/<id>/<arm>/src` 向上查找时把 `results/` 误判为仓库根。
- 处理:删除该未跟踪空目录(`git ls-files results/results` = 0,`find -type f` = 0);不是机制文件,也不是配置改动。
  重试后门禁不再报路径错误。

## 2. 重试:确定性门禁 fail-closed
- run_id `stage2_504b4c36ec8a4cd7909d5df3b2e1b74b`;status `refused`,`refused="determinism gate failed"`。
- 门禁两次探测均 `exit_code=0`,且两次的 `epoch_loss_sha`、`sid_sha` **完全一致**:
  `epoch_loss_sha=bcc0a74c043c…`、`sid_sha=94ca3825ff34…`。
- 但两次的 `first_batch_sha=null`、`init_sha=null`;该树是离线 GAOQ tokenizer(无 batch 训练、无模型初始化),
  且树内**没有** `scripts/` 入口声明 `DETERMINISM_NO_BATCH_CAPTURE = True`,因此比较器把这两项记为 `False`:
  `compare={"first_batch_sha": false, "init_sha": false, "epoch_loss_sha": true, "sid_sha": true}`。
- `determinism_gate_passed` 要求非 None 的比较项全为 True → 门禁失败,worker 未创建正式训练进程,
  没有 1000-epoch 运行、没有正式 `_runs/<id>/<arm>/result/item_sids.json`。
- 按 Issue 规则**未绕过**:未修改树的入口声明、未手工启动训练、未伪造 PASS。

## 3. 冒烟(仅参考,不作正式结果)
`_conformance` 冒烟 1 epoch:loss 0.057069、`raw_unique` 对应 collision 0.000000、
`used` 三层均满、导出 `[9922,4]`。该产物位于 `results/stage2_RQ-VAE/_conformance/`,不构成正式 Stage2 结果,
也不满足 Stage3 的 immutable `_runs` 要求。

## 4. Stage3
未启动:没有正式 SID,且 Stage3 只接受 `_runs/<run_id>/<arm>/result/item_sids.json`。

## 5. 三列对照
| 来源 | test_R@10 | Δ vs 新基线 0.070400 |
|---|---|---|
| legacy ReSID | 无(#842 未产正式全链结果) | 不可计算 |
| 新基线 | 0.070400 | 0 |
| 本次重跑 | **无(确定性门禁拒绝,无正式 Stage2/Stage3)** | 不可计算 |
