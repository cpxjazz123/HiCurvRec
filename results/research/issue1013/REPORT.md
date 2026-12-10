# Issue #1013 DIGER 全量重跑报告(Stage2 被框架 warm-fork/CUDA 冲突拒绝)

日期:2026-12-10。ARM `TIGER_2018_diger_rq`;锁定提交 `8ee91f7dbb51fe19f9f407b7e670ecf96f15bcea`;config SHA-256 `181554ca3e6fbc9dce355fcb4568cb5541c0196f869a644af626b97825b15ea5`(字节未变)。未做 Stage4/R2,未绕过。

## 1. 两次 MCP 尝试

| 尝试 | run_id | 结果 |
|---|---|---|
| 1 | `stage2_75b8eae5fbdd48d6b69f02d6b17ee895` | `refused`;smoke 第 4 个 warm fork 在 `train_rqvae.py:344 torch.cuda.set_device(0)` 抛 `RuntimeError: Cannot re-initialize CUDA in forked subprocess` |
| 2(重启 stage2 warm daemon 后) | `stage2_ef42f823617540e1838563e87db0955d` | 同一错误,`refused`;未进入正式训练 |

第一次尝试的 conformance smoke 中前 3 个 warm fork 正常(`epoch=1` 均成功导出),第 4 个失败;重启 daemon 后立即复现,说明不是偶发。

## 2. 根因(框架 warm-fork 与确定性 bootstrap 冲突)

- 失败栈:`warm_daemon._run_child` → `runpy.run_path(smoke_entry.py)` → `train_rqvae.main()` → `torch.cuda.set_device(0)` → `torch._C._cuda_setDevice` → `_lazy_init` 拒绝。
- `GENREC_DETERMINISTIC=1` 时,`tools/research/determinism/sitecustomize.py` 在 daemon 的 `import torch` 阶段调用 `torch.cuda.is_available()`,在常驻 daemon 父进程里初始化 CUDA;随后 daemon `fork()` 出训练子进程,DIGER 的 `torch.cuda.set_device(0)` 命中 "forked subprocess" 防护。
- 重启 daemon 会以同样环境重建,故 100% 复现;本 Issue 不允许改机制代码,也未手工绕过 warm daemon/deterministic bootstrap。

## 3. 未产生的产物

- 无 Stage2 结果目录/SID(两次都在 freeze_run 之前失败),因此无 SID SHA-256、collision、逐层占用、checkpoint。
- 未尝试 Stage3(无 SID);未做 Stage4/R2。

## 4. 对照值(仅披露)

| 项 | 值 |
|---|---|
| legacy test_R@10 | 0.078839 |
| 新基线(单卡 base_rq 确定性) | 0.0704 |
| 本次新值 | 无(MCP 在 Stage2 入口/冒烟阶段拒绝) |

## 5. 结论

按 Issue 的 fail-closed 约定记录 status 与原因并关闭;未绕过、未改代码/配置/seed。修复方向属于框架:`sitecustomize` 不应在常驻 warm daemon 的父进程里触发 CUDA 初始化,或 daemon 需在 CUDA 初始化后改用 spawn 启动训练子进程。
