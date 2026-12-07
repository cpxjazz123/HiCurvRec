## 验收清单冻结（#895）

- Issue body sha256: `807af5f7951eb6da2fe76e75b0391c47e23b98ff3a90843a40594a05aa9c788c`（1659 bytes）。
- `INFRA_MODE = FROZEN`：禁改 `issue855..894`、禁写二进制归档、仅新增本目录；无 Infra 授权。
- **不需要训练**：issue 明确"严格禁训"。
- 机制修改范围 = 空（纯联合封版执行）。

清单 `C1..C5`：C1 预检 issue894（5 passed，`SANITIZED_RESTORE_PASS=true`）；
C2 单入口实跑 34 套件 / 140 tests，要求 140 passed、0 failed/0 skipped；
C3 四项不变量（PDF `4c129a50…`、422 `6bc8d285…`、原始流 `84a39626…`、脱敏流 `f5ea7a72…`）不变；
C4 `issue855..894` 731 文件快照零篡改；C5 交叉核验 pytest 全绿且 `GRAND_CLOSURE_PASS=true`。

执行口径：每套件独立进程 + JUnit；每套件后按运行前快照恢复既有文件并删除新建产物（自动处理 issue875 PDF/`.log`
与 issue864/867/870 临时构建产物）。
