# GitHub issues → 巡检 routines（webhook relay）

结构（模仿仓库已有的 relay.t3.codes 钩子形状：公网 HTTPS relay → 本机 agent 触发器）：

```
GitHub repo webhook (issues)
  → https://<quick-tunnel>/hook/<path_secret>
  → relay.py (127.0.0.1:8787，校验 X-Hub-Signature-256)
  → POST http://127.0.0.1:7424/routines/<routine>/trigger  (Host 重写 + Bearer；fan-out 到全部 routine)
```

## 组件

| 件 | 说明 |
|---|---|
| `relay.py` | 只接受 `POST /hook/<path_secret>`；HMAC 校验；除 issue `closed` 外全部 action 转发到 `config.json.routines` 中的每个 routine；转发 `{"text": ...}`（含 action/issue 编号/标题/标签/URL） |
| `config.json` | `path_secret`、`github_secret`、routine id、hook id、公网 host（**600，已 gitignore**） |
| `update_hook.py` | quick tunnel 换域名后，用隧道日志里的 URL PATCH GitHub hook |
| GitHub hook | `cpxjazz123/HiCurvRec` → id 由 `config.json` 记录，events=`issues`，content_type=json |

## 启动顺序

```bash
# 1) 让 omp 加载扩展并起 pi-routines API 服务（交互会话里执行）
/reload
/routine-server start            # 127.0.0.1:7424
/routine-token generate ten-mech-issue-watch   # 若 token 丢失则重发

# 2) 起 relay 与隧道（本机）
python3 results/research/issue354/webhook_relay/relay.py
cloudflared tunnel --url http://127.0.0.1:8787 --no-autoupdate 2> /path/to/tunnel.log

# 3) 隧道域名变了就同步 hook
python3 results/research/issue354/webhook_relay/update_hook.py /path/to/tunnel.log
```

## 验证

```bash
gh api -X POST repos/cpxjazz123/HiCurvRec/hooks/720840687/pings   # 期望 204
curl -X POST https://<host>/hook/<path_secret> -H 'x-github-event: issues' -d '{}'  # 期望 401
```
签名正确且 pi 服务在跑时返回 `202 {"runId":...}`；无在范围 issue 时该次运行只输出 `[~]`（quiet 抑制）。

## 注意

- quick tunnel 域名**每次重启都会变**，变了必须 `update_hook.py`；长期用请改用 Cloudflare named tunnel 并绑自有域名。
- relay 只监听 127.0.0.1，公网入口只有隧道；`config.json` 含两个密钥，勿入库（已 gitignore）。
- 本机没有 t3 relay 账号（`relay.t3.codes` 的 hook 由 T3 Connect 账号创建），因此这里用 cloudflared quick tunnel 复刻同样的「公网 relay → 本地触发」结构。
- 服务只在 omp 会话存活 + `/routine-server start` 后可用；否则 relay 返回 502，GitHub 会重投。

## 2026-12-05 切换：走 relay.t3.codes（T3 Connect）

现有三条 `relay.t3.codes` webhook 由 T3 Connect 环境创建，结构为
`https://relay.t3.codes/v1/hooks/<endpointKey>/<hook-name>/<secret>`。本机已登录 T3 Connect
（`t3 connect login`，环境已 link），因此改用同一入口：

1. `~/.t3/workflows/ten-mech-issue-watch.ts`（副本：本目录 `t3_workflow.ts`）定义
   `webhook("github")` 触发器，`t3 workflow hooks` 给出 `/api/hooks/wf-.../<secret>` 路径；
2. 公网 URL = `https://relay.t3.codes/v1/hooks/<endpointKey>` + 该路径（去掉 `/api/hooks` 前缀），
   `endpointKey` 取自托管隧道名 `t3coderelay-managedendpoint-prod-<key>` 的最后 16 位；
3. GitHub hook `720840687` 指向当前 workflow hook 的公网 URL（events=issues，JSON，secret 保留）；
   2026-12-05 16:04 已重新 PATCH 到当前路径；
4. 工作流只做一件事：把事件文本 POST 给 `127.0.0.1:7424/routines/ten-mech-issue-watch/trigger`，
   实际检查/完成 issue 仍由 omp 例程执行。

已验证（2026-12-05 16:04）：`closed` 探测 POST 返回 `202` 且被 workflow 跳过（默认 run 列表不显示）；
`reopened` 探测 POST 返回 `202` 并进入 forward 步，因 7424 未监听而
`connect ECONNREFUSED 127.0.0.1:7424` 暂停。触发过滤本身已按“除 closed 外全部”工作。

### 2026-12-05 16:01 T3 持久化

本机没有 systemd user manager（`XDG_RUNTIME_DIR` 为空，`t3 service install` 报
`BootServicePrerequisiteError: [user-manager-unavailable]`），因此不能装成服务。当前用 tmux 常驻：

```bash
tmux new-session -d -s t3 'cd ~ && exec t3 --mode web --no-browser > ~/.t3/t3-server.out 2>&1'
```

- 监听 `127.0.0.1:3773`，workflow `ten-mech-issue-watch@1` 已注册，cloudflared relay 已连（4 条 tunnel connection）。
- 当前托管隧道名 `t3coderelay-managedendpoint-prod-8234878d2fb052d5` → endpointKey `8234878d2fb052d5`。
- `t3 workflow hooks` 给出当前 `/api/hooks/wf-ten-mech-issue-watch.github/<secret>`；若 T3 重启后 secret 变化，
  需重新把 GitHub hook `720840687` 的 URL PATCH 到新的公网路径。
- 仍未完成：omp 会话里 `/routine-server start`（7424）。没有它，workflow 的 forward 步会
  `ECONNREFUSED` 并暂停；启动后可 `t3 workflow resume <run>` 重试。

因此 `relay.py` / cloudflared quick tunnel / `update_hook.py` 仅作为无 T3 Connect 时的备用路径，
现已停用（隧道与本地 relay 进程已停止）；若 T3 服务或 Connect 失效，可改回备用路径。

## 触发范围（2026-12-05 owner 指令）

- **除 issue `closed` 外，所有 issues action 都触发例程**：`opened`、`reopened`、`edited`、`labeled`、`unlabeled`、`assigned`、`unassigned`、`milestoned` 等；只有 `closed` 在 workflow 内 `skip()`。
- 例程自身仍按 open issue 判定是否属于十机制复现：触发后没有在范围的 open issue 时只输出 `[~]`，不会改文件或训练。
- GitHub 仓库 webhook 只能按事件类型（`issues`）订阅，无法只订阅某个 action；非 `closed` 的 action 都会 POST 到 relay 并转发；`closed` 记一条 skipped run（默认 run 列表不显示）。
- 若需要连投递都不要，可禁用该 webhook，改用仓库 GitHub Actions（`on: issues: types: [opened, reopened, edited, labeled, ...]`，排除 closed）转发到同一 relay URL。

## 2026-12-07 新增 `graph-issue-watch`

- 新例程 `graph-issue-watch`（id `iTswJrs4m1b9ux3i-nYvU`）：只处理与十机制复现无关、且属于【图结构监督迭代】的 open issue；无此类 issue 时只输出 `[~]`。
- 触发：`api`（webhook 事件）+ `pulse`（每 1 小时自检）；`maxRunsPerDay=12`。
- `ten-mech-issue-watch` id 现为 `zWyeMEAfF9MQllLCIVOyE`；两者 token 均按 **routine id** 存在
  `~/.pi/agent/extensions/routines/tokens.json`（不是按名字）。
- T3 workflow `ten-mech-issue-watch.ts` 的 `forward` 已 fan-out 到两个 id；任一返回非 202 即该步失败。
- 仍需交互会话执行 `/routine-server start`（7424）；否则两个 API 触发都不可达。`graph-issue-watch` 的 pulse 触发不依赖该 server。
