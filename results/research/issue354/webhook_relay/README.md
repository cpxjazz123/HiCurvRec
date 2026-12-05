# GitHub issues → 十机制复现巡检（webhook relay）

结构（模仿仓库已有的 relay.t3.codes 钩子形状：公网 HTTPS relay → 本机 agent 触发器）：

```
GitHub repo webhook (issues)
  → https://<quick-tunnel>/hook/<path_secret>
  → relay.py (127.0.0.1:8787，校验 X-Hub-Signature-256)
  → POST http://127.0.0.1:7424/routines/ten-mech-issue-watch/trigger  (Host 重写 + Bearer)
```

## 组件

| 件 | 说明 |
|---|---|
| `relay.py` | 只接受 `POST /hook/<path_secret>`；HMAC 校验；仅 issue `opened/reopened/labeled`；转发 `{"text": ...}`（含 issue 编号/标题/标签/URL） |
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
