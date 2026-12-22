# VPS 部署（SMC v5 / Bybit）

目标：Debian VPS `root@168.93.224.251`，NautilusTrader 1.221.x，Bybit **Demo Trading**（当前 USDT 5000），dashboard `http://168.93.224.251/smc/`。

## 服务

- `smc-v5-live.service`：`/opt/smc-v5/venv/bin/python /opt/smc-v5/live/bybit_smc_v5_live.py`，工作目录 `/opt/smc-v5`，环境文件 `/opt/smc-v5/.env`（仅 VPS，chmod 600）。
- `smc-v5-snapshot.service`：只读快照 API，监听 `127.0.0.1:8787`，供 nginx `/smc-api/` 反向代理。
- `nginx`：`/smc/` 提供静态 dashboard，`/smc-api/` 代理到快照 API。
- `smc-v5-monitor.service`：12 小时 VPS 监控，60s 轮询服务、日志错误、账本/持仓、网络，写 `/opt/smc-v5/logs/monitor.jsonl` 和 `/opt/smc-v5/logs/bugs.jsonl`；发现服务挂掉自动重启并记录。

## 部署命令（重复执行安全）

```bash
bash deploy/install_vps.sh
```

## 安全

- `.env` 不进入 Git；仅 root 可读（600）。
- 仪表盘只读；不提供下单接口。
- 监控至少 12 小时，期间发现 bug 写入 `bugs.jsonl` 并自动重启服务。

## 实际部署记录（2026-12-22 UTC）

> 初始阶段曾用主网 key（余额 0）验证连通与部署，随后按用户优先级指令切换到 Demo Trading；以下主网零余额条目保留为历史记录，主网服务已停止。

- VPS: `root@168.93.224.251` (Debian 13, `/opt/smc-v5`), repo checked out at `/opt/smc-v5-src`.
- 代码版本: `8f5b493`（含零余额钱包兼容、10s recv window、order/realtime settleCoin 修复）；随后文档/切片更新到 `ff82bdd`。
- 服务：
  - `smc-v5-live.service` active，NautilusTrader 1.221.0 + Bybit mainnet adapter；4 symbols 已加载，warmup 300 bars，4/4 features READY，60s heartbeat，runtime_state.json 正常写入。
  - `smc-v5-snapshot.service` active，`127.0.0.1:8787`；`/health`、`/status`、`/runtime` 返回正常，`errors={}`，账户 `MAINNET / zero_balance=true / totalEquity=0`。
  - `nginx` active；`http://168.93.224.251/smc/` 返回 200，dashboard 在 headless Chromium 中核验通过（标题 `SMC v5 · Bybit 量化监控面板`，显示 ONLINE、MAINNET、零余额仅观察、TP2 MARKET reduce-only、USDT sizing、4 symbols READY）。
  - `smc-v5-monitor.service` active，60s 周期，12h 参数，`monitor.jsonl` 持续写入，健康周期 `bug_count=0`。
- 监控期间发现并修复的真实 bug：
  1. VPS 时钟比 Bybit 快 ~5s，导致 Bybit 返回 `recv_window`/timestamp 错误；安装 `chrony` 并校时，且将 Nautilus recv window 从 5s 扩到 10s。
  2. 零余额 UNIFIED 钱包返回 `coin: []`，Nautilus 1.221 Bybit `_update_account_state` 不生成账户状态导致启动 reconciliation 超时；在 live 启动前 monkeypatch `BybitAccountHttpAPI.query_wallet_balance` 注入 0 USDT 余额行。零余额下策略仍跳过开仓（`insufficient_free_equity`）。
  3. Snapshot `/v5/order/realtime` 缺少 `settleCoin` 参数导致订单查询 10001 错误；已补 `settleCoin=USDT`，`errors` 清空。
  4. Snapshot bearer token 导致公开只读 dashboard 401；已清空 VPS `SNAPSHOT_TOKEN`（服务只监听 127.0.0.1 并由 nginx 只读代理），公开 dashboard 可访问。
- 账户状态：Bybit mainnet API key 属于 `newnew1`，当前 USDT 钱包余额 0；因此服务只订阅/热身/监控，不会提交任何挂单或市价单。若后续充值，策略会按 USDT 风险预算自动开始开仓；上线前需重新评估 NO-GO 研究结论。
- 仪表盘截图：`docs/reports/dashboard_smc_v5.webp`。

## Demo Trading 切换（2026-12-22 07:50 UTC，按用户优先级指令）

- 账户：Bybit **Demo Trading**（用户新提供的 Demo key，`api-demo.bybit.com`），`/v5/account/wallet-balance` `retCode=0`，USDT wallet balance=5000、totalEquity≈4994.135。
- `/opt/smc-v5/.env` 已切到 `BYBIT_ENV=demo`, `BYBIT_DEMO=1`, `BYBIT_BASE_URL=https://api-demo.bybit.com`；Nautilus `BybitExecClientConfig(demo=True)` 使用 `wss://stream-demo.bybit.com/v5/private`（已认证 Connected），公共行情使用 `wss://stream.bybit.com/v5/public/linear`（Demo 没有公开 `stream-demo` 公共 WS，Nautilus 1.221 默认会 404，已在 live 入口 patch URL helper）。
- Demo API 额外兼容修复：
  1. Demo 拒绝 `/v5/asset/coin/query-info`（retCode 10032 "Demo trading are not supported."）导致 Nautilus `BybitInstrumentProvider._load_coins` 失败；启动前 monkeypatch `BybitAssetHttpAPI.fetch_coin_info` 返回 USDT/BTC/ETH/SOL/BNB 内置货币。
  2. Demo 拒绝 `/v5/account/fee-rate`（retCode 10001，空 retMsg）导致 Nautilus instrument provider 失败；启动前 monkeypatch `BybitAccountHttpAPI.fetch_fee_rate` 回退到 Bybit 公开线性永续费率 maker 2.0 bps / taker 5.5 bps（仅在调用失败或空响应时）。
  3. Snapshot `RECV_WINDOW` 改为 10000ms，与 live 一致，避免时钟微小抖动导致 10002。
- 启动日志确认：`Bybit API key authenticated`、`Connected to wss://stream.bybit.com/v5/public/linear`、`Private channel authenticated`、`Connected`、`SMCBybitLiveStrategy: RUNNING`；heartbeat #1 `free_usdt=5000.0000 source=nautilus_account`。
- 主网 live 服务已停止，不再连接主网账户。

### Demo 最终运行状态（2026-12-22 08:00 UTC）

- Demo 连接已确认：`Bybit API key authenticated`、`Connected to wss://stream.bybit.com/v5/public/linear`、`Connected to wss://stream-demo.bybit.com/v5/private`、`Private channel authenticated`、`Connected`、`SMCBybitLiveStrategy: RUNNING`。
- Nautilus account balance: 5,000.00 USDT；heartbeat free_usdt=5000.0000 source=nautilus_account；Demo snapshot status `environment=DEMO`, `totalEquity=4994.135`, `zero_balance=false`, `errors={}`。
- 08:00 UTC 首个 15m 收盘 bar 已进入 `on_bar`：runtime `bars=4`, `last_bar_ts=1797926400000`（2026-12-22 08:00:00Z），4 symbols READY；当前无信号通过（signals=0, entries=0），无持仓/挂单。
- Dashboard `http://168.93.224.251/smc/` 已在 headless Chromium 复核：DEMO / ONLINE，钱包总权益 4,994.1350，可用 USDT 4,994.1350（钱包 5,000），TP2 MARKET reduce-only，USDT sizing，bars 301，Heartbeat 9；截图 `docs/reports/dashboard_smc_v5_demo.webp`。
- `smc-v5-monitor.service` 从 2026-12-22 07:43 UTC 起按 60s 轮询，持续 12 小时（至约 19:43 UTC），写入 `monitor.jsonl` / `bugs.jsonl`；修复后健康周期 `bug_count=0`。监控期间记录的历史 bug 均为已修复项（主网零余额钱包、时钟/recv window、snapshot settleCoin、Demo coin-info/fee-rate/public-WS）。
- 注意：Demo 无公开 `stream-demo` 公共 WS；Nautilus 1.221 默认会给 demo 生成 `wss://stream-demo.bybit.com/v5/public/*` 并 404，故 live 代码在启动前 patch `get_ws_base_url_public` 仅对公共数据回退到 mainnet public WS，私有执行仍走 `stream-demo`。
