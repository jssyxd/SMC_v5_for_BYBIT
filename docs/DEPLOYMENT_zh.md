# VPS 部署（SMC v5 / Bybit）

目标：Debian VPS `root@168.93.224.251`，NautilusTrader 1.221.x，Bybit USDT 永续主网（API key 属于主网账户 `newnew1`，余额 0），dashboard `http://168.93.224.251/smc/`。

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
