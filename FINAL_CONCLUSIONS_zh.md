# 最终结论（SMC v5 / Bybit）

## 1. 研究结论

在 Bybit USDT 永续 15m、BTC/ETH/SOL/BNB 上，按严格因果协议（特征只用 ≤ t、标签成熟 `close_ms[j+H] <= t`、IS/OOS 边界 purge、含手续费 maker 2.0 bps / taker 5.5 bps 每腿、含复利和滑点敏感性）：

- 自然年滚动 + 复利 + Monte Carlo：expanding / rolling1y 均 **0/5 年门禁通过**；OOS 复利链 100k → 500/474 USDT，总回报约 −99.5%，maxDD ~99.7%；MC P(net≤0) ≥ 99.75%。
- 58 个月度切片：0/58 通过 60% 胜率门禁；OOS 胜率 39.16%、净 −284,258 USDT。
- 两切片 × 1m/2m/1y 近端加权（recency 1.0/0.5/0.1，因果截断）：
  - S1 2026-10-20..11-20，IS 10-20..11-05 / OOS 11-05..11-20：OOS 46 笔、胜率 26.09%、净 −14,161.49、净 EV −307.86、95% LCB −555.66 → **FAIL**。
  - S2 2026-11-20..12-20，IS 11-20..12-05 / OOS 12-05..12-20：OOS 57 笔、胜率 47.37%、净 +13,226.94、净 EV +232.05、95% LCB −83.50 → **FAIL**。
  - 两切片连续 OOS 复利收益约 −2.81%。无 ML 基线 S1 OOS 78 笔 −11,685.50，S2 OOS 63 笔 +12,268.50。
- 去泄漏诊断 `leaky_full_windows` 的数学优势属于 lookahead-bias，不能作为策略有效性的证据；标签成熟度探针显示泄漏时 max lead 数千根 bar。
- 因子挖掘 62 候选、0 幸存；Credal 风格审计全绿、诚实弃权。没有可核验的 Kaggle SMC 正 EV 方案。
- **当前策略不具备可投入真实资金的正期望证据。** 上 VPS 按用户要求部署到 Bybit Demo 账户做前向观察与验证。

## 1b. 第二轮新切片测试（2026-08-20 .. 2026-10-20）

- R1 OOS：2 笔、胜率 0%、净 −1,531.94、EV −765.97、95% LCB −1,517.00 → FAIL。
- R2 OOS：30 笔、胜率 20%、净 −12,774.56、EV −425.82、95% LCB −716.74 → FAIL。
- R1→R2 OOS 复利约 −14.11%；无 ML 基线同样 FAIL；uniform/steep/purge300/leaky 诊断均未产生可信正 EV。TP2 market 变体在 R2 OOS 仅造成约 −1.90/笔的额外费用拖累。
- 独立审计 `slices_r2_audit/audit.json` pass=True；发现同 bar TP1+TP2 的 market 模式仍走 maker TP2（模拟器限制，已披露）以及 market 变体 accepted 标志共用问题（非阻断）。
- 代码：`bybit_lab/branches/rework_slices_r2/`；报告：`docs/SLICES_R2_REPORT_zh.md`。

## 2. TP2 市价单与 USDT 本位下单

- 回测/消融结论：将 TP2 从 maker 限价改为 taker 市价，胜率不变（0 笔翻转），净 PnL 下降，原因是 2.0→5.5 bps 费用成本；真实世界还缺少限价单未成交的逆向选择收益，因此回测是“市价 TP2 的成本下界”。用户明确要求上线采用“TP2 市价单、快速落袋”，因此 live 版本按此实现，同时记录该成本代价。
- 仓位：按 USDT 账户自由权益 × 1% 风险预算 / (价格 × 止损距离) 计算标的数量，按 Bybit `qtyStep` / `minOrderQty` / `minNotionalValue` 对齐；不再使用整数合约张数 `max(1, contracts)`。OKX 时代的 ctVal/minSz 逻辑不再用于 Bybit。

## 3. 完整对话

- `docs/conversations/all_conversations.html`：所有 cwd 位于 SMC_Bybit / SMC_v5_for_BYBIT 的 omp 会话（含子代理、工作树、Herdr worker），用户与助手正文保留，工具/思考可展开；密钥、密码、令牌已脱敏。
- `docs/conversations/space_conversation_full.html`：较早的完整 SMC 空间会话归档（已脱敏）。
- `docs/conversations/legacy_smc_v4/`：SMC v4 会话 HTML/Markdown（已脱敏）。

## 3b. 线上部署状态（2026-12-22 UTC）

- 已部署到 VPS `168.93.224.251` `/opt/smc-v5`：`smc-v5-live.service`（NautilusTrader 1.221.0 + Bybit adapter）、`smc-v5-snapshot.service`（127.0.0.1:8787）、`nginx /smc/`、`smc-v5-monitor.service`（60s 轮询、12h 周期）。
- 初期主网零余额验证已完成并停止（主网 API key 余额 0）；当前生效配置为 Demo Trading。
- 按用户优先级指令切换为 Bybit **Demo Trading** 账户：Demo REST 返回 `retCode 0`，USDT 钱包余额 **5000**（权益约 4994.135）；`BYBIT_DEMO=1` / `BYBIT_BASE_URL=https://api-demo.bybit.com`。主网 live 服务已停止。
- Demo 兼容修复：Nautilus 1.221 Bybit 的 demo 路径会调用 `/v5/asset/coin/query-info`（Demo 返回 10032 不支持）和 `/v5/account/fee-rate`（Demo 返回 10001），以及把公共 WS 指向 `stream-demo`（404）；已在 live 入口分别 patch 货币列表、公开费率回退和公共 WS 指向 `stream.bybit.com`。
- 已发现并修复：VPS 时钟偏差（chrony + recv_window 10s）、零余额 `coin: []` 导致 Nautilus account state 超时（启动前 monkeypatch 注入 0 USDT 行）、snapshot `/v5/order/realtime` 缺 `settleCoin`、snapshot token 导致公开 dashboard 401。详见 `docs/DEPLOYMENT_zh.md`。

## 4. 复现与验证

- `python3 -m pytest -q bybit_lab/branches/rework_slices/tests/test_protocol.py bybit_lab/branches/rework_slices_ablation/test_ablation.py` → 13 passed。
- 独立审计 `artifacts/rework/slices_audit/audit.json` → pass=true（交易/训练/因果/窗口/费用逐项重算）。
- `python3 bybit_lab/branches/rework_slices_audit/audit.py --phase precheck` → pass=true。
