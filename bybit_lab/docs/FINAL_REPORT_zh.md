# Bybit SMC v5 滚动样本内外研究与多方案回测最终报告

日期：2026-12-22 UTC  
代码仓库：`/home/da/桌面/iflow/SMC_Bybit/bybit_lab`（git master）  
共享产物：`/home/da/桌面/iflow/SMC_Bybit/bybit_lab/artifacts/`

## 1. 结论摘要（先给可上线判断）

**不能上线实盘交易。** 在严格无前视的 58 个月滚动切片协议下（每月上半月样本内训练、下半月样本外验证），基线 Bybit SMC v5 以及五个研究方案（甲/乙/丙/丁/戊）全部 **0/58 个月** 同时满足 IS 胜率 >60% 且 OOS 胜率 >60%。

| 方案 | IS 胜率 | OOS 胜率 | OOS 净盈亏 (USDT) | 达标月数 (IS>60 且 OOS>60) | 上线判定 |
|---|---:|---:|---:|---:|---|
| 基线 Bybit v5（月训，保守盘中） | 41.22% | 39.16% | −284,258 | 0/58 | 不通过 |
| 甲 TP2 限价 → 市价 | 41.22% | 39.16% | −299,777 | 0/58 | 不通过；市价更差 |
| 乙 A 首次回 TP1 平（当前） | 41.22% | 39.16% | −284,258 | 0/58 | 不通过 |
| 乙 B 保留原 SL 等 TP2 | 35.38% | 32.87% | −550,393 | 0/58 | 不通过 |
| 乙 C TP1 后 ATR 跟踪止损 | 41.47% | 39.30% | −747,546 | 0/58 | 不通过 |
| 乙 D TP1 后结构保护 | 39.99% | 37.71% | −589,717 | 0/58 | 不通过 |
| 丙 15m 在线奖励模型（约 4h 更新） | 41.00% | 39.07% | −235,707 | 0/58 | 不通过 |
| 丁 1h/4h EMA 多频共振过滤 | 42.47% | 38.30% | −388,293 | 0/58 | 不通过；过滤后更差 |
| 戊 E2E ML block_is（IS 为样本内拟合） | 73.05%* | 40.53% | −24,358 (止损关停后) | 0/58 | 不通过；70% 未达 |
| 戊 E2E ML expanding（过去数据滚动） | 50.40% | 39.75% | −96,309 | 0/58 | 不通过 |

\* 戊 `block_is` 的 IS 73.05% 是在同月 H1 标签上拟合后在 H1 上回测的样本内结果，不代表可交易胜率；其 OOS 回到 40.53%。

- 所有方案 OOS 胜率集中在 38.3%–40.5%，与基线 ~39% 同一水平；没有任何方案产生可泛化的 15m 方向边际。
- 成本吞噬严重：基线 OOS 毛利 +352,213，手续费 −636,471，净 −284,258；IS 手续费 620,445 对毛利 752,949。
- Bybit 上即使只训练 `u_max/c_max/min_score`，58/58 个月选出的门控参数都与 OKX v5（0.30/0.30/60-58）不同（多数为 u=0.25、c=0.35、min_score=50），但胜率仍在 41% 左右；全样本门控阈值诊断（min_score 60–90、u 0.20–0.25）胜率最高仅 41.1%，说明仅靠 u/c/score 无法把胜率推到 60%。

## 2. 目标与验收定义

用户目标：
1. 把 `SMC_v4` 从 OKX 适配到 Bybit（BTC/ETH/SOL/BNB USDT 线性永续），用 NautilusTrader 回测，使用 `/home/da/桌面/iflow/database/03_governed_lake/v2_parquet_lake/crypto/bybit_perpetuals/` 内 5 年数据（实际路径是 `database`，用户写的 `databas` 为笔误）。
2. 滚动样本内外：上半月 IS 训练、下半月 OOS 验证；禁止 look-ahead / 偷看；IS 与 OOS 滚动胜率都 >60% 才可上线；至少每 2 个月切片/训练一次。
3. 分支研究：甲 TP2 限价改市价；乙 退出机制 A/B/C/D（先记录 MFE/MAE 与 TP1 后路径）；丙 每轮 15 分钟打分 + 约 4 小时在线奖励模型；丁 1h/4h EMA 多频共振过滤；戊 E2E ML 15m 盘口/bar 判断，稳定 PnL、滚动胜率 >70%，崩溃时自动下线重训。
4. 用 `BYBIT-DEMO-001_trades.csv` 事后核对，禁止拟合；每个回测保留逐笔交易记录与对应参数。

验收谓词：某方案在严格因果滚动协议下，IS 与 OOS 胜率同时 >60%（本文取扣费后每回合净盈亏 >0 为胜），且有逐笔 CSV、参数、可复现脚本与独立审计；未满足即禁止上线。

## 3. 数据、协议与修正记录

- 数据：Bybit 线性永续 15m/30m/1h/4h，4 标的，2021-12-21 19:30 UTC 至 2026-12-21 19:00 UTC，每标的 15m 175,295 根，0 缺失网格；仅 OHLCV（**无历史 L2 盘口、无资金费、无逐笔成交**）。
- Bybit 合约规格（Bybit V5 接口 2026-12-22 抓取）：BTC qtyStep 0.001 / ETH 0.01 / SOL 0.1 / BNB 0.01，minNotional 5 USDT，价格 tick 0.1/0.01/0.01/0.01；费用 maker 2.0 bps、taker 5.5 bps（由 demo CSV 反算核对）。
- **协议修正（重要）**：最初采用 2 个月块，IS=两个月各自 H1、OOS=各自 H2。该设计会用第 2 个月 H1 的未来数据去选择第 1 个月 H2 的参数，存在跨月 look-ahead。发现后全部撤回，改为严格 **按月协议**：2022-01..2026-10 共 58 个月；IS=当月 1–15 日（H1），OOS=当月 16 日–月末（H2）；每月重训（频率高于“至少每 2 个月”要求），参数仅用当月 IS 选择后冻结，再评估 OOS。旧的 pair 结果目录保留作审计痕迹并标注 superseded。
- 冻结几何（不因胜率调参）：ATR14/50、EMA20/50/96、VOL SMA20、回踩 0.5 ATR、入场偏移 0.20 ATR、SL=max(1.5×ATR14, 0.5%×价格)、TP1=1.5R 平 30%、TP2=2.0R 平 70%、策略 A 首次回 TP1 平剩余、单标的风险 1%、3 连亏冷却 48 根、最多 4 并发；训练只改 u_max/c_max/min_score。
- 盘中约定：15m OHLC 无法确定影线顺序，规范口径用保守模式（同 bar 同时触及 SL 与 TP 时 SL 先成交）；Nautilus 原生撮合为 TP 优先，仅用于带“nautilus”参数的一致性验证。
- 因果性验证：
  - 特征前视突变测试（改未来 bar，探针及之前特征不变）通过；
  - 增量特征与向量化特征逐 bar 一致；
  - 逐笔时间戳：`signal_ts < entry_ts <= exit_ts`，无边内入场、无负持仓；
  - 各分支额外因果测试（MTF 对齐、swing 确认、在线标签成熟度等）；
  - TLA+ 状态机 `formal/SMCRound.tla` 用 TLC 2.19 检查 32 个可达状态，0 违例（验证数量守恒、冷却期禁开仓、TP2 需先 TP1、成交界限、保守 SL 优先等结构不变量）。

## 4. Bybit 基线 v5 回测结果（58 个月，严格月协议）

产物：`artifacts/baseline_monthly/`（`summary.json`、`is_trades.csv`、`oos_trades.csv`、`all_trades.csv`、`selected_params_by_block.json`）。

| 指标 | IS (H1) | OOS (H2) |
|---|---:|---:|
| 回合数 | 11,178 | 11,418 |
| 胜回合 | 4,608 | 4,471 |
| 胜率 | 41.22% | 39.16% |
| Wilson 95% 下界 | 40.31% | 38.27% |
| 毛利 (USDT) | +752,949 | +352,213 |
| 手续费 (USDT) | −620,445 | −636,471 |
| 净盈亏 (USDT) | +132,504 | −284,258 |
| 最大回撤 | 86,610 | 363,456 |
| 右尾占比（前 10% 盈利/总盈利） | 0.191 | 0.187 |

- 58 个月中 IS>60% 仅 1 个月（最高 60.87%，小样本），OOS>60% 0 个月（最高 48.10%），同时满足 0/58。
- 回合结果结构：约 59–60% 直接止损、约 19–20% TP1+回落、约 20% TP1+TP2；这说明胜率由“到达 TP1 且剩余不被止损”的概率决定。
- 参数训练：58/58 个月门控参数异于 OKX v5；多数月份选 u=0.25、c=0.35、min_score=50（46/58），其余为 (0.20,0.30,50) 10 个月、(0.35,0.35,50) 1 个、(0.35,0.30,50) 1 个。全样本阈值诊断显示胜率上限约 41.1%（`artifacts/baseline/threshold_diagnostic_fullperiod.csv`）。

## 5. NautilusTrader 适配与一致性验证

产物：`artifacts/branches/nautilus_parity/`。修复了：
- 订单从 bar t 收盘创建后绝不在同一 bar 成交（合成测试：提交 ts 1735689600000，成交 ts 1735690500000，成交价 98.0，pass）；
- entry 使用原生 Nautilus 限价单 + GTD 过期；退出逻辑按保守盘中规则在 `on_bar` 复刻（消除原生 same-bar high-first 与拒绝单问题）；
- 预热 EMA/ATR 从预计算特征边界注入，消除 300 根预热残留；共享全局 balance/margin 账本；修复 reduce_only 拒单与部分成交重复处理。
- 一致性窗口（`intrabar_mode="nautilus"`, `portfolio_mode="independent"`, min_score=60）：
  - 2025-01-01..2025-02-01：sim 137 / Nautilus 135 回合，入场重叠 135/135，结果一致率 100%，胜率 40.15% vs 39.26%，拒单 0；
  - 2026-09-01..2026-10-01：sim 138 / Nautilus 138，重叠 138/138，结果一致率 100%，胜率 35.51% vs 35.51%，拒单 0。
- 剩余差异：2025 窗口少 2 个边界回合（最小名义/尺寸路径依赖）；净盈亏有 1–3% 级别误差；Nautilus 中对退出采用 bar 级复刻，入场为原生撮合；`parity_summary.json` 中 `2025-01-01..2025-02-01_conservative` 行数值与第一行相同（脚本复用，非独立 conservative 运行），保守口径结果以模拟器为准。

## 6. 各分支详细结果

### 6.1 甲：TP2 限价改市价（`artifacts/branches/jia_tp2_market_monthly/`）

隔离测试：门控参数冻结自基线 IS 选择，仅改 TP2 成交方式。limit 与 market 胜率完全相同（IS 41.22% / OOS 39.16%，0 回合翻转盈亏符号），差异只在成本。

| 变体 | IS 净盈亏 | OOS 净盈亏 | OOS 手续费 |
|---|---:|---:|---:|
| limit（基线） | +132,504 | −284,258 | 636,471 |
| market (0 bps 滑点) | +115,981 | −299,777 | 651,428 |
| market (2 bps) | −28,888 | −445,173 | 642,334 |
| market (5 bps) | −239,124 | −655,652 | 629,020 |

- market_0bps 相对 limit：IS 费用多 15,509，OOS 多 14,957；胜率零变化。
- **交叉审查发现并已在报告中披露**：当前模拟器仅把 TP1 之后的 TP2 腿（1,543 腿）改成 taker；同 bar TP1+TP2 的 3,081 腿仍为 maker `TP2`，实际转换比例仅 33.37%，因此上述成本差是“全量 TP2 改市价”的**下界**；isolated TP2_MARKET 费用增量约 32,412。demo CSV 中所有 TP2 腿均为 maker（2.0 bps），无 taker TP2 样本。
- 结论：TP2 改市价不会改善胜率，只会增加费用/滑点成本；建议保持限价。

### 6.2 乙：退出机制 A/B/C/D（`artifacts/branches/yi_exits_monthly/`）

门控参数冻结自基线；C 的 trail_atr_mult∈{0.5,0.6,0.7,0.8}、D 的 lookback∈{2,3} 仅在 IS 选择；A/B 无额外参数。逐笔记录 MFE/MAE 与 TP1 后路径（`all_trades.csv`、`legs.csv`）。

| 策略 | IS 胜率 | OOS 胜率 | IS 净盈亏 | OOS 净盈亏 | OOS 最大回撤 | 达标月数 |
|---|---:|---:|---:|---:|---:|---:|
| A 首次回 TP1 平剩余（当前） | 41.22% | 39.16% | +132,504 | −284,258 | 363,456 | 0/58 |
| B 保留原 SL 等 TP2 | 35.38% | 32.87% | −156,426 | −550,393 | 592,633 | 0/58 |
| C TP1 后 ATR 跟踪止损 | 41.47% | 39.30% | −325,018 | −747,546 | 780,852 | 0/58 |
| D TP1 后结构保护 | 39.99% | 37.71% | −146,702 | −589,717 | 630,279 | 0/58 |

- 在 A 触发 TP1 回落的样本中，改用 B 后有 2,408 次能到 TP2，但也有 1,099 次回到 SL；A 以 100% 锁定 1.5R 并以更低回撤和更高净期望胜出。
- C/D 虽略提高右尾占比（0.203/0.206 vs A 0.187），但净亏损显著扩大；在当前几何与成本下，A 是最优。
- 说明：简报中“首次回落 TP1 过于敏感”的 27 秒案例未在 5 年整体统计上得到支持；A 建议保留。`best_policy` 标签由 OOS 指标取最大（仅报告标签，评估未用 OOS 调参；A 在 IS/OOS 及净期望均占优），交叉审查已指出该表述风险。

### 6.3 丙：15 分钟在线奖励模型（`artifacts/branches/bing_online_monthly/`）

- 设计：15m 因果特征（SMC 特征 + 1h/4h 上下文 + 价格/量/波动代理），预测未来 H=4 bar 方向；使用 matured labels 在线更新（logistic/SGD，每 16 bar≈4h 更新一次；窗口受限；无全局 scaler 拟合未来）。只允许与 SMC 方向一致且概率超阈值的信号入场。
- 交叉审查发现并修复：原 `warmup/step` 用特征 bar 的 `close_ms[j]` 而非结果 bar `close_ms[j+H]` 摄取标签，存在 off-by-H 前视（每窗口约 4 条样本）；修复后新增 label maturity 测试（451,644 样本检查，max lead 0.0 bars，0 违例）。
- 结果：IS 7,156 回合，胜率 41.00%，净 +70,587；OOS 7,233 回合，胜率 39.07%，净 −235,707；0/58 月达标。因果性测试 feature shuffle / label maturity / trade causality 全部通过。
- 结论：预测方向与 SMC 过滤未带来 OOS 边际；OOS 仍 ~39%。

### 6.4 丁：1h/4h EMA 多频共振过滤（`artifacts/branches/ding_mtf_monthly/`）

- 变体 V0 无过滤、V1 1h 趋势、V2 4h 趋势、V3 1h+4h、V4 4h EMA96 体制+1h、V5 1h EMA20/50；因果对齐：`merge_asof` 向后匹配 `higher_tf_close_ms <= 15m_decision_close_ms`，并做未来突变测试与门控字节级一致测试（222==222 回合）。
- 每月在 IS 仅选择变体后 OOS 评估（V1 选 15 次、V2 10 次、V3 5 次、V4 8 次、V5 20 次）。
- 结果：IS 7,753 回合、胜率 42.47%、净 +373,529；OOS 7,553 回合、胜率 38.30%、净 −388,293；OOS 最大回撤 430,512；0/58 月达标（IS>60% 3 个月，OOS>60% 0 个月）。
- 过滤减少约 31–34% 交易，但 OOS 胜率反而由 39.16% 降至 38.30%，净亏损扩大；1h/4h EMA 共振不能解决方向边际问题。

### 6.5 戊：E2E ML 15m 决策与自动下线（`artifacts/branches/wu_e2e_monthly/`）

- 特征：60 个因果特征（收益/动量、波动、量价、CLV/成交失衡代理、SMC 上下文、1h/4h 上下文、跨资产 regime）+ 4 个标的哑变量；LightGBM 二分类未来 H=4 bar 方向；阈值在 IS 按净期望选择；冻结 SMC 几何。外部 Kaggle/HF 探测（`external_probe.md`）：未找到可直接使用的 Bybit 永续 15m 模型或历史 L2 订单簿数据；现有数据集多为 Binance 或现货，存在交易所不匹配。
- 结果：
  - `block_is`（同月 H1 标签训练、H1 评估为样本内，H2 为干净 OOS）：IS 19,015 回合 / 73.05%（样本内过拟合）/ 净 +21.04M；OOS 2,075 回合 / 40.53% / 净 −24,358（自动下线开启）；关闭下线时 OOS 16,469 回合 / 40.2% / 净 −426,270。
  - `expanding`（用 H2 开始前全部过去标签训练）：IS 10,179 回合 / 50.40% / 净 +2.86M；OOS 1,897 回合 / 39.75% / 净 −96,309（自动下线开启），关闭时 OOS 9,995 回合 / 40.1% / 净 −301,300。
  - 0/58 月 IS>60 且 OOS>60；70% 目标未达到。自动下线规则（30 回合滚动，WR<50% 或滚动净盈亏 <−1000 USDT 暂停 48 bar）确实把 OOS 亏损从 −426k 缩到 −24k（约 94%），但实现胜率仍 40.5%，本质是止损不是 alpha。
- 因果性：未来突变特征/预测/信号不变；标签截止 `label_close_ms < H2_start`；逐笔时间戳测试通过。
- 结论：无历史盘口数据，bar 代理特征没有产生 >60% 胜率；自动下线机制有效但无正边际、不可上线。

## 7. 与 BYBIT-DEMO-001 实盘成交核对（仅事后核对，未拟合）

产物：`artifacts/demo_reconcile/`（`reconcile_summary.json`、`reconcile_rounds.csv`、`reconcile_round_matches.csv`）。

- CSV 原始 17 行成交；按同标的/方向/同 open_time_ms 合并为 16 个持仓回合：9 胜 7 负（按 realizedPnl>0 为 56.25%），总 realizedPnl +6.12 USDT，总手续费 −43.97 USDT，毛利 +50.10 USDT，费用占毛利 87.8%。
- 费率反算：maker-only 回合 2.00 bps（双边合计）；maker+taker 止损回合 3.74–3.76 bps；taker+taker 一行 5.50 bps。与模拟器 maker 2.0 bps/side、taker 5.5 bps/side 一致。
- 用冻结 v5 参数回测 2026-11-01..2026-12-21，在 demo 窗口得到 15 回合（胜率 40%，净 −411 USDT）；与 CSV 回合按同标的、同方向、入场价差 <0.3% 且时间差 <2h 匹配到 11/16，其中 10/11 胜负结果一致；SOL 2026-12-18 22:01 一笔 CSV 为盈利 TP1/TP2，回测为 STOP_LOSS，属于未解决差异（样本小、无历史信号/SL 日志，不据此调参）。
- 小样本 56.25% 胜率不能作为上线依据（且回测同窗口仅 40%）。

## 8. 多 Agent 组织、讨论与交叉审查

- 6 个独立 herdr pane/worktree（w1:p3..p8）：`nautilus-parity`、`jia-tp2-market`、`yi-exits`、`bing-online`、`ding-mtf`、`wu-e2e`；每个分支独立代码目录 `branches/<name>/`，共享数据/缓存/产物，互不覆盖。
- 讨论记录：`artifacts/discussion/README.md`（种子问题）及各 worker 的 critique（`bing_online.md`、`ding_mtf.md`、`jia_tp2_market.md`、`wu_e2e.md`、`yi_exits.md`）。
- 互相审查记录：
  - `review_jia_of_ding.md`：PASS（指标重算、时间窗、MTF 对齐因果性、SQL/报告一致）；
  - `review_ding_of_jia.md`：ISSUES minor（发现 partial TP2→market 未披露、直接费用标签不精确、0 翻转仅抽查）；作者已在 monthly 报告中修正；
  - `review_bing_of_yi.md`：核实 A/B/C/D 与因果测试，指出 `best_policy` 用 OOS 标签的报告风险（非评估调参）；
  - `review_yi_of_bing.md`：发现丙 off-by-H 标签成熟度前视（真实因果缺陷），丙已修复并重跑；
  - 协议修正：所有 worker 在发现 2 月块 lookahead 后切换月协议重跑；戊 worker 也自行发现 expanding 训练窗泄漏并修复。
- 独立抗幻觉审计：见 `artifacts/audit/INDEPENDENT_AUDIT.md` / `audit_results.json`（与本报告同时产出）；自动化审计 `scripts/run_audit.py` 已通过（特征因果、增量一致、各产物 summary 与 CSV 重算一致、逐笔时间戳因果、Nautilus same-bar 与一致率检查）。

## 9. 最终上线决策

**禁止上线交易（NO-GO）。** 理由：
1. 所有方案 0/58 月通过 IS>60% 且 OOS>60% 门禁；OOS 胜率最高 40.53%，远低于 60%/70%。
2. 基线 OOS 净亏损 −284k USDT（100k 初始权益、持续复利口径下会爆仓），手续费 > 毛利。
3. 甲（市价 TP2）、丁（MTF）、乙 B/C/D、丙、戊均未改善 OOS 胜率/净期望；乙 A 是当前最优退出。
4. 实盘 demo 仅 16 个合并回合、56.25% 小样本，且同期回测 40%，不能作为上线依据。
5. 若要继续：需要新的方向边际来源（订单流/L2/资金费、跨所微观结构、模型结构变化），并在严格月协议下重新验证；不得通过调整 TP/SL/30-70 几何或事后筛单拉高胜率。恢复上线至少需连续滚动多月 IS/OOS 胜率 >60% + 正净期望 + demo/小资金前瞻样本达标。

## 10. 复现命令与产物索引

```bash
cd /home/da/桌面/iflow/SMC_Bybit/bybit_lab
python3 scripts/run_baseline_monthly.py          # 严格月协议基线 (~146s)
python3 scripts/run_demo_reconcile.py            # 实盘 CSV 事后核对
python3 scripts/run_audit.py                     # 因果 + 产物一致性审计
python3 -m pytest tests/test_foundation.py -q    # 4 tests (含 Nautilus 一致性)
# 分支
python3 branches/jia_tp2_market/run_tp2_market.py --monthly
python3 branches/yi_exits/run.py
python3 branches/bing_online/run_monthly.py --workers 4
python3 branches/ding_mtf/run.py
python3 -c "from branches.wu_e2e.run_monthly import main; main(variants=('block_is','expanding'), processes=4)"
# Nautilus 验证
python3 scripts/run_nautilus_validation.py
# TLA+
cd formal && java -XX:+UseParallelGC -cp /tmp/tla2tools.jar tlc2.TLC -cleanup -config SMCRound.cfg SMCRound.tla
```

关键路径：
- 协议与模拟器：`smc/rolling.py`（MonthlyBlock / generate_monthly_blocks）、`smc/simulator.py`、`smc/nautilus_engine.py`、`smc/causality.py`；
- 基线：`artifacts/baseline_monthly/`；
- 分支：`artifacts/branches/{jia_tp2_market,yi_exits,bing_online,ding_mtf,wu_e2e}_monthly/`、`artifacts/branches/nautilus_parity/`；
- 旧 pair 协议：`artifacts/baseline/`、`artifacts/branches/*`（无 `_monthly`，已标记 superseded）；
- 审计：`artifacts/audit/`；实盘核对：`artifacts/demo_reconcile/`；正式模型：`formal/`。

## 11. 已知限制

- 仅有 15m/1h/4h OHLCV，无 Bybit 历史 L2 盘口/资金费/逐笔成交；戊的“盘口判断”只能使用 bar 代理特征（CLV、成交量/成交额 z、taker 买卖失衡代理）。
- 15m OHLC 无法重放 bar 内路径；保守模式在 SL/TP 同 bar 冲突时判 SL，可能与真实逐笔不一致；Nautilus 原生撮合为 TP 优先，两者已分别量化。
- 严格月协议下每月 IS 仅半个月，部分月份样本较少；胜率估计存在抽样噪声（已给出 Wilson 下界）。
- Nautilus 一致性测试了两个 1 月窗口（100% 结果一致，2025 窗口少 2 个边界回合）；未对全部 58 个月逐月跑 Nautilus。
- 戊的 IS 73% 为样本内拟合，不代表泛化；其 expanding IS 50.4% 更接近真实泛化水平，但 OOS 仍 ~40%。
- 外部 Kaggle/HF 探测仅做 web 搜索未下载大数据集；未使用 Kaggle/DeepSeek/HF 密钥。


## 12. 独立抗幻觉审计结论（IndependentAudit）

审计脚本与原始结果：`artifacts/audit/independent_audit.py`、`audit_results.json`、`INDEPENDENT_AUDIT.md`。

- 结论：`baseline_monthly`、`jia_tp2_market_monthly`、`yi_exits_monthly`、`bing_online_monthly`、`ding_mtf_monthly`、`wu_e2e_monthly`、`nautilus_parity`、`demo_reconcile` 全部 **VERIFIED**。
- 重算：所有月度分支 IS/OOS 指标用 `smc.metrics.round_metrics` 从 CSV 重算与 summary 一致（误差 <1e-9）；所有 CSV `win == (net_pnl>0)`、`entry_ts > signal_ts`、时间窗归属 0 违例；每个交易行含 params_hash 与 u_max/c_max/min_score；selected_params 键均为 58 个月 YYYY-MM。
- 无偷看：基线 58/58 月参数等于 IS grid argmax；丙标签成熟度代码与独立探针复核 max_lead=0、0 failures（451,644 检查）；丁 MTF 因果与 6 探针复核通过；甲/乙冻结基线参数且 C/D 只在 IS 选参；demo CSV 只在 reconcile 脚本被读取，从未用于拟合。
- 置入失败对照组：三项全部有效——篡改 summary net_pnl (+1000) 被重算检查判失败；构造 same-bar entry 被时间检查判失败；构造 future timestamp 被窗口检查判失败。
- 审计发现并已修复的问题：
  - 戊 `all_trades.csv` 原含两个 variant，与 headline primary `block_is` 不一致 → 已改为 primary-only（21,090 行 = 19,015 IS + 2,075 OOS），全量双 variant 另存 `all_trades_all_variants.csv`，并同步修补生成脚本；
  - 戊 `causality.json` 的 label_cutoff 原来自 29 个旧 pair 块 → 已改为 58 个月度块重跑（oos_train_leaks=0）；
  - README 底部旧 29 块基线数字 → 已更新为月协议 58 月基线与 SUPERSEDED 说明；旧产物目录已加 SUPERSEDED.md；
  - 丙 off-by-H 标签成熟度前视（由乙 worker 交叉审查发现）已修复并重跑。
- 审计保留的限制（不得过度声称）：
  - 甲的 market 2bps/5bps 变体没有逐笔 CSV（只有 summary/每块结果）；
  - 丁的 V1–V5 统一对比只在 summary/variant CSV，主 CSV 只含每月选中变体；
  - 乙的 `best_policy=A` 是用 OOS 指标取最大的报告标签（评估本身未用 OOS 调参；A 在 IS/OOS 均占优）；
  - 戊的 no-halt OOS 汇总只在 summary/report，不在主 CSV；expanding 的 IS 50.40% 仍属样本内；
  - Nautilus 的 conservative 行与第一窗口数值相同（该窗口无同 bar 冲突，保守/乐观一致），并非独立数值验证；before/after fill 时间表未持久化；
  - demo 核对匹配不唯一（17 行 → 10 个 sim 入场，按 ±2h/0.3% 匹配），`reconcile_round*` 为 captain 分析生成，无独立复现脚本。
