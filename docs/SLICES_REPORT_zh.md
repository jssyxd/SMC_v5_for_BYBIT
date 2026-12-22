# 两个切片 × 50/50 IS/OOS × 1月/2月/1年加权训练 实验报告

生成：2026-12-22 UTC  
代码：`branches/rework_slices/`（core）、`branches/rework_slices_ablation/`（独立消融）、`branches/rework_slices_audit/`（独立审计）  
产物：`artifacts/rework/slices/`、`artifacts/rework/slices_ablation/`、`artifacts/rework/slices_audit/`

## 协议

- 数据与标的：Bybit 永续 15m，BTCUSDT / ETHUSDT / SOLUSDT / BNBUSDT，UTC 半开区间，数据至 2026-12-21。
- 切片（每个切片按时间分 50% IS / 50% OOS；S1 为 31 天 -> 16d IS/15d OOS，S2 为 15d/15d）：
  - S1 `2026-10-20..2026-11-20`: IS `[2026-10-20, 2026-11-05)`，OOS `[2026-11-05, 2026-11-20)`。
  - S2 `2026-11-20..2026-12-20`: IS `[2026-11-20, 2026-12-05)`，OOS `[2026-12-05, 2026-12-20)`。
- 训练特征窗口（feature bar `close_ms` 必须落在窗口内，半开）：
  - `W_m1` `[2026-11-20, 2026-12-20)` 权重 1.0
  - `W_m2` `[2026-09-20, 2026-11-20)` 权重 0.5
  - `W_1y` `[2025-09-20, 2026-09-20)` 权重 0.1
- 关键因果处理：题面三个窗口与回测切片在日历上有重叠，直接全用会 lookahead-bias。主协议按每个切片的 `T = OOS start` 截断：`label_cutoff_ms = T - max(0, purge_bars - H) * BAR_MS`，H=4、purge_bars=4；仅纳入 `feature close_ms` 在窗口内且 `outcome_close_ms < label_cutoff_ms` 且 `close_ms < T - H*BAR_MS` 的样本。标签成熟探针对所有因果样本 `failures=0, max_lead_bars=-1`；leaky 对照仅作诊断。
- 模型：19 个 `rework_online` 因果特征，`StandardScaler` + `SGDClassifier(loss=log_loss, alpha=1e-4, max_iter=2000, tol=1e-4, class_weight=balanced, random_state=0, shuffle=False)`；训练行按 `(feature_ts_ms, symbol_rank)` 规范排序并记录 `fit_order_sha256`（修复 SGD 对样本顺序敏感导致 core/ablation 不一致的问题）。标签为 H=4 方向收益符号；ML 作为 SMC 门控（阈值 0.50，长 p>0.5 / 短 p<0.5）。SMC 几何/参数冻结为 `params.baseline_params()`（v5 默认），不在 OOS 调参。
- 成本与复利：每腿 maker 2.0 bps / taker 5.5 bps；初始权益 100,000 USDT；主结果 slippage=0 bps，敏感性 2/5 bps（只作用于 taker 退出）；风险按当前权益 1% 计，组合 batch。报告交易已按 IS/OOS 边界 ±purge 修剪。
- 门控（诊断）：IS>=20 笔、OOS>=20 笔、OOS net EV Wilson LCB > 0（旧 WR>60% 不再是主门控）。

## 因果训练样本计数

| 切片 | W_m1 (1.0) | W_m2 (0.5) | W_1y (0.1) | 总行数 | 被因果截断排除 |
|---|---:|---:|---:|---:|---:|
| S1 | 0 | 17,648 | 140,160 | 157,808 | 17,296 |
| S2 | 5,744 | 23,424 | 140,160 | 169,328 | 5,776 |

## 每个切片主结果（recency 加权，slippage=0）

| 切片 | 区间 | 交易数 | 胜率 | 毛利 | 手续费 | 净盈亏 | 净 EV/笔 | EV LCB | 最大回撤 | 收益率 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| S1 | IS | 52 | 48.08% | +10,261.19 | 4,383.78 | +5,877.41 | +113.03 | -199.46 | 0.08% | +5.88% |
| S1 | OOS | 46 | 26.09% | -10,667.16 | 3,494.33 | -14,161.49 | -307.86 | -555.66 | 0.16% | -14.16% |
| S2 | IS | 53 | 39.62% | +5,920.70 | 3,793.62 | +2,127.08 | +40.13 | -278.10 | 0.10% | +2.13% |
| S2 | OOS | 57 | 47.37% | +17,551.18 | 4,324.24 | +13,226.94 | +232.05 | -83.50 | 0.06% | +13.23% |

- **结论：两个切片均未通过门控**（OOS 净 EV LCB 均 <0）。S1 OOS 明显为负；S2 OOS 名义正收益（+13.23%）但样本仅 57 笔，95% LCB 仍为负。S1→S2 OOS 连续复利净收益约 -2.81%（S1 的 -14.16% 后按剩余权益做 S2 的 +13.23%）。

## 无 ML 基线（同 SMC 参数、同费用/滑点/边界 purge）

| 切片 | 区间 | 交易数 | 胜率 | 净盈亏 | 净 EV/笔 | EV LCB |
|---|---|---:|---:|---:|---:|---:|
| S1 | IS | 70 | 40.00% | -1,357.66 | -19.40 | -253.00 |
| S1 | OOS | 78 | 30.77% | -11,685.50 | -149.81 | -359.65 |
| S2 | IS | 55 | 40.00% | +2,406.73 | +43.76 | -270.77 |
| S2 | OOS | 63 | 46.03% | +12,268.50 | +194.74 | -104.44 |

recency ML gate 在 S1 OOS 比无 ML 更差（-14,161 vs -11,686），门控拒绝了 32/78 笔；S2 OOS 略好于无 ML（+13,227 vs +12,269），但两者 LCB 都为负。原始 SMC 候选修剪后笔数 S1 IS/OOS=70/78，S2 IS/OOS=55/63。

## 消融与泄漏对照（slippage=0，OOS 与 recency 对比）

| 变体 | S1 IS EV / OOS EV / OOS LCB | S2 IS EV / OOS EV / OOS LCB | 说明 |
|---|---|---|---|
| recency 1.0/0.5/0.1 | +113.03 / -307.86 / -555.66 | +40.13 / +232.05 / -83.50 | 主协议 |
| uniform 1/1/1 | +90.84 / -313.44 / -581.69 | +65.32 / +189.05 / -115.60 | 去掉近端加权无改善 |
| steep 1.0/0.25/0.05 | -30.03 / -249.61 / -520.64 | +40.13 / +232.05 / -83.50 | 更陡权重不稳定 |
| purge300 | 0 / -1,149.13 / -1,149.13 (n=1) | -189.85 / -654.88 / -1,621.47 (n=6) | 加长 purge 后样本锐减且更差 |
| leaky_full_windows（仅诊断，不接受） | +200.08 / -34.88 / -934.34 (n=9) | +189.47 / +77.63 / -844.55 (n=8) | 训练用了 OOS 后数据，leak 探针失败：S1 max_lead 4,323 bars / S2 1,443 bars；不可用 |
| no_ml | -19.40 / -149.81 / -359.65 (n=78) | +43.76 / +194.74 / -104.44 (n=63) | 无 ML 基线 |

滑点敏感性（主 recency，OOS EV 0/2/5 bps）：S1 -307.86 / -325.13 / -350.73；S2 +232.05 / +214.53 / +188.50；均不影响 NO-GO 结论。

## 因果与审计

- 独立审计：`artifacts/rework/slices_audit/audit.json` / `AUDIT.md`，最终 **PASS**。
- 核心 vs 独立消融：20 个协议匹配 cell（含 no_ml）全部一致（`max diff 0.0`，<1e-6）；规范排序 `feature_ts_ms,symbol_rank` + `shuffle=False` 解决了 SGD 样本顺序敏感造成的之前差异。
- 检查：label maturity probe（因果样本 failures=0，max_lead=-1 bar）、`maturity_mutation_selftest`、4 符号 raw + 19 特征 future-mutilation、trade causality（无 same-bar entry，IS/OOS purge 边界）、训练窗口/权重逐行校验全部通过；leaky 诊断按预期失败并被排除。
- 备注：S1/S2 的 IS 指标是“拟合截至到 OOS 起点（含 IS 内已成熟标签）”的 in-sample 指标，不是独立 OOS；不能拿 IS 指标做部署门控。OHLCV 数据不含资金费率/L2；滑点仅对 taker 退出建模。
- 命令：`python3 branches/rework_slices/runner.py --out /home/da/桌面/iflow/SMC_Bybit/bybit_lab/artifacts/rework/slices`；`pytest -q branches/rework_slices/tests/test_protocol.py branches/rework_slices_ablation/test_ablation.py` → 13 passed；`python3 branches/rework_slices_audit/audit.py --phase precheck` → pass true。
