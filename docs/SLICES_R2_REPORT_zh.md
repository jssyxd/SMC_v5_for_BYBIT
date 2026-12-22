# 第二轮新切片测试（R1 / R2，2026-08-20 .. 2026-10-20）

代码：`bybit_lab/branches/rework_slices_r2/runner.py`；审计：`bybit_lab/audit_r2/` + `docs/reports/slices_r2_audit/AUDIT.md`。

## 协议

- R1: IS `2026-08-20..2026-09-05`, OOS `2026-09-05..2026-09-20` (UTC 半开)。
- R2: IS `2026-09-20..2026-10-05`, OOS `2026-10-05..2026-10-20`。
- 训练窗口相对 T=OOS 起点：W_m1 `[T-1m,T)` 权重 1.0；W_m2 `[T-3m,T-1m)` 0.5；W_1y `[T-13m,T-3m)` 0.1。
- 严格因果截断：H=4 bars，purge=4，`label_cutoff_ms=T-max(0,purge-H)*BAR_MS`；仅纳入 `outcome_close_ms < cutoff` 且 `close_ms < T-H*BAR_MS` 的样本；leaky_diagnostic 仅诊断、不接受。
- 模型：19 个因果特征、StandardScaler+SGDClassifier(shuffle=False) 规范排序；阈值 0.5；冻结 SMC 参数；费用 maker 2.0/taker 5.5 bps 每腿；初始权益 100,000； slippage 0 主 + 2/5 bps 敏感性。

## 主结果（recency 加权，TP2 limit 基线）

| 切片 | 区间 | 交易 | 胜率 | 净盈亏 | 净 EV | 95% LCB | 门禁 |
|---|---|---:|---:|---:|---:|---:|---|
| R1 | IS | 7 | 57.14% | +3,626.88 | +518.13 | -459.19 | - |
| R1 | OOS | 2 | 0.00% | -1,531.94 | -765.97 | -1,517.00 | FAIL |
| R2 | IS | 35 | 48.57% | +4,708.29 | +134.52 | -254.62 | - |
| R2 | OOS | 30 | 20.00% | -12,774.56 | -425.82 | -716.74 | FAIL |

- R1→R2 连续 OOS 复利：-14.11%。**两个新切片均 FAIL**。
- 无 ML 基线：R1 OOS 73 笔、净 −12,040.77、EV −164.94（LCB −356.89）；R2 OOS 70 笔、净 +49.17、EV +0.70（LCB −245.63）；同样 FAIL。
- 消融：uniform R2 IS EV +250.99 略高于 recency +134.52，但 OOS 仍负；purge300 样本锐减（R2 OOS 2 笔）；leaky_diagnostic 被拒绝。
- TP2 market 成本（primary recency）：R1 OOS 无差异（2 笔）；R2 OOS EV −427.72 vs limit −425.82（−1.90/笔，净 −12,831.65 vs −12,774.56）；2/5 bps 进一步轻微恶化。
- 审计：`audit.json pass=True, core_pass=True`，14/14 独立 SGD 重拟合一致、59 组指标重算 <1e-6、因果/窗口/费用/交易边界全部通过。遗留两项非阻断发现：(1) 模拟器同 bar TP1+TP2 路径在 market 模式下仍按 maker TP2（新切片 recency_tp2_market 9/16 个 TP2 腿为 maker，报告已列为限制）；(2) market 变体 accepted 标志未与 primary 区分（已作为 ablation 单列）。
