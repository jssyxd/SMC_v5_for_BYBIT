# Rework 汇总（中断恢复后完成）

日期：2026-12-22 UTC  
仓库：`/home/da/桌面/iflow/SMC_Bybit/bybit_lab`（master 最新提交见 `git log`）  
所有产物：`artifacts/rework/`，各分支报告见对应目录 `REPORT.md`。

## 结论

所有方案在含手续费（maker 2.0 bps / taker 5.5 bps 每腿）、滑点敏感性、自然年/月度滚动、purge/embargo 边界、标签成熟度（`close_ms[j+H] <= t`）之下仍为 **NO-GO**：OOS 净 EV 置信下界为负，0 个 block/year 通过净 EV 门禁，Monte Carlo 破产概率接近 1。

| 工作流 | 产物目录 | 关键结果 |
|---|---|---|
| 因果门禁工具 | `core_gates/` + `smc/purge.py` | `eligible_indices`/`purge_mask`/`label_maturity_probe`/未来破坏测试；12+1 pytest 全过；已知 off-by-H 泄漏可被探针捕获 |
| 无 ML purged WF 基线 | `wf_baseline/` | 58 月 OOS WR 39.16%，net -284,258；purge 4/300 bars 下结论不变（0/58 net gate） |
| 在线模型 v2 | `online_v2/` | maturity probe max_lead_bars=0 failures=0；uniform OOS net EV -26.61（LCB -48.43）；decay -33.63；4-slice -31.09；recency 无提升，建议丢弃复杂度 |
| E2E v2 + 流式数据 | `e2e_v2/` | shallow LightGBM OOS WR 38.93%，net EV -48.65，0/58 gate；Label B outcome 未超越 Label A；流式 BarStore/FeatureStream 测试通过 |
| 出场/成本单一事实源 | `exits/` | v4(50%+BE) vs v5(30/70 noBE) 冲突已解决为竞争假设；12 月 purged WF 下 v5 A 最优但仍 FAIL；0/12 gate；滑点 0/2/5 bps 全负 |
| 因子挖掘 + Credal 审计 | `factor_credal/` | 62 候选因子 0 幸存；Credal 风格 9 项可执行审计全绿、诚实弃权；AlphaGPT/Credal Transformer 仅借方法 |
| 量化工具栈 | `quant_stack/` + `docs/rework/QUANT_STACK.md` | Qlib .bin 导出回读 0 差异；block-bootstrap MC 门禁；RD-Agent/Qlib 借流程不整套部署；Nautilus 保持执行引擎 |
| 自然年 WF + 复利 + MC | `year_mc/` | expanding/rolling1y 均 0/5（0/4 clean）year gate；OOS 复利链 100k→500/474，总回报 -99.5%，maxDD ~99.7%；MC P(net<=0)>=99.75%，破产概率高 |
| NautilusTrader 适配 | `nautilus/` + `branches/rework_nautilus/` | 11 类阻塞修复（原生 reduce-only SL/TP、no-same-bar 调度、费用/滑点模型、账户复利、重启 hydration 等）；2023 全年 parity overlap 96.6-96.7%，2025-01/2026-09 98.5-99.3%；剩余差异主因 bar 固定路径 TP 顺序 |
| 外部研究 | `research/RESEARCH_ML_SMC.md` | 无经核验可交易正 EV 的 Kaggle SMC 方案；公开 SMC/ICT 研究以负结果为主；正确形态为 SMC 候选 + 因果 ML gate/meta-labeling + 净 EV LCB |

## 验证（master 最后一次编辑后）

- `pytest -q tests/test_purge.py branches/rework_e2e/test_data_stream.py branches/rework_online/tests/test_label_maturity.py` → 23 passed
- `python3 branches/rework_nautilus/checks.py` → ALL_PASS True（含 restart hydration 一致）
- `smc.causality.audit_artifact_dir` + `causality.json`：wf_baseline / exits / e2e_v2 / online_v2 / year_mc 全部 `artifact_pass=True, causality_pass=True`
- `python3 branches/rework_factors/credal_review.py` → protocol_pass True，9 项 checks 全绿，survivors=0（诚实弃权）

## CLI 说明

- 已尝试 `opencode` 与 `pi` kind：opencode 默认模型 access denied，pi 全部 minimax-cn 模型 429 配额上限；后续任务由 `omp` 完成（记录于 `.field-guide/README.md`）。
- Herdr server 重启丢失了活动 pane/agent，但 worktree 与共享产物保留；通过 `assign --cwd <existing worktree>` 续跑并在 `.field-guide/README.md` 记录恢复方法。
