# Quant-Research Stack 评估与落地建议（bybit_lab）

日期：2026-12-22　范围：Bybit 15m SMC 策略仓库（4 标的、2021-12-21..2026-12-21 OHLCV）。  
交付：本文件 + 共享产物 `/home/da/桌面/iflow/SMC_Bybit/bybit_lab/artifacts/rework/quant_stack/{REPORT.md,proto_results.json,qlib_data/}` + 原型脚本 `scripts/quant_stack_proto.py`。  
标注：**[已验证]** 本次实际抓取网页/运行代码得到；**[推断]** 未安装/未运行，仅基于源码/文档判断。

## 0. 结论摘要

| 层 | 工具 | 结论 | 理由（证据优先） |
|---|---|---|---|
| 回测执行 / parity | NautilusTrader | **Adopt（保持现有用法）** | 已有 `smc/nautilus_engine.py` 与模拟器 100% 回合结果一致（2 个窗口）；官方 Bybit 集成页与 Bar 撮合/Fill/Account 文档均可访问。仅需补齐资金费/复利口径与全量 58 月 parity 回归。 |
| 数据/特征约定 | Qlib | **Borrow（格式与滚动/防泄漏约定），不整体引入** | 已用 20MB 把 4 标的 15m OHLCV 导出为 Qlib `.bin` 布局并逐值回读验证（max_abs_diff=0.0）；但 Qlib 运行时未安装，其 Alpha158/日频截面股票假设与 4 标的 15m 永续不匹配。 |
| 研究自动化 | RD-Agent(Q) | **Borrow（假设→实验→反馈循环 + 过硬闸门），暂不部署** | 需 Docker、LLM API 与 Qlib 数据 provider，自动生成代码必须隔离执行；当前 4 标的、60 特征规模下收益/风险比不划算。 |
| 验证/过拟合纪律 | quantskills | **Borrow（方法与 skill 清单），按需选用** | 组织索引中 `skill-ml-purged-cv`、`skill-backtest-overfit`、`skill-backtest-assumption-check`、`skill-walk-forward-validator` 直接对应 repo 的防泄漏/多重检验痛点；许可证 MIT 或 GPL-3.0，很多 skill 依赖 PandaAI/A 股数据，不能直接用于 Bybit。 |
| 因子生成 | AlphaGPT | **Reject（仅借设计思想）** | Apache-2.0，但数据管线绑定 Solana meme/Birdeye/Postgres/RPC，默认不带训练好的 `best_meme_strategy.json`；需外部服务与大量改造。 |
| LLM 幻觉量化 | Credal Transformer | **Reject（当前不可用）** | 论文（arXiv 2510.12137）是 LLM 注意力架构改造，需要训练模型；不是因子/回测工具，与交易日历/成本/过拟合门禁无直接关系。 |

**现在最该用的 3 个工具/资产**：① NautilusTrader（继续作为执行/parity 引擎，配合现有保守模拟器）；② 自定义 `scripts/quant_stack_proto.py` 的 block-bootstrap MC gate + 因果因子门禁（立即可用于每个新因子/分支验收）；③ quantskills 的 `skill-backtest-overfit` / `skill-ml-purged-cv` 的方法论（DSR/PBO/Purged CV/Embargo），按需借用检查表，不引入其数据依赖。

## 1. 原型运行结果（本次实际执行）

命令（worktree 内，耗时约 43s，未安装重型包）：

```bash
python3 scripts/quant_stack_proto.py all
# 写出：artifacts/rework/quant_stack/qlib_data/、proto_results.json
```

结果文件：`/home/da/桌面/iflow/SMC_Bybit/bybit_lab/artifacts/rework/quant_stack/proto_results.json`。

### 1.1 Qlib 导出/回读 [已验证]

- 导出 3 标的（BTC/ETH/BNB）15m、175,295 根/标的，字段 `open/high/low/close/volume/factor`，总大小 20MB。
- 布局严格对齐 `microsoft/qlib/scripts/dump_bin.py`：`calendars/15m.txt`（`YYYY-MM-DD HH:MM:SS`）、`instruments/all.txt`（`SYMBOL\tstart\tend`）、`features/<sym>/<field>.15m.bin`（首 float32 为起始 calendar index，其后为值）。
- 回读校验：`bin_format_and_values_match_source = true`，4 标的 `max_abs_diff = 0.0`。
- `pyqlib` 未安装，故 Qlib 运行时（provider/config）兼容性未测试 [推断]；此导出目前只证明格式正确、成本极低（可随时重跑）。

### 1.2 Block-bootstrap Monte Carlo 门禁（OOS 基线）[已验证]

输入：`artifacts/baseline_monthly/oos_trades.csv`（11,418 回合，58 个月度块，seed=7，n_boot=2000，初始权益 100k USDT）。

| 指标 | 数值 |
|---|---:|
| 观测总净 PnL | −284,257.77 USDT |
| 每回合净期望 | −24.90 USDT |
| MC 总净 PnL P05 / P50 / P95 | −444,654 / −285,525 / −121,957 |
| P(总净 PnL ≤ 0) | **0.998** |
| 净期望 bootstrap LCB95（5%） | **−38.53 USDT/回合** |
| 净期望正态 LCB95 | −41.55 USDT/回合 |
| 破产概率（固定规模加性 PnL，权益≤0） | 0.986 |

口径限制：按 `smc.metrics.round_metrics` 的加性 PnL 建模，未模拟“1% 权益风险随权益缩小”的复利减仓，故破产概率仅作指示；因 OOS 权益跌为负，`max_drawdown_pct` 可 >100%（相对峰值口径），报告中需注明定义。

### 1.3 因果因子筛选（IS 2022–2023 / OOS 2024–2025，H=4）[已验证]

- 规则：信号在 t 收盘产生，**t+1 收盘入场**，持有 1 bar 计算净 EV；IC 标签为入场后 H=4 bar 收益；`label_close_ms = close_ms[t] + (H+1)*BAR_MS`；训练集仅保留 `label_close_ms <= oos_start`，末 (H+1) bar purge；成本按单边 7.5 bps（taker 5.5 + 2 bps 不利滑点）计。
- 标签成熟度检查：`train_label_after_oos_start=0`，`test_label_after_oos_end=0`；train_rows=279,936，test_rows=280,320。
- 结果：6 个因子（ret1/mom4/ema_gap/volz/range/clv）**全部未通过** `IS 且 OOS 的月度 block-bootstrap 净 EV LCB95 > 0`；IS 选出的最佳因子 `ema_gap` 的 OOS LCB95 = −0.000033/bar（OOS 净期望 −0.000020/bar，OOS IC −0.010）。这说明在真实成本下，简单 bar 级因子方向无正净期望，与基线 OOS 亏损一致。

## 2. 工具逐项结论

### 2.1 Microsoft RD-Agent / RD-Agent(Q)

- 来源 [已验证]：<https://github.com/microsoft/RD-Agent>、论文 <https://arxiv.org/abs/2505.15155>（NeurIPS 2025）、量化文档 <https://rdagent.readthedocs.io/en/latest/scens/quant_agent_fin.html>。
- 架构：Research 阶段生成假设/任务 → Development 阶段 Co-STEER 生成并执行代码（真实回测反馈）→ Feedback + 多臂老虎机决定下一轮方向；CLI `rdagent fin_quant` / `fin_factor` / `fin_model`。默认 Qlib 数据（`~/.qlib/qlib_data/cn_data`、`csi300`）与 Qlib 回测（TopkDropout）。
- 依赖与复杂度：Linux、Docker、LLM API（LiteLLM/OpenAI/Azure/DeepSeek 等，需 chat+embedding）、Python 3.10/3.11；默认模型模板与因子模板是股票横截面配置。仓库 README 明确提示生成代码会执行，需隔离、无宿主凭据/Docker socket 暴露。
- 对 bybit_lab：**暂不部署**。我们的优势是已有严格月度 IS/OOS 协议、保守撮合和 Nautilus parity；直接引入会引入 LLM 生成代码与 Docker 运维，且默认场景不适配 4 标的 15m 永续。建议先借用“假设→实现→回测→反馈”循环与多轮实验记录纪律。

**若未来采用，最小 adapter 接口**（[推断]，未运行）：
1. `provider_uri` 指向我们的 Qlib 导出目录（已验证格式）或自定义 DataLoader 读取 governed parquet；
2. 因子表达/算子由我们的确定性向量化求值器实现（禁止 LLM 代码直接写 `smc/`）；
3. 回测由我们的 `smc.simulator` / `smc.nautilus_engine` 包装（固定费用 maker 2bps / taker 5.5bps、滑点、purge/embargo、frozen params），输出与 `proto_results.json` 同构的 `factor_gate` 指标；
4. 门禁：只暴露 IS 数据给搜索，OOS 一次性锁定；记录全部试验次数用于 DSR/PBO；因子数预算；任何生成代码在无网络容器中执行。

### 2.2 Microsoft Qlib

- 来源 [已验证]：<https://github.com/microsoft/qlib>、<https://raw.githubusercontent.com/microsoft/qlib/main/scripts/dump_bin.py>。
- 结论：**Borrow**。二进制布局极简（见 1.1），我们可以低成本导出/回读；但 Qlib 的强项是股票日频横截面（Alpha158/360、工作流、回测/组合分析），对 4 标的 15m 永续的 tick/bar 撮合、maker/taker 分层费用、SMC 几何与现有 parity 协议不匹配。不引入 `pyqlib` 作为主回测器；若后续想跑 Qlib 模型，先单列实验环境安装并自定义 calendar/provider，不与生产回测混用。
- 可立即复用的点：`calendars/instruments/features .bin` 约定、`Label`/`Feature` handler 的“避免未来数据”思想、可审计数据版本目录。

### 2.3 quantskills 组织

- 来源 [已验证]：<https://github.com/quantskills> 与 <https://raw.githubusercontent.com/quantskills/.github/main/profile/README.md>（804 行索引，2026-12-22 抓取）。该组织是 PandaAI 发起的开放 Quant Skills/Agents 社区，仓库多为 SKILL.md 形式，附带脚本/依赖。
- 与本仓库相关且真实存在的 skills（已核对：
  - `skill-ml-purged-cv`（MIT）：Purged K-Fold、Embargo、CPCV、Causal Walk-Forward、PBO、DSR、Governed Holdout；SKILL 要求调用已安装的 `purged_kfold_validation` v0.9.0 CLI（未安装，需单独确认）。
  - `skill-backtest-overfit`（GPL-3.0）：DSR、PBO、Harvey-Liu 多重检验 haircut、Minimum Track Record Length。
  - `skill-backtest-assumption-check`（GPL-3.0）：九维回测假设审计（成交时点、成本、停牌/涨跌停、生存偏差、多重比较、数据对齐、换手容量、基准、透明），输出缺陷清单。
  - `skill-walk-forward-validator`（GPL-3.0，status=draft/runnable）：带标签周期 purge/embargo 的 walk-forward、双 IC、分层收益、block bootstrap。
  - `skill-causal-alpha-discovery`（GPL-3.0）：PC+LiNGAM+NOTEARS 因果发现 + regime-invariant 因子。
  - 其他可用索引：`skill-factor-evaluate`、`skill-dl-tcn-shortterm`、`skill-constraint-stress-test`、`skill-factor-drift-closure`、`skill-factor-grouped-wrapper`、`skill-consensus-factor-clustering`。
- 限制 [已验证]：大量 skill 依赖 PandaAI `panda_data` 或 A 股规则（涨跌停/T+1/龙虎榜）；在所核对的索引中**没有 Bybit/SMC 专用技能**。因此只借用其审计维度与统计方法，不把 A 股协议套到永续 24/7 数据上。未实际安装/运行任何 skill。

### 2.4 NautilusTrader 官方文档与现状

- 已验证可访问文档页：
  - Backtesting 总览：<https://nautilustrader.io/docs/latest/concepts/backtesting/>
  - Bar execution（OHLC 序列与 bar 时序）：<https://nautilustrader.io/docs/latest/concepts/backtesting/bar-execution/>
  - Fill prices and matching（确定性撮合）：<https://nautilustrader.io/docs/latest/concepts/backtesting/fill-prices-and-matching/>
  - Fill models（滑点/概率成交）：<https://nautilustrader.io/docs/latest/concepts/backtesting/fill-models/>
  - Accounts and margin：<https://nautilustrader.io/docs/latest/concepts/backtesting/accounts-and-margin/>
  - Execution flow：<https://nautilustrader.io/docs/latest/concepts/backtesting/execution-flow/>
  - Data and venues：<https://nautilustrader.io/docs/latest/concepts/backtesting/data-and-venues/>
  - Portfolio：<https://nautilustrader.io/docs/latest/concepts/portfolio/>
  - Positions：<https://nautilustrader.io/docs/latest/concepts/positions/>
  - Bybit 集成：<https://nautilustrader.io/docs/latest/integrations/bybit/>
- 本仓库已知阻塞/差异（来自 `docs/FINAL_REPORT_zh.md`、`smc/nautilus_engine.py`）：
  1. 仅 15m/1h/4h OHLCV，无 L2 盘口、无资金费、无逐笔成交；15m bar 内路径不可知，保守模式在 SL/TP 同 bar 冲突时判 SL，Nautilus 原生 walk 为 high-first/TP 优先；
  2. 入场为原生 Nautilus 限价单 + GTD（bar t 决策、t+1..t+3 成交），退出在 `on_bar` 按 bar 级复刻，以保持逐回合一致；
  3. parity 只覆盖 2 个 1 月窗口（入场重叠 135/135、138/138，一致率 100%），未跑全部 58 月；净盈亏仍有 1–3% 级差异，2025 窗口少 2 个边界回合（最小名义/尺寸路径依赖）；
  4. `MakerTakerFeeModel` 使用 maker 2.0 bps / taker 5.5 bps；滑点默认 0（demo CSV 未显示额外价格滑点），但报告需保留“无资金费、无 L2 冲击”的 caveat；
  5. 组合记账：模拟器 `portfolio_mode="independent"` 与 Nautilus 内部账本做 parity，基线报告的复利/实盘权益影响需单列；MC 门禁目前用加性 PnL（见 1.2）。

### 2.5 AlphaGPT

- 来源 [已验证]：<https://github.com/imbue-bit/AlphaGPT>（LICENSE: Apache-2.0；`CATREADME.md`、`requirements.txt`）。
- 内容：因子公式生成（Transformer 输出 feature+operator token 序列，StackVM 求值）+ 回评测分训练 + Solana meme 执行层；数据依赖 Birdeye/DexScreener/Postgres，执行依赖 Solana RPC/Jupiter，主流程需要外部服务与 `.env`，仓库默认不附带训练好的 `best_meme_strategy.json`。
- 结论：**Reject** 直接采用；仅值得借用“公式 token 化 + 回测打分反馈”的思想。我们已有 LightGBM/规则因子资产，且没有 Solana 数据链路；改造为 Bybit OHLCV 需自建特征/执行适配并承担 PyTorch 训练与过拟合风险，当前无收益证据。

### 2.6 Credal Transformer

- 来源 [已验证]：<https://arxiv.org/abs/2510.12137>（Shihao Ji, Zihui Song, Jiajie Huang，2025-10-14）。
- 内容：用 evidential theory / Dirichlet 证据质量替换 softmax attention，输出 credal set 度量不确定性，面向 LLM 幻觉检测与拒答（OOD/不可回答问题）；不是量化因子/回测工具。
- 结论：**Reject（当前）**。无现成可用的交易/因子代码或模型；若未来用 LLM 生成研究假设，其“证据不足则弃权/不确定性量化”思想可映射为研究 agent 的拒答阈值，但本仓库的防幻觉靠可复算指标、purged/embargo 与 OOS 门禁，不能依赖未部署的新架构。

## 3. 推荐工作流（针对本仓库）

| 环节 | 协议/工具 | 关键约束 |
|---|---|---|
| 数据 | governed Bybit parquet（`smc/data.py`）+ 可选 Qlib `.bin` 导出 | 仅 15m/1h/4h OHLCV；无资金费/L2；导出只读、可重跑 |
| 标签/切分 | 月度/自然年滚动 IS→OOS（2022..2026）；`label_close_ms=close_ms[t]+(H+1)*BAR_MS`；purge 末 H+1 bar + embargo | 基线为 58 月 IS=H1/OOS=H2；任何新因子先过 `factor_gate` 的 0 泄漏检查 |
| 执行/成本 | 保守模拟器（生产口径）+ Nautilus parity；maker 2.0bps / taker 5.5bps；默认 0 滑点但应做 +2bps 不利滑点敏感性 | 无资金费数据：结果视为偏乐观/未含 carry 的 caveat；同 bar SL/TP 冲突判 SL |
| 组合/复利 | 风险 1% 自由权益、最多 4 并发、3 连亏冷却；报告复利与固定规模两套口径 | MC 当前为固定规模加性 PnL，复利爆仓概率需另建模型 |
| 统计验收 | 月度 block-bootstrap MC：总 PnL/DD 分布、P(总≤0)、净 EV LCB95；因子 gate 要求 IS 且 OOS LCB>0 | 基线 OOS P(总≤0)=0.998、LCB95=-38.53 USDT/回合 → 拒绝 |
| 多轮优化防过拟合 | 冻结 OOS 只评一次；记录所有试验次数做 DSR/PBO/Harvey-Liu；因子数预算；参数敏感性；holdout 锁定 | 不把 demo CSV 用于拟合；每个数字可从 trades CSV 重算 |

## 4. 下一步命令

```bash
# 复现本次原型（约 43s，不安装新包）
python3 scripts/quant_stack_proto.py all
# 单独运行
python3 scripts/quant_stack_proto.py export-qlib
python3 scripts/quant_stack_proto.py verify-qlib
python3 scripts/quant_stack_proto.py mc-gate --trades /home/da/桌面/iflow/SMC_Bybit/bybit_lab/artifacts/baseline_monthly/oos_trades.csv
python3 scripts/quant_stack_proto.py factor-gate
```

后续（未执行，需单独排期）：把新因子接入 `factor_gate` 并跑自然年滚动；对候选分支跑 `mc_gate` + 参数敏感性；如需 Qlib 运行时，在隔离 venv 安装 `pyqlib` 并写自定义 provider/calendar（不要替换现有执行回测）；如需 RD-Agent，先在隔离容器配 `.env` 跑 `rdagent health_check --no-check-env --no-check-docker` 验证环境，再接 adapter。

## 5. 风险与未验证项

- `pyqlib`、`rdagent` 未在本机安装/测试；Nautilus 仅复用了既有仓库 parity 结果，未新跑全量 58 月验证。Qlib 导出只验证格式与数值，不声称 Qlib 工作流可运行。
- quantskills 只读取了公开 README/SKILL.md，未运行其脚本；GPL-3.0 skills 若合并代码需注意许可证传染。
- 原型因子筛选为研究性 bar 级代理，不替代 SMC 几何回测；成本按 taker 5.5+2bps 近似，未计资金费与盘口冲击。
- 基线 OOS 亏损约 −284k USDT 是既定事实（费用 > 毛利），任何新工具/因子不得绕过 gate 宣称盈利；修复策略逻辑前不建议投入 RD-Agent 或训练重型模型。

## 2026-12-24 tooling decision (final)

Final status after the WSL disk cleanup and VPS component audit. Supersedes the "Borrow / Reject" wording above where it differs.

- **qlib**: completely discarded. Contract `autoresearch/spec/2.tools-and-frames.txt` already says not used / not installed.
- **AlphaGPT**: completely discarded. Installed but never run; Postgres / Birdeye / Solana RPC dependencies.
- **Credal Transformer as a model**: discarded; keep the self-written `bybit_lab/branches/rework_factors/credal_review.py` executable audit.
- **RD-Agent**: downgraded to optional offline candidate generator. Evidence: only 3 rounds / one run on 4-symbol daily data, not 15m perps; its gate was win-rate 55/55 (violates the contract which forbids win rate as a gate); produced factors never entered `port_strategy.py`; v27 came from the 22 15m features + validation selection + LightGBM meta-label; the project's `credal_review.py` rejected all 62 candidate factors on 15m OHLCV; bottleneck is data and cost execution, not factor ideation.
- **Kaggle**: kept, not essential (cloud execution / reproduction: r2/r3/e2e kernels ran; private dataset ~32MB; outputs sha256).
- **NautilusTrader**: must keep (contract mandatory; parity / e2e / demo3 live on VPS).
- Disk cleanup executed in WSL: `/opt/alphagpt` 5.5G removed, `/opt/AlphaGPT` 5.5M removed, `/opt/qlib_test` and `~/.qlib` and `C:/Users/da/.qlib` removed, WSL pip+uv caches ~2.4G cleared, `/opt/rdagent` venv trimmed by removing qlib/torch/catboost (3.8G -> ~2.7G).

| tool | status | note |
|---|---|---|
| qlib | discard | not used / not installed per contract |
| AlphaGPT | discard | installed but never run; Postgres/Birdeye/Solana RPC deps |
| Credal Transformer (model) | discard | keep `credal_review.py` executable audit |
| RD-Agent | downgrade | optional offline candidate generator only |
| Kaggle | keep | cloud execution / reproduction, not essential |
| NautilusTrader | keep | contract mandatory; parity / e2e / demo3 live on VPS |

VPS component status synced in `/opt/smc-auto/components_status.json` (local copy `W:/tmpSMC_BYBIT_GROK_AUTOresearch/components_status.json`).
