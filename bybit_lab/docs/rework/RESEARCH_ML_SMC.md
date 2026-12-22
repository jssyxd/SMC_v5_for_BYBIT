# Bybit 15m SMC 的 ML 研究、外部证据核验与可执行设计（Proposal 2）

日期：2026-12-22（UTC）
工作目录：`.herd-dispatch/worktrees/research-ml`（只读代码，只新增文档）
仓库基线：`README.md`、`docs/FINAL_REPORT_zh.md`、`artifacts/branches/wu_e2e/REPORT.md`、`artifacts/branches/bing_online_monthly/REPORT.md`、`artifacts/baseline_monthly/summary.json`
核验方式：`web_search` + `read` 直接抓取原文；SSRN/ACM 有 403 的只按搜索索引摘要标注，见 §8。

**核验标签图例**

| 标签 | 含义 |
|---|---|
| ✅ VERIFIED | 直接读取到原文（GitHub README/源码、论文/竞赛页面、官方文档） |
| ◐ PARTIAL | 仅抓到搜索摘要/元数据，正文被 403/Cloudflare 挡住或页面未渲染 |
| ❌ UNVERIFIED / REFUTED | 声称与代码/证据冲突，或无法复核 |

---

## 0. 执行摘要

1. **不存在**可核验的“完美拟合 SMC”的 Kaggle 方案，也没有经审计、扣成本后正 EV、可交易的公开 SMC+ML 方案。Kaggle 上名为 “SMC” 的 notebook 实际是 **Spotify Music Classification**（✅ `nofishno/smc-stacking` 页面 description 明确写 “Using data from Spotify Music Classification”），不是 Smart Money Concepts。
2. Kaggle 上真正相关的两个加密金融竞赛是 **G-Research Crypto Forecasting**（15m residualized return，相关性指标）和 **DRW Crypto Market Prediction**（780 个匿名特征，Pearson 指标）。两边的头部方案**没有**使用 SMC，也不证明扣除手续费/资金费/滑点后的正 EV；它们值得借用的是**验证纪律**（purged/group time-series split、gap、walk-forward、特征聚类），不是“SMC 完美拟合”。G-Research 官方数据页甚至明说 public LB 目标公开，会有人“提交完美成绩取乐”——完美榜单分数 ≠ 可交易边际（✅）。
3. 公开的 SMC/ICT 系统测试以**负结果**为主：
   - Bybit BTCUSDT **15m** 的 order-block return entry 回测（2025-11 至 2026-11）：IS −42.33%（325 笔，WR 30.77%，avg −0.61R，t = −3.77），OOS −18.71%（141 笔，WR 24.11%，avg −0.98R，t = −2.49），已含 0.055%/side taker fee + 0.02% 滑点（✅）。
   - 76 个山寨币 15m order block 对照“同波动随机 K 线”：方向无优势（−0.31 / +0.50 bps，95% CI 跨 0），测试过的最佳配置扣成本后仍为负，DSR = 0.00（✅）。
   - S&P 500 44 个 SMC/ICT 规则、352 个 concept×horizon 检验：匹配随机入场 + BH-FDR 后 0/44 在任何 horizon 胜出；零收益 null 下 38/44 显得显著（✅）。
   - 多品种 MTF-SMC 复制研究：0/210 config×instrument 过 BH-FDR，walk-forward OOS E[R] = −0.329R；5 个品种实际有效独立数 3.45（✅）。
4. 声称正 EV 的 SMC+ML 公开来源（XAUUSD M5 XGBoost、HF LSTM、MQL5 XGBoost 等）经代码/方法审计均不成立或证据不足：存在未确认 swing 使用未来 bar、FVG 用 `Low[i+1]`、全量数据先算特征再切分、信号 bar 的 Open 入场（同 bar 前视）、无手续费/滑点/资金费、随机 KFold/StratifiedKFold(shuffle=True) 等（详见 §1.3）。
5. **Holdout AUC 不能替代净 EV**：一篇 2026 MDPI 论文在修正多周期对齐前视后得到 2025 holdout ROC-AUC 0.6087，但作者结论是真实费率下净收益可忽略；另一篇 ES/NQ FVG 研究显示 walk-forward AUC 在真实 FVG 与随机 band 上同为 0.597（NQ 0.641 vs 0.646）——AUC 根本区分不了信号和安慰剂（✅）。
6. **本仓库的正确 ML 形态**：SMC 规则只负责产生**因果候选信号**；ML 只做 **gate / ranking / size**（即 López de Prado 的 **meta-labeling**，✅），标签对齐**模拟器回合结果**（`r_net` / `win`，按 frozen geometry + 费用），不是 `sign(close[t+H]−close[t])` 方向代理；特征严格因果；walk-forward + purge ≥ H + slow-feature memory + embargo；阈值/权重/衰减只在 IS 选；验收用**扣费/资金费/滑点后的净 EV 聚类调整下界**，胜率只做监控。
7. 现有基线（58 个月、月协议、保守盘中）关键数字：OOS 11,418 回合，WR 39.16%，净 EV −24.90 USDT/回合；平均盈利 +985.19、平均亏损 −674.97 → **盈亏平衡胜率 40.66%**，OOS 比盈亏平衡低 1.50pp。现有 `net_expectancy_wilson_lb` 实际是 `mean − 1.96·SE`（正态近似，非 Wilson，也未做聚类调整）。按 symbol 聚类后 OOS 净 EV 的 SE 从 8.50 扩到 21.62 USDT（4 个 symbol 只有 4 个 cluster，小样本 t 更宽）。50 回合在 WR=40% 时 95% CI 约 ±13.6pp；4 个相关 symbol（ρ=0.3, m=12.5）有效 N 仅 ~11.2，CI 可扩到 ±28.6pp。
8. **最高优先级三件事**：(a) 先改验收指标（净 EV 聚类调整 LCB + 盈亏平衡 WR 对照，WR 降级为 monitor）；(b) 建“候选信号 × 模拟器回合结果”的固定数据集 + 因果/purge 探针，再跑 gate v1 logistic/SGD；(c) 预算花在 **WF folds × fee/funding/slippage 网格 × 消融** 上，不花在更大模型（Transformer/RL）上。

---

## 1. 外部证据核验

### 1.1 Kaggle：G-Research 与 DRW 到底证明了什么？

| 竞赛 | 方案 | 核验 | 数据/任务 | 验证方法 | 结论/可借用 |
|---|---|---|---|---|---|
| G-Research Crypto Forecasting | 2nd place（Nathaniel Maddux） | ✅ 读取原文 | 14 个加密资产分钟级 OHLCV/Count/VWAP，Target = 15 分钟 residualized return；官方数据页说明 public LB 目标公开、会有人提交“完美成绩” | 6-fold **walk-forward grouped CV**；group key = timestamp；train 40 周 / test 40 周，**fold 间 gap 1 周**（最终提交无 gap）；重叠 fold；LightGBM GBDT（只调 n_estimators/leaves/lr）；未分享特征与代码 | ✅ 借：重叠 long-fold WF + gap；看 CV 分数-参数曲线是否平滑（CV 方差检查）；特征工程优先、模型简单；只在本地 CV 决策。❌ 不借：把公开 LB 当信号；不能作为“正 EV 交易策略”证据（指标是相关性，不是净 PnL） |
| 同上 | 7th place（Patrick Yam） | ✅ 读取原文 | 同上 | “99% 在建模”；唯一新增特征 time of day；4 个不同 sequence length 模型的 ensemble | 方向是序列模型集成，非 SMC；无交易 EV/成本。说明特征少也能靠建模拿名次，但不能推出可交易正 EV |
| DRW Crypto Market Prediction | 1st place（A_A / tony271ynot） | ✅ 读取原文 | 回归任务；780 个匿名特征 X1–X780（Kaggle 更新讨论 ◐）；目标为未来价格变动；评估 Pearson correlation（Kaggle 页面摘要 ◐） | **Purged group time-series split**：6 组（约 2 个月/组），**gap = 1**（约 2 个月）；3-layer MLP（SGD；loss = 0.6 MSE + 0.4 Pearson corr；single model 0.124 public / 0.131 private）+ XGB；特征相关性聚类取 medoid（780→~60→~40→~30），SHAP top-20 跨 fold 交集/并集，AutoEncoder 8 个 deep features；CV 分数远高于 LB 但排序相关 | ✅ 借：purged group TS split + gap；特征相关性去冗余；线性/浅层模型强；本地 CV 与 LB 排序相关而非绝对值。❌ 不借：匿名特征不是 OHLCV/SMC；相关性 LB 不等于扣费净 EV；“MLP  protagonist”不代表 Transformer/大模型 |
| 同上 | 16th place | ✅ 读取原文 | 同上 | 外层 TimeSeriesSplit + 内层 KFold 的 nested CV；Optuna 只优化外层；LOFO + SHAP + mRMR 特征选择 | ✅ 借：nested CV 做超参/特征选择；外层尊重时间顺序 |
| 同上 | 2nd place（代码 notebook） | ◐ 搜索索引 | 同上 | — | 仅作存在性确认，不细引 |

**关键辨析**
- G-Research/DRW 的指标是 **correlation**，不是“扣手续费/资金费/滑点后的每回合净 EV”；也没有证明能在 Bybit 15m 现货/永续实际执行。**“榜单分数高/perfect fit”不能回答本仓库的问题。**
- Kaggle “SMC Stacking” 是 **Spotify Music Classification**，与 Smart Money Concepts 无关（✅ 页面 description）。
- 本次检索未发现任何 Kaggle 官方 SMC 竞赛，也未发现可复现、经审计的 SMC+ML 正 EV 方案（Kaggle 上“smart money”多为 Hyperliquid/Polymarket 的链上仓位数据集，不是 SMC 形态学）。

### 1.2 公开 SMC/ICT + ML 的负结果（可复现、有对照）

| 来源 | 数据/范围 | 核验 | 关键结果 |
|---|---|---|---|
| `confiooo/do-order-blocks-work` | Binance 15m，76 山寨币，2024-09→2026-09，2 年；MEXC 期货 taker 成本；对照“同币种 24h 内、同成交量/波动”的随机相似 K 线 | ✅ | Round 1（bot detector）/ Round 2（教科书 SMC：break 前最后一根反向 K 线）共 152,266 / 218,217 个 zone；4h 方向超额 −0.31 bps [−3.38,+2.69] / +0.50 bps [−2.17,+3.63]（含 0，无方向）；唯一真实效应是波动略高（+2.35 / +0.77 bps）；扣成本最佳平均交易 −8.86 / −7.6 bps；walk-forward 盈利月 0/21 与 3/21；**DSR（按已试配置修正）= 0.00**；植入 +25 bps 边际可被检出、随机方向 60 次中 4 次误报（检验有功效）。 |
| `harshatangirala/smc-ict-research`（SSRN 7483658 ◐） | S&P 500 日线，2010-01→2026-06；44 个 SMC/ICT 规则由 LuxAlgo Pine 转写；8 个 horizon；matched random-entry null + BH-FDR | ✅ | 44 个规则 × 8 horizon = 352 检验，**0/44 在任何 horizon 胜出**；对照零收益 null 时 38/44 看似显著（long-biased 漂移）；13 个 walk-forward fold 中，用前 3 年选出的最佳规则在下一年 **−39 bp**（样本内 +61 bp）；原 pipeline 曾有 187,719 个 look-ahead 事件和不可复现随机基线（作者自己披露并修正）。 |
| `AaroNLaU0307/quant-backtest-framework` | XAUUSD/EURUSD/GBPUSD/GBPJPY/WTIUSD，42 pre-registered configs，M1 盘中成交、按品种成本；BH-FDR + DSR + 随机入场 null + locked OOS | ✅ | **0/210** config×instrument 过跨品种 BH-FDR；最佳 correlation-aware pooled E[R] = +0.004R (p=0.49)；walk-forward OOS E[R] = −0.329R（block 95% CI [−0.416,−0.228]，11/12 期为负）；5 个品种的有效独立数仅 **3.45**；2026-09-27 修掉 2 个 lookahead + 1 个乐观成交假设后结论不变（FALSIFIED）。 |
| `perpmath.com/backtests/order-block-btcusdt` | **Bybit BTCUSDT 15m**，2025-11-18→2026-11-18，35,040 bars 0 缺失；fee 0.055%/side + slippage 0.02%/fill；决策 bar close、下一 bar open 成交；同 bar 同时触 SL/TP 时 SL 先；lookahead check 4,978 次截短；未计资金费 | ✅ | IS（325 笔）总收益 **−42.33%**，WR 30.77%，avg −0.61R，t = −3.77；OOS（141 笔）**−18.71%**，WR 24.11%，avg −0.98R，t = −2.49。这与本仓库“Bybit 15m SMC 无方向边际”的结论一致。 |
| `Nethukax/crypto-strategy-backtests` | Bybit 公开数据，15m AMD/smart-money 规则（亚洲区间 sweep + FVG + confluence），8 个未调参新币 × 2 年，369 笔；taker/maker fee、slippage、funding | ✅ | PF **0.88**，总 **−27.8R**；调参过的 TAO 为正（PF 1.23, +7.4R）而新币亏，典型过拟合；postmortem 283 笔亏损中 72% 是方向错，任何特征都未能把赢家与输家区分到超过随机噪声；最佳事后“修复”仅 +0.03R，低于 0.1–0.2R 费用。 |
| TradingEdge Journal（ES/NQ FVG 测试） | ES/NQ 1m bars，2010–2026，30,667 ES + 50,723 NQ FVG；对照同高度随机 band | ✅ | FVG 首次触碰后 1 个 gap-height 反弹“hold” ~70%，但随机 band ~72%；walk-forward 预测 hold/fail 的 **AUC 在真实 FVG 和随机 band 上相同：ES 0.597 vs 0.597，NQ 0.641 vs 0.646**；只有“年龄”略好于 placebo（+7.0/+7.4pt），且未测交易成本。 |
| MDPI *Forecasting* 2026（Sobreiro et al.） | BTC 15m/4h/日线/3日线，37 特征，2020-01→2025-11，6,951 样本；5 种分类器；expanding TimeSeriesSplit (5 folds) + 2025 独立 holdout (1,136 样本) | ✅ | 最高 CV ROC-AUC 0.6086（RF）；2025 holdout LR ROC-AUC **0.6087**；发现并修正多周期对齐 lookahead（修正前虚高 ~0.20 AUC）；2025 OOS 事件驱动回测 gross +35.97%（185 笔）但“after realistic fees net returns are likely negligible”；核心结论：**AUC≈0.60 不足以覆盖交易成本**。 |
| arXiv 2607.17555 | 1m Coinbase LOB（BTC/ETH/ADA）与 2 年 Binance 1m 数据；波动率目标 leakage 检验；purged expanding-window CV；GARCH/HAR 基线；paired block bootstrap | ✅（摘要） | 流行“volatility-aware extreme event”标签中 81–85% 正标签在**预测时刻**就已确定；不用学习、按当前波动率排序即可达 PR-AUC ≈0.80，超过 XGBoost；无泄漏重定义后，12 天 LOB 样本没有任何学习模型超过 GARCH(1,1) 或 persistence，order-book depth 无可检出增量；在 2 年 Binance 1m 上学习模型需 **3–12 个月**训练数据才超过 GARCH。 |
| *Smart Money or Costly Folklore?*（SSRN 7430998） | G10 FX（EURUSD/GBPUSD/AUDUSD/USDJPY），6 条机械化 ICT/SMC 规则；walk-forward、bootstrap、permutation、holdout | ◐（SSRN 403；搜索摘要/二手引用） | 摘要/检索结果称未找到可交易边际；完整结果未读取，不作精确数字引用。 |
| *Multiple Testing and the Mirage of Technical Alpha*（SSRN 7430758） | G10 FX 现货零售规则，7,708 次试验；45 个可评估 strategy-symbol-timeframe 组合 | ◐（SSRN 403；搜索摘要） | 摘要称 45 个组合中 0 个通过三重门：随机入场 permutation null、按 7,708 次搜索修正的 Deflated Sharpe、正净收益。 |
| *Fair Value Gaps Work — Until You Try to Trade Them*（SSRN 7148099） | FVG 对随机同距离水平 | ◐（SSRN 403；搜索摘要） | 摘要称价格反应作为“测量”存在，但与随机水平比无差异；需读全文才能引用细节。 |

### 1.3 声称正 EV 的 SMC+ML 来源（审计结论）

| 来源 | 声称 | 核验 | 审计发现 | 定性 |
|---|---|---|---|---|
| `hungpixi/xauusd-smc-signal-engine`（XAUUSD M5，XGBoost + SMC，walk-forward 6M 训练/1M 测试） | README：EV/笔 **+0.183R**，WR 47.3%（1,412 笔），14/18 月 EV+，Monte Carlo 82% pass | ✅ 读取 README + `python_proto/walk_forward.py` + `smc_features.py` | **多处前视/缺陷**：(1) `find_swing_points` 用 `highs[i+1 : i+lookback+1]`，swing 需要未来 5 根确认却在 bar `i` 就写入；(2) `find_order_blocks` 用下一根 bar 的 range；(3) `find_fair_value_gaps` 用 `Low[i+1]`/`High[i+1]`；(4) `calculate_all_smc` 在**全量数据**上先算特征再按月份切分；(5) `backtest_month` 在信号 bar `i` 用 `entry = row['Open']` **同 bar 入场**（信号使用该 bar 收盘信息）；(6) Target = 下一根 bar 的 `Open→Close` 方向；(7) 回测无手续费、滑点、资金费；(8) 无 purge/embargo、无标签成熟度探针。 | ❌ **策略结论无效**（黄金 M5，且不可外推到 Bybit 15m） |
| `semsankken/xauusd_smc_trading_classifier`（HuggingFace model card） | LSTM 三分类（Buy/Sell/Hold），示例 Test Accuracy 0.9834→0.9650 | ✅ 读取 model card | 80/20 划分（未说明时间切分）；class weight `[1.0, 1.0, 0.1]`；~150k 行主要是 Hold 类，accuracy 被多数类支配；无手续费、无 EV、无 walk-forward、无混淆矩阵细节。 | ❌ 不是边际证据 |
| MQL5 article 22526（SMC OB/BOS/FVG + XGBoost ONNX，XAUUSD H1） | 12 特征 XGBoost 过滤 SMC，打印 CV ROC-AUC 并在 >=0.70 时称 “Good — model adds real edge”；2 个月回测 | ✅ 读取文章代码与说明 | 代码用 `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` 做 CV（时间序列被随机打乱，且 TP/SL 标签相互重叠 → 泄漏）；还打印 in-sample ROC-AUC；回测窗口仅 2026-02-02→2026-04-01（约 2 个月），结果以截图呈现，正文无 OOS 净 EV/成本/样本量；标签由未来 TP/SL 模拟得到（方向正确），但无 purge/OOS。 | ◐ 方法有参考价值（标签对齐 TP/SL），**正 EV 未证实** |
| `MoAbdullahi/smc-backtest` `ENTRY_MODEL_COMPARISON.md` | FVG/OB 入场相对 CHoCH 把 expectancy 从 −0.259R 提到 +0.070R/+0.113R/+0.086R | ✅ 读取对比文档 | 4 品种 M5 4 年，每组仅 6–35 笔；作者自述“none statistically distinguishable from zero”；momentum filter 是在 28 笔基线上 in-sample 得出的；未做多重检验修正；不是 ML，是规则对比。 | ◐ 只作为“入场位置可能改善 MAE”的假设，不能作为正 EV 证据 |

### 1.4 “Holdout AUC” 类声称怎么读

- **AUC 与净 EV 分离**：MDPI 论文 holdout AUC 0.6087（修 leakage 前虚高 ~0.20），但扣真实费用后净收益可忽略（✅）。AUC 0.60 对应的是排序能力很弱，而 Bybit 15m 的固定几何 + 约 40.66% 盈亏平衡胜率，对概率校准与成本极其敏感。
- **AUC 可被安慰剂达到**：ES/NQ FVG vs 随机 band 的 walk-forward AUC 几乎完全一致（0.597 vs 0.597；0.641 vs 0.646）（✅）。所以“AUC 高”必须附带：对照组（同波动/同距离/随机入场）、purged CV、扣成本净 EV、样本量、聚类调整 CI。
- **标签本身可能泄漏**：波动率/极值标签若由当前波动率决定，81–85% 正标签在预测时刻已知，无学习基线 PR-AUC 即可到 ~0.80（✅ arXiv 2607.17555）。任何目标/标签设计都必须先做 “no-learning baseline + future-mutation + 标签成熟度” 检查。
- **类别不平衡的 accuracy**：HF XAUUSD LSTM 的 98% test accuracy 在 Buy/Sell/Hold 三分类、Hold 占绝大多数时没有意义（✅ model card 无混淆矩阵细节，示例仍是占位 `0.XX`）。
- **结论**：本仓库不要以 AUC/accuracy/榜单 correlation 作为验收；以 §6 的净 EV 聚类调整下界为准。

### 1.5 Purged CV / embargo / 在线流式 ML 的权威参考

| 主题 | 来源 | 核验 | 要点 |
|---|---|---|---|
| Meta-labeling、triple-barrier、purging/embargo、CPCV、DSR | López de Prado, *The 10 Reasons Most Machine Learning Funds Fail*（GARP PDF / SSRN 3104816） | ✅ 读取 PDF | Pitfall #8：重叠标签 + 序列相关导致 CV 泄漏 → **purging**（移除标签区间与测试重叠的训练样本）+ **embargo**（测试之后 h 的样本不训练）；Pitfall #9：walk-forward 只产生一条路径且可被过拟合 → **Combinatorial Purged CV**；Pitfall #5：固定时间 horizon 标签不贴合实际退出 → **triple-barrier**；Pitfall #6：**meta-labeling**——初级模型决定 side，ML 只决定是否下注/仓位大小；Pitfall #7：uniqueness weighting / sequential bootstrap；Pitfall #10：DSR 修正多重试验。 |
| 书籍章节 | López de Prado (2018), *Advances in Financial Machine Learning*, Wiley, Ch.7 Cross-Validation in Finance | ✅（Wiley 目录页 + PDF 引用） | Purged K-Fold CV、embargo 的教材来源。 |
| PBO / CSCV | Bailey, Borwein, López de Prado, Zhu, *The Probability of Backtest Overfitting*（SSRN 2326253） | ◐（搜索摘要） | 用 CSCV 估计回测过拟合概率；多次试验修正的必要性。 |
| Deflated Sharpe Ratio | Bailey & López de Prado (2014), JPM 40(5):94–107（SSRN 2460551） | ◐（搜索摘要 + 10 Reasons PDF 引用） | 按试验次数、样本长度、偏度/峰度修正 Sharpe；不控制试验次数不能报显著。 |
| 在线/增量学习（股票） | DoubleAdapt: A Meta-learning Approach to Incremental Learning for Stock Trend Forecasting（KDD 2023；arXiv 2306.09862） | ✅（arXiv 摘要） | 数据分布/概念漂移下增量更新的适配器；说明“在线更新”本身是独立研究问题；本仓库可先做**批量 cadence refit**，不急着 meta-learning。 |
| 在线 ML 库 | River（`online-ml/river`） | ✅ 读取 README | `learn_one` / `predict_one`、drift detection、progressive validation；README 自己说“多数情况 batch 就够”，只在需要不重读历史或概念漂移时用 online。 |
| 重训 vs 不重训 | *When Drift Does Not Warrant Retraining*（ACM ICAIF 2026, DOI 10.1145/3858063.3858710） | ◐（ACM 403；搜索摘要） | 测试“冻结 / 用可观测市场状态做 in-context 条件化 / 重训”三者各自适用区间；提醒不要默认“漂移就重训”。 |
| Bybit 资金费历史 | Bybit V5 API `GET /v5/market/funding/history`（官方文档） | ✅ | 可回补历史 funding rate（200/request，`startTime`/`endTime`）；当前 lake 只有 OHLCV，模拟器未计 funding。 |
| Bybit 公开历史数据 / LOB | Bybit history-data 页面；arXiv 2506.05764 | ✅ 页面 / ✅ 摘要 | 公开门户存在；arXiv 2506.05764 用 Bybit 公开 100ms LOB（单日 2025-01-30，BTC/ETH/SOL）说明 LOB 数据可取但需另行采集，且其结果显示在预处理/特征工程到位后简单模型可匹配/超过复杂网络（单日 80/20 split，证据强度有限）。本仓库 governed lake 仍只有 OHLCV。 |

### 1.6 可借用 / 不可借用

**借用**
- Meta-labeling 思路：SMC 规则 = primary（决定 side/候选），ML = secondary（gate、ranking、size）；不要用 ML 重新预测方向。
- 标签用 triple-barrier 思想的现成实现：本仓库 `smc/simulator.py` 的 frozen geometry + 保守盘中 + `r_net` 就是“路径依赖退出标签”，优于方向标签。
- Purged walk-forward + gap/embargo +（研究阶段可选）CPCV；`smc/purge.py`（core_gates worktree）已提供 `purge_bars` / `purge_mask` / `boundary_trim_trades`，`smc/causality.py` 已扩展标签成熟度与未来突变探针。
- 匹配随机入场 / 安慰剂对照 + BH-FDR/DSR + 试验台账（trial ledger）；相关品种报告**有效 N**。
- 特征相关性去冗余、简单模型优先、CV 方差检查（G-Research 2nd、DRW 1st）。
- 因果多周期对齐：高周期特征只允许 `close_ms <= t` 的 backward `merge_asof`（MDPI 修正的正是这一对齐泄漏；本仓库 `ding_mtf` 已用该规则）。
- 流式：closed-bar-only、matured-label-only、drift/calibration 监控；River/DoubleAdapt 仅作参考，不是依赖。

**不借用**
- 任何“Kaggle 完美拟合 SMC”/排行榜分数作为可交易正 EV 证据；G-Research/DRW 指标是 correlation，不含费用。
- 公开 SMC+ML 正 EV 声明（hungpixi、HF LSTM、MQL5、MoAbdullahi）的结论数字；尤其不要复制其 swing/FVG/OB 特征代码（存在未来函数）。
- 用 `sign(close[t+H]−close[t])` 作为主标签（`wu_e2e` 已证明其与冻结几何的 2R/1.5R 回合结果错配：IS 73% → OOS 40.5%）。
- 调 geometry/TP/SL 去抬高胜率；在 OOS 上选阈值/权重；把无手续费的回测当 EV。
- 大 Transformer / RNN / RL：数据只有 4 个品种 × 175k 根 15m OHLCV（无 L2、无逐笔、无资金费），已有 LightGBM 60 特征在严格协议下 OOS 仍 ~40%；更大容量只增加过拟合与算力浪费。
- 跨交易所拼接（Binance 数据训练、Bybit 执行）：存在 venue mismatch（现有 `external_probe.md` 已记录）。

---

## 2. 正确的 Bybit 15m SMC E2E ML 设计

### 2.1 角色分工（meta-labeling）

```
SMC rules (frozen geometry)
  └─ 严格因果地产生候选信号 c_t (side, entry plan, SL/TP, score/u/c)
        ├─ baseline: 无 ML，按现有阈值规则过滤
        └─ ML gate/rank/size:
             P(win | c_t, features) 或 E[r_net | c_t, features]
             → 只决定：是否交易（gate）、多候选时的优先级（ranking）、仓位缩放（size）
```

- **side 永远由 SMC 规则决定**；ML 不产生方向、不改 SL/TP/TP1/TP2/30-70/保守盘中规则。
- 候选必须由**已确认**结构产生：swing 只有在右侧 `swing_right` 根 bar 收盘后才可用（确认时间 `t_conf = i + swing_right`）；FVG 三根形态在第三根收盘时确认；OB 在 displacement bar 收盘时确认；不允许 `low[i+1]`、`high[i+1]` 或“未来是否被 fill”类特征。
- 既有 `wu_e2e` 的 60 个特征可作为起点，但必须先逐列过因果审计；禁止任何“未来 swing/FVG fill/未来 MFE-MAE”特征。

### 2.2 标签：对齐模拟器回合结果

对每个候选信号 `t`（决策在 bar `t` 收盘），用**冻结几何**在 `smc/simulator.py` 上模拟：

- 入场：`t+1..t+3` 内可成交（现有契约）；出场：SL / TP1 / TP2 / policy A / 保守盘中（同 bar 同时触 SL 与 TP 时 SL 优先）。
- 成本：maker 2.0 bps / taker 5.5 bps（当前 reconciled）；扩展模拟加入 **funding** 与滑点场景（见 §2.6）。
- 主标签（二分类）：`y_win = 1[r_net > 0]`，其中 `r_net = net_pnl / (1% 风险金额)`（已有 `r_net` 列）。
- 主标签（回归，可选并更好）：`y_r = r_net`（连续），或 `y_net = net_pnl`；用于预测 E[R | signal] 并直接按预测 EV 排序/阈值。
- 辅助标签（仅用于诊断/消融）：`y_tp1 = 1[tp1_fill_ts_ms 非空]`、outcome 多分类（STOP_LOSS / TP1_THEN_BE / TP2 / …）。
- **标签成熟时间**：`outcome_close_ms = exit_ts_ms` 所在 bar 的收盘（或显式记录 `label_maturity_ms`）。只有 `label_maturity_ms <= now` 的样本才能进入训练/权重更新；`bing_online` 的 off-by-H 前视就是这里出错的，必须保留 `smc/causality.py::label_maturity_probe`（max_lead_ms ≤ 0）。
- 方向标签 `sign(close[t+H]−close[t])` 仅允许作为对照/辅助任务；它与冻结几何的回合结果错配（`wu_e2e` 证据），不能作为主标签。

### 2.3 特征因果性清单

| 类别 | 允许 | 禁止 |
|---|---|---|
| 低周期 OHLCV | 当前及过去 closed bars 的 returns/vol/range/body/wick/volume z/CLV 等 | 任何使用当前未收盘 bar 的值 |
| 高周期（1h/4h） | 仅 `higher_tf_close_ms <= t` 的 backward `merge_asof`；高周期 bar 必须已收盘 | 用进行中的高周期 bar；按 open_time 右对齐造成“未来 bar” |
| SMC 结构 | 已确认 swing / BOS / CHoCH / OB / FVG（含确认延迟）；`score/u/c`；距离最近已确认 zone | 用 `[i-lb, i+lb]` 窗口把未来 5 根算进 swing；用 `Low[i+1]` 判 FVG；用“未来 N bar 内是否回补” |
| 跨资产 | 同一 `close_ms` 或更早的其他 symbol 已收盘收益/波动 | 任何未来或同一未收盘 bar |
| 归一化/缩放 | 只在 IS 拟合（或严格 causal 的 rolling 统计）；保存 scaler | 在全样本上 fit StandardScaler/quantile |
| 元数据 | 时间/session（由 `close_ms` 确定）、symbol dummy | 使用未来才知道的 funding/next open/next bar 方向 |
| 标签衍生 | 无（标签只用于 loss，不进入特征） | 把 outcome/MFE/MAE/exit_ts 当特征 |

必须通过的因果测试（现有 + 新增）：
1. `feature_future_mutilation_test`：扰动 probe 之后所有 OHLCV，probe 及之前的特征不变。
2. `label_maturity_probe`：所有训练/更新样本 `outcome_close_ms <= decision/update time`，`max_lead_ms <= 0`。
3. `check_trade_causality`：`signal_ts < entry_ts <= exit_ts`，无同 bar 入场，边界 purge 违例为 0。
4. Shuffled-future / 置换标签 null：打乱标签或未来收益后，OOS 净 EV 与随机入场不可区分。
5. 增量特征与向量化特征逐 bar 一致（`smc/incremental.py` 已有 parity 测试）。

### 2.4 Walk-forward、purge 与 slow-feature memory

- **协议**：沿用严格月协议（58 个月，IS = H1，OOS = H2）作为主研究协议；训练只用**过去已成熟的 IS 窗口**（不能用当前 H2 或未来数据）。生产流式阶段可把历史已成熟的所有 past outcomes 作为训练数据（因为都是过去），但研究评估中每个 OOS block 仍只评估一次、训练截止严格在 OOS 开始前。
- **Purge（标签区间）**：候选回合的标签区间是 `[signal_ts, exit_ts]`（可变长度），不是固定 H。训练样本必须满足 `exit_ts <= train_end`，且 `exit_ts <= test_start - purge_bars × bar_ms`。即用 `smc/purge.py::purge_bars(horizon, bar_ms, slow_memory_bars) = max(horizon, slow_memory_bars)` 与 `purge_mask(...)`；对回合级数据用 `boundary_trim_trades` 把 IS 末尾和 OOS 开头各裁掉 purge。
- **Embargo / slow-feature memory**：若特征包含最长 L 根回看的慢特征（例如 `wu_e2e` 最长 384 bars = 4 天，或 EMA96 ≈ 1 天），相邻 train/test 特征高度自相关。除按标签长度 purge 外，embargo gap 取 `max(H_label, slow_memory_bars)` 并在 IS 上做敏感性消融（48 / 96 / 192 / 384 bars）。本仓库 core_gates 的 `purge_bars = max(horizon, slow_memory_bars)` 已为此预留参数。
- **OOS 预热**：`smc/rolling.py` 的契约是每个 H2 slice 从 flat 开始、特征 warmup 只用 `close_ms < window_start` 的 bar（历史 past bars 允许用，不构成前视）；scaler/阈值/权重不得读 H2。
- **IS-only 拟合**：模型权重、特征标准化、阈值、decay 半衰期、ensemble α、purge/embargo 选择、early stopping 全部在 IS 内用**内层 purged time-ordered CV** 选；OOS 只看一次；结果写入可审计 JSON/CSV。
- **最小样本**：IS ≥ 200 回合（gate 训练/阈值选择），OOS ≥ 50 回合（单 block 仅作 sanity floor；主推断用跨 block pooled OOS，原因见 §6）。

### 2.5 模型阶梯（IS-only 阈值/权重）

| 阶段 | 模型 | 输入 | 训练/调参 | 预计成本（估算，未运行） | 目的 |
|---|---|---|---|---|---|
| Gate v0 | 无 ML | 现有候选 + 阈值 | 现有 `u_max/c_max/min_score` IS grid | 58 月基线约 146s/5 核（已有 README） | 基线对照；所有 ML 必须**严格优于**它 |
| Gate v1 | Logistic Regression（L2）或 `SGDClassifier(loss="log_loss", partial_fit)` | 20–40 个因果特征（标准化、缺失/异常处理）；可选 symbol dummy | L2 强度/阈值只在 IS 内层 CV；`sample_weight` = recency（§5）；probability calibration（IS OOF Platt/isotonic） | 每 fold <0.1s；58 folds × ~50 配置 ≈ 几分钟 CPU | 低成本验证“线性可用的信息是否存在”；可解释系数 + 校准 |
| Gate v2 | 浅层 LightGBM | 同 v1 特征（可加少量交互） | `max_depth 3–5`、`num_leaves ≤ 15`、`min_child_samples ≥ max(50, 1% N)`、`lr 0.03–0.05`、`n_estimators 100–300` + IS 早停、`colsample_bytree 0.6`、`subsample 0.7`、`reg_lambda`；目标 logloss 或 L2 on `r_net` | 每 fold ~0.1–0.5s（N ≤ 10k, 40 特征）；58 folds × ~100–200 配置 ≈ 30–80 分钟 CPU（8 核） | 捕捉非线性但严格浅层；必须配合置换 null 与 trial ledger |
| Gate v3（可选） | 浅层 MLP（2×32/64，dropout，早停，标准化） | 同 v1/v2 | 仅当 v2 在 OOS pooled 净 EV LCB > 0 且稳健时才试；seed 平均；IS 内层 CV | CPU 可跑；GPU 仅在 CPU 预算不够时 | 只在有信号后验证是否值得；不是优先项 |
| 禁止（现阶段） | Transformer / RNN / 深 LOB 模型 / RL | — | — | — | 数据量与数据质量不支持；无 L2/逐笔/资金费；`wu_e2e`/`bing_online` 已证 bar 代理无方向边际；RL 奖励稀疏且模拟器保真度不足 |

**阈值/权重规则**：在 IS 内层 purged OOF 预测上选 `threshold`（或 `score = E[r_net]` 的截断点）、`recency τ`、`ensemble α`。目标函数不是 raw WR，而是 **IS 净 EV LCB（聚类调整）+ 最小交易数**；OOS 冻结后只评估一次。`net_expectancy_wilson_lb` 目前是 `mean − 1.96 SE` 的正态近似（见 `smc/metrics.py`），需要按 §6 改造并明确命名。

### 2.6 成本模型与净 EV

至少报告以下情形（固定其他规则，只改成本）：

| 成本项 | 基准 | 压力/消融 |
|---|---|---|
| 手续费 | maker 2.0 bps / taker 5.5 bps（reconciled） | 0 bps（诊断上限）、2.0、5.5、10 bps |
| 滑点 | 0 bps（基准现有） | 2 bps、5 bps（市价腿） |
| 资金费（funding） | 当前模型未计（缺口） | 用 Bybit `/v5/market/funding/history` 回补 8h funding，按持仓跨结算时刻计入；报告 0 / 实际历史 / ±压力 |
| 盘中约定 | 保守 SL-first（主口径） | Nautilus TP-first 仅作一致性验证（已有 `nautilus_parity`） |

- **净 EV 优先于毛利/胜率**：基线 OOS 毛利 +352,213，但费用 −636,471，净 −284,258（`FINAL_REPORT_zh.md`）；任何 ML gate 必须在扣费后净 EV 为正，否则只是“少亏”或“换一种亏法”。
- 费用可先预计算每笔的 `gross_pnl`、各 leg 的 maker/taker 构成、持仓时长（funding 次数），再对不同 fee/slippage/funding 场景做向量化重算，避免反复跑完整模拟器（见 §3）。

### 2.7 与现有 `wu_e2e` / `bing_online` 的差异（为什么这次设计不同）

| 维度 | `wu_e2e`（已失败） | `bing_online`（已失败） | 本设计 |
|---|---|---|---|
| ML 角色 | 直接预测 `sign(close[t+4]−close[t])`，再套 SMC 几何 | 在线预测 4-bar 方向 + gate | **只对 SMC 候选做 gate/rank/size**；side 由 SMC 决定 |
| 标签 | 固定 H=4 方向（与 2R 退出错配） | 固定 H=4 方向 | **模拟器回合结果 `r_net` / `win`**（路径依赖、含费用） |
| 训练窗口 | 当月 H1 或 expanding | 在线 16 bar refit | 月协议 past-IS + purge/embargo；流式读 matured labels |
| 选择目标 | `net_expectancy_wilson_lb`（正态、无聚类） | 同 | 净 EV **聚类调整 LCB** + IS≥200；WR 仅 monitor |
| 成本 | 基准 fees | 基准 fees | fees × slippage × funding 压力网格 |
| 结果 | IS 73% → OOS 40.5%，无边际 | IS 41.0% → OOS 39.1%，无边际 | 若仍无边际，按预注册 kill criterion 停止，而不是加模型复杂度 |

---

## 3. 算力计划（预算花在哪）

**原则**：算力花在 **统计功效与稳健性**（WF folds × fee/funding 网格 × 特征/标签/purge/recency 消融 × seeds × 置换 null），不花在更大模型。

| 项目 | 配置 | 单位成本 | 预算（估算，未运行） |
|---|---|---|---|
| 基线 no-ML | 58 月、5 核（已有） | ~146s/次 | 1–2 次（基线 + 新成本情景） |
| 候选 + 标签预计算 | 一次性生成全量候选、回合结果、`exit_ts`、特征矩阵 | 分钟级 CPU | 1 次构建，缓存 parquet |
| Fee/funding/slippage 网格 | 每回合重算（固定交易，改成本） | 向量化 O(n) < 秒 | 10–30 场景 × 每次 <5s |
| Gate v1（logistic/SGD） | 58 folds × ~50 配置（特征集 3–5 × decay 4 × purge 3 × seed 2） | <0.1s/fit | ~5–15 分钟 CPU（5–8 核） |
| Gate v2（LightGBM） | 58 folds × ~100–200 配置（特征集 4 × labels 3 × decay 4 × purge 3 × seed 2 = ~288，先粗筛） | 0.1–0.5s/fit | 30–120 分钟 CPU（8 核）；可用 TimeLimit/early stop 控制 |
| 置换/随机入场 null | 200–1000 次标签/方向置换（与主配置同流程） | 复用预计算候选/结果（秒级重算） | 10–30 分钟 CPU |
| Block bootstrap / 聚类 CI | 1000–5000 次重采样（月 block × symbol） | 纯统计，毫秒–秒 | 分钟级 |
| 可选 MLP | 58 folds × 3–5 配置 × 3 seeds | CPU 数秒–数十秒/fit | 仅当 v2 有信号；GPU 仅在必要时 |
| 流式回放测试 | 1–2 个窗口的 bar-by-bar 回放 vs 批量 | 与批量同量级 | 单窗口分钟级 |

**为什么不用 GPU/大模型**：4 个 symbol、15m、5 年、无 L2/逐笔/资金费，特征只有 bar 代理；`wu_e2e`（LightGBM，60 特征）严格协议 OOS 40.5%，`bing_online` OOS 39.1%，都接近基线 39.16%。在此信噪比下，增加容量只会更快过拟合，且算力会挤掉更有价值的 fee/ablation/置换测试。若未来引入 LOB 数据（§7 P3），才重新评估浅层 CNN/LOB 模型。

---

## 4. Rolling OHLCV 与流式架构

目标：**不重载全量历史**，只靠 closed bars 增量维护特征/标签/模型；推理与训练解耦；所有状态可幂等重建、可审计。

### 4.1 摄入与存储

- **closed-bar-only**：只接受已收盘 15m bar（`now >= open_time_ms + 900_000`）；拒绝/丢弃进行中的 bar；K 线拉取使用 REST `/v5/market/kline` 回补（含 `start`/`end`），WS 只作触发。
- **15m 网格校验**：Bybit 永续 24/7，预期网格步长 900,000 ms；检查时间单调、重复、缺口；缺口写入 `gap_log`（symbol, expected_open_ms, actual_open_ms, detected_at, backfilled_at），**不静默 forward-fill**；缺口期间特征标记 stale，回补后再恢复；单品种首根 bar 前做 warmup。
- **幂等 upsert**：主键 `(symbol, open_time_ms)`；重复投递/重试覆盖同一行（last-write-wins + `ingested_at`/来源校验）；写入按 `symbol=/year=/month=` 分区 parquet；当前活跃分区采用“写临时文件 → fsync → 原子 rename/替换”，或按天/月合并去重；写后更新 manifest（行数、min/max open_time、sha256）。重放任意区间应得到完全相同的数据集（content hash 一致）。
- **特征缓存**：`(symbol, open_time_ms, feature_version)` 只存增量产出的特征；不存未来列；特征版本变更时按需从原始 bars 重算并校验增量=向量化。

### 4.2 增量特征与推理

- 每 symbol 一个 **ring buffer**（numpy 固定长度，容量 L ≥ 最长回看 + margin，例如 L=1024；warmup 不足则跳过信号），按 `open_time_ms` 索引；
- 每次新 bar 收盘：写入 ring buffer → 更新增量状态（复用 `smc/incremental.py`，并每 N 根或重启时与 `smc/data.py` 向量化重算一段切片做 parity 校验）→ 更新 1h/4h 聚合状态（仅当高周期 bar 收盘）→ 计算 SMC 候选（确认延迟严格）→ 若有候选则读取特征 → 模型 `predict_proba` / 预测 `E[r_net]` → gate/rank/size → 生成 `entry` 计划（按现有契约下一 bar 成交）→ 写入 decisions 表。
- 高周期与跨资产同样只允许已收盘 bar 对齐（`close_ms <= t`）；跨资产用当前已收到的最新 closed bar，并记录每资产的 bar 时间戳用于一致性检查。

### 4.3 标签成熟缓冲与 cadence refit

- 每个已开仓回合保存 `pending_round`：signal features、decision time、model_version、entry plan；每根新 bar 收盘推进 SL/TP/TP1/TP2（保守盘中），在 `exit_bar` 收盘时解析 outcome，计算 `net_pnl`、`r_net`、`fees`、funding（若启用），写入 **matured-label ring buffer**（容量 W 如 6000 条或最近 30/90 天）。
- 只有 `label_maturity_ms <= now` 的样本可用于训练/权重更新；`pending` 与 `matured` 分开持久化，崩溃重启后从磁盘重建（幂等）。
- **Cadence refit**：每 16 bar（4h）或每日/每周（按预算）触发训练；冻结当前成熟标签快照（immutable snapshot）→ 在独立 trainer 进程训练（滚动窗口 / recency weighting / 多窗口 ensemble，IS-only 校准）→ 在内部 purged time-split 上验证净 EV LCB + 校准 → 通过则发布新 model artifact（模型、scaler、特征列表、threshold、版本号、hash、训练区间、标签截止时间），推理侧原子切换；失败/崩溃保留旧模型；无合格模型时回退到 no-ML 或停用（halt）。
- **推理/训练解耦**：推理路径只读模型 registry 和 ring buffer；训练路径只读快照 parquet/标签表 + 写 registry；不共享内存、不阻塞推理；训练延迟或失败不影响下单决策（可观测的 `model_version` 落盘）。

### 4.4 伪代码

```python
# ---------- 1) 摄入：closed-bar-only + 幂等 upsert + gap 校验 ----------
BAR_MS = 900_000

def on_closed_bar(raw_bar, now_ms):
    bar = validate_bar(raw_bar)                 # OHLCV types, symbol
    assert now_ms >= bar.open_time_ms + BAR_MS  # 必须已收盘
    bar.close_ms = bar.open_time_ms + BAR_MS
    # 幂等 upsert (symbol, open_time_ms)
    upsert_partitioned_parquet(
        table="bars_15m",
        key=("symbol", "open_time_ms"),
        row=bar,
        partition=("symbol", year(bar.open_time_ms), month(bar.open_time_ms)),
        atomic=True,
    )
    # 网格缺口检查（期望 15m 连续；缺口只记录，不 fill）
    prev = last_closed_open_time(bar.symbol)
    if prev is not None and bar.open_time_ms > prev + BAR_MS:
        log_gap(bar.symbol, prev + BAR_MS, bar.open_time_ms)
    refresh_manifest("bars_15m")
    return bar

# ---------- 2) 每根收盘 bar：特征/候选/推理 ----------
def on_bar(symbol, bar, now_ms):
    ring[symbol].push(bar)                       # 固定容量 L
    inc_state[symbol].update(bar)                # 与向量化特征 parity
    if not all_higher_tf_bars_closed(symbol, bar.close_ms):
        raise RuntimeError("causal alignment violated")
    cand = smc_engine.detect_candidate(symbol, bar.close_ms, inc_state[symbol])
    if cand is None:
        return
    x = build_causal_features(symbol, bar.close_ms, ring, inc_state)  # 仅 <= close_ms
    artifact = model_registry.current()          # 原子读取，(model, scaler, thr, version)
    score = artifact.predict_score(x)            # P(win) 或 E[r_net]
    if not gate_pass(score, x, artifact):        # gate/rank/size；side 来自 cand
        return
    order = plan_entry(cand, size=size_for(score, cand))
    decisions.append(Decision(signal_ts=bar.close_ms, features=x,
                              score=score, model_version=artifact.version,
                              order=order))
    pending.append(PendingRound(decision=decisions[-1], state="OPEN"))

# ---------- 3) 标签成熟缓冲 ----------
def advance_pending(matured_bars, now_ms):
    for r in list(pending):
        r.update_path(matured_bars[r.symbol][-1], conservative_sl_first=True)
        if r.exit_resolved_at_bar_close():
            outcome = r.finalize(fee_grid, funding=None)   # net_pnl, r_net, win
            assert outcome.label_maturity_ms <= now_ms     # 标签已成熟
            matured_buffer.push(LabeledSample(
                x=r.features, y_win=int(outcome.net_pnl > 0),
                y_r=outcome.r_net, exit_ts=outcome.exit_ts_ms,
                outcome_close_ms=outcome.label_maturity_ms,
                symbol=r.symbol, signal_ts=r.signal_ts,
                model_version=r.model_version,
            ))
            pending.remove(r)

# ---------- 4) Cadence refit（独立 trainer 进程，不阻塞推理） ----------
def refit_loop(cadence_bars=16):
    while running:
        wait_for_new_bars(cadence_bars)
        now_ms = latest_closed_close_ms()
        snapshot = matured_buffer.snapshot()          # immutable
        train_end = now_ms - PURGE_BARS * BAR_MS      # slow-feature embargo
        train = [s for s in snapshot
                 if s.outcome_close_ms <= train_end    # 标签成熟 + purge
                 and not overlaps_embargo(s, train_end)]]
        if len(train) < MIN_TRAIN:
            continue
        model = fit_with_recency(train)               # logistic / LightGBM
        val = inner_purged_ts_cv(train)               # IS-only 选阈值/α/τ
        thr = select_threshold_net_ev_lcb(val)
        artifact = ModelArtifact(model, scaler, feat_list, thr,
                                 version=next_version(), trained_until=train_end)
        # 验证门：IS 净 EV LCB > 0 且校准达标才发布
        if validation_gate(val, artifact):
            model_registry.publish_atomic(artifact)

# ---------- 5) 重启恢复 ----------
def recover():
    bars = load_recent_bars(max_lookback=L)           # 只读最近 L 根 + 当前分区
    rebuild_ring_and_incremental_state(bars)
    pending = load_pending_rounds()                   # 未成熟回合
    matured_buffer = load_matured_labels()            # 只读 matured
    verify_parity_with_vectorized(bars)               # 增量=向量化
    assert model_registry.current() is not None or fallback_no_ml()
```

### 4.5 回放一致性与测试

- **重放幂等**：同一批原始 bars 重复 ingest 2 次，parquet `bars_15m` content hash 相同；重复 key 不增行。
- **缺口测试**：删除一根 bar 再补回，`gap_log` 记录一次，回补后数据恢复一致；缺口期间特征标记 stale、不交易。
- **增量 parity**：流式增量特征与 `smc/data.py` 向量化特征逐 bar 相同（已有 `smc/incremental.py`）。
- **流式 vs 批量回测 parity**：在测试窗口（如 2026-09..10）用流式管线逐 bar 重放，决策/成交/净 PnL 与 `smc/simulator.py` 批量结果在容差内一致（记录每个差异原因）。
- **因果探针**：在流式路径重复跑 `feature_future_mutilation_test`、`label_maturity_probe`、`check_trade_causality`。
- **故障**：trainer 挂掉/模型文件损坏时推理继续用旧 model_version；无模型时 halt；重启从磁盘状态恢复，不依赖内存。

---

## 5. Recency weighting 与多窗口集成

### 5.1 方法

1. **时间衰减样本权重（单模型）**
   - 对 matured 样本 `i`，`age_i = (train_end_ms - outcome_close_ms_i)`；
   - 指数衰减：`w_i = exp(-ln 2 · age_i / half_life)`（half-life 例如 15d/30d/60d/120d/∞）；或分桶权重（最近 1m=2m=6m=24m 阶梯权重）。
   - 归一化使 `mean(w)=1`；与唯一性/重叠权重（López de Prado uniqueness weighting）相乘，避免高度重叠的交易样本主导梯度。
   - 在 sklearn `sample_weight` / LightGBM `sample_weight` 中使用；half-life 只在 IS 内层 purged CV 选择。
2. **多窗口 ensemble（1m / 2m / 6m / 24m）**
   - 训练 k 个模型 `M_w`，窗口分别只用最近 1/2/6/24 个月的 matured 样本（窗口端点 ≤ train_end，且满足 purge）；
   - 每个模型输出 score `s_k(x)`（logit 或预测 `E[r_net]`）；
   - 组合：`s(x) = Σ α_k s_k(x)`，α 约束在 simplex（softmax 参数化）或通过 logistic stack；
   - **α 只在 IS 的 out-of-fold（内层 purged CV）上拟合**：在每折训练子集上训练各 `M_w`，在验证子集上生成 `s_k`，最小化净 EV 或 logloss 并在阈值网格上选 α+threshold；OOS 冻结。不得用 OOS 调 α。
   - 也可以做在线 expert weighting（Hedge/指数权重更新），但更新只能用 `outcome_close_ms <= now` 的样本，并且要纳入 trial ledger；本研究阶段建议先用固定 IS 校准的 α，复杂度更低。
3. **权重与阈值联合选择**：目标函数是 IS net EV LCB（§6）而非 AUC/WR；网格搜索阈值/α 时记录试验次数，OOS 前固定。

### 5.2 局限性（必须写进预注册）

- **不能从负基线创造边际**：若 SMC 候选本身扣费后净 EV < 0（基线 OOS −24.90 USDT/回合），时间衰减/编码 ensemble 只是重新分配亏损，无法凭空产生正期望；`wu_e2e`（IS 73% → OOS 40.5%）和 `bing_online`（IS 41.0% → OOS 39.1%）就是证据。
- **有效样本量下降**：短 half-life / 1m 窗口把有效 N 进一步缩小；本来就 ±13.6pp@n=50 的 CI 会更宽；4 个相关 symbol 的聚类效应再放大方差（§6）。
- **过拟合风险增加**：half-life、窗口长度、α 都是选择维度；不记入 trial ledger 会制造 false discovery。用 IS 内层 CV + BH-FDR/DSR 控制。
- **标签重叠**：回合标签区间可变且重叠（多个并行持仓、同 bar 多 symbol），衰减权重不消除重叠自相关，仍需 purge/embargo/唯一性权重。
- **概念漂移未必存在**：没有证据表明最近的新闻/regime 更相关；`When Drift Does Not Warrant Retraining`（◐）提醒不要默认重训/加权更好。若 IS 上衰减不改善净 EV LCB，则选 ∞ half-life（不加权）。
- **校准漂移**：不同窗口模型概率尺度不同，必须先校准再平均；否则 ensemble 只是标签平均。

---

## 6. 验收标准重设计（Acceptance）

### 6.1 指标定义

对回合 `i`（含所有 symbol、所有 OOS block），定义：

- `net_pnl_i`（USDT，扣 maker/taker fee；可选扣 funding/slippage）；`r_net_i = net_pnl_i / risk_amount_i`。
- **主指标：净期望 `net_expectancy = mean(net_pnl_i)`（或 `mean(r_net_i)`）的聚类调整下界**：
  - 两向聚类（symbol × month/block）CRSE：`SE_cluster`；`LCB = mean − t_{1-α, G-1} · SE_cluster`（G 为 cluster 数；G=4 时用 t 分布而非 1.96）。
  - 或 block bootstrap：按时间 block（月）有放回重采样，bootstrap 5th percentile 作为 LCB；同时报告 symbol 聚类结果。
  - 接受条件：`LCB > 0`（净额）且在 fee/funding/slippage 压力情形下不翻负（或给出明示的成本假设）。
- **次要指标**（monitor，不是 gate）：
  - 胜率 `WR = wins/n`，`win_rate_wilson_lb = wilson_lower(wins, n)`；**盈亏平衡胜率** `WR_BE = −avg_loss / (avg_win − avg_loss)`（用扣费后净 PnL）。
  - 基线实测：`avg_win = +985.19`, `avg_loss = −674.97` → `WR_BE = 40.66%`；OOS WR 39.16% 比盈亏平衡低 1.50pp。
  - 分 symbol / 分 block 稳定性：正净 EV 的 block 比例、symbol 集中度（如单一 symbol 贡献 >50% 净利要警告）、max drawdown、profit factor、right-tail share。
  - 校准：Brier / 可靠性曲线；概率均值与实际 WR 偏差。
- **不再使用**“IS>60% 且 OOS>60%”作为唯一上线 gate：它把 60% 这个任意阈值当目标（且未考虑 avg win/loss 几何与费用），却允许净 EV 为负。保留胜率为 monitor，用净 EV LCB 做 gate。

### 6.2 样本量与置信区间数学

设独立回合胜率估计 `p̂`，n 回合；正态近似 95% 半宽 `1.96·sqrt(p(1−p)/n)`；Wilson 区间见下：（以 `p=0.40` 为例，脚本计算）

| n | 正态 95% 半宽 | Wilson 95% 区间 | 说明 |
|---:|---:|---|---|
| 50 | **±13.58pp** | [27.6%, 53.8%]（−12.4 / +13.8pp） | 题目所述“50 rounds ~±13.6pp CI at 40% WR”✅；50 回合几乎无法区分 40% 与任何 27–54% 的真值 |
| 200 | ±6.79pp | [33.5%, 46.9%] | 单月/单 block 仍很宽 |
| 500 | ±4.29pp | [35.8%, 44.4%] | |
| 1,000 | ±3.04pp | [37.0%, 43.1%] | |
| 2,000 | ±2.15pp | [37.9%, 42.2%] | |

**功效（80%，双侧 α=0.05，单比例检验）**
- 区分 `p0=50%` vs `p1=40%`：`n ≈ 194`（双侧）/ `153`（单侧）。
- 区分 `p0=50%` vs `p1=45%`：`n ≈ 783`（双侧）/ `617`（单侧）。
- 区分 `WR_BE=40.66%` vs `42.16%`（+1.5pp）：`n ≈ 8,444`（双侧）。
- 区分 `40.66%` vs `45%`：`n ≈ 1,014`（双侧）；vs `50%`：`n ≈ 220`（双侧）。
- 结论：**OOS≥50 只是最低合法性门槛，不足以证明边际**；主推断必须 pooled across 58 个 block（基线 OOS 11,418 回合，但也只有 ~1.5pp 的差距量级），且单 block 结论仅作监控。

**相关 symbol 的聚类调整（4 个相关品种）**
- 设计效应 `DEFF = 1 + (m−1)·ρ`，`N_eff = N / DEFF`（m = 每 cluster 平均回合数；balanced 时 m = N/4）。
- 以 N=50、p=40%、4 symbols（m=12.5）：

| 组内相关 ρ | DEFF | N_eff | 95% 半宽（正态，p=0.4） |
|---:|---:|---:|---:|
| 0.1 | 2.15 | 23.3 | ±19.9pp |
| 0.2 | 3.30 | 15.2 | ±24.7pp |
| 0.3 | 4.45 | 11.2 | **±28.6pp** |
| 0.5 | 6.75 | 7.4 | ±35.3pp |

- N=200 且 ρ=0.3 时：DEFF=15.70、N_eff=12.7、半宽 ±26.9pp——即使 200 回合，相关 4 品种下仍然很宽。
- 实际仓位的 4 个 symbol（BTC/ETH/SOL/BNB）应报告两向聚类 SE（symbol × month block）和 block bootstrap；注：symbol 聚类只有 G=4 个 cluster，CI 应使用 t(G−1) 临界值（双侧 3.182 / 单侧 2.353）而非 1.96。
- 实证参考（本仓库基线 OOS，`artifacts/baseline_monthly/all_trades.csv`，本次直接重算）：
  - `n=11,418`，`net_pnl` 均值 −24.90 USDT；naive SE 8.50（95% CI −41.6…−8.2），**symbol-cluster SE 21.62**，block-cluster SE 8.56，two-way SE 21.67；
  - 各 symbol 净 EV 差异极大：SOL +24.24、ETH −11.47、BTC −50.33、BNB −70.98 USDT/回合——证明不能把 4 个品种当独立样本；
  - WR 39.16%：naive 半宽 ±0.90pp，symbol-cluster ±1.31pp，block-cluster ±1.02pp。
- 另注：`smc/metrics.py` 里 `net_expectancy_wilson_lb` 当前实现为 `mean − 1.96·SE`（不是 Wilson，且没有聚类/重叠修正）；改造时建议改名 `net_expectancy_normal_lb`，新增 `net_expectancy_cluster_lcb` 与 `block_bootstrap_lcb`，避免误读。

### 6.3 多重检验与试验台账

- 每次改动（特征、标签、阈值、half-life、ensemble 权重、purge 长度、模型）都记入 **trial ledger**（JSONL：config hash、hypothesis、IS 指标、OOS 是否看过）；OOS 只在预注册后看一次。
- 报告 **Deflated Sharpe / PSR** 或 BH-FDR 校正（按试验次数）；基线研究已显示未修正的“显著性”会误导（harshatangirala 的 38/44 虚假显著、AaroN 的 0/210 过 FDR）。
- 对照组：matched random-entry / 同波动随机 bar / 标签置换；任何 ML 结果必须显著优于对照组才可继续。

### 6.4 预注册验收谓词（建议）

对预注册主配置（单一主模型 + 单一标签 + 单一成本基准），在严格月协议、过去-IS 训练、OOS 只评估一次的前提下：

1. `OOS pooled n ≥ 200`（且每个 block `OOS n ≥ 50`；IS 训练样本 `≥ 200`）。
2. `net_expectancy`（USDT 或 R，扣 base fees）的**聚类调整 LCB（one-sided 95%，symbol × block 两向 + block bootstrap 5th percentile）> 0**；在费用 + 滑点 + funding 压力情形下 LCB 不翻负（若翻负，标注“成本敏感，不可上线”）。
3. 稳健性：OOS 正净 EV 的 block 比例 ≥ 50%；正贡献 symbol ≥ 2；剔除单一最佳 symbol 或单一最佳 block 后仍 `LCB > 0`（或明确报告集中度风险）。
4. 控制：IS-only 选择（无 OOS 调参）；所有因果/标签成熟度/purge 探针通过；置换标签 null 下 OOS 净 EV 不显著优于 0（检验有效）。
5. 监控（非 gate）：WR、Wilson LB、`WR_BE`、回撤、profit factor、校准误差、每日/每 block 稳定性。
6. 多重检验：报告试验总数与 DSR/FDR 修正；未通过则不得宣称有效。

**重要**：若 P1/P2 在严格协议下得到 `LCB ≤ 0`，按预注册 kill criterion 停止加模型；先转向数据/标签/状态变量改进（P3），而不是继续调超参。

---

## 7. 可执行路线图（按优先级）

> 以下命令/文件名是**计划**，尚未在本 worktree 创建（本任务只读代码、只写文档）；请由实现 worktree 落地。可依赖：`smc/purge.py`（core_gates worktree 已有，合并后可用）、`smc/simulator.py`、`smc/rolling.py`、`smc/data.py`、`smc/incremental.py`、`smc/causality.py`、`smc/metrics.py`。

### P0（最高优先，1–2 天）：先把标尺做对

1. **扩展指标**：在 `smc/metrics.py`（或新增 `smc/stats.py`）加入：
   - `cluster_robust_se(x, clusters)`（两向 symbol×block；G=4 时按 t 分布）；
   - `net_expectancy_cluster_lcb(rounds, alpha=0.05)`；
   - `block_bootstrap_lcb(rounds, block_col="month", n_boot=2000)`；
   - `breakeven_win_rate(avg_win, avg_loss)`、`wilson_interval(wins, n)`；
   - 把现有 `net_expectancy_wilson_lb` 更名/标注为 normal approximation（或保留 key 但加 `net_expectancy_cluster_lcb` 并在报告改口径）。
   - 验收：用 `artifacts/baseline_monthly/all_trades.csv` 重算并对照本文 §6.2 数字（n=11418、EV −24.90、naive SE 8.50、symbol SE 21.62、WR_BE 40.66%）。
2. **预注册模板 + trial ledger**：新增 `docs/experiments/TRIAL_LEDGER.md`（或 `branches/ml_gate/trial_ledger.jsonl`）与一页预注册模板（主假设、主标签、主成本、阈值/权重选择步骤、试验计数、kill criterion）。
3. **候选 × 结果数据集**：在 `branches/ml_gate/`（独立分支目录，遵守 branch contract）新增：
   - `build_signal_dataset.py`：对 58 个月所有 SMC 候选信号，计算因果特征（复用 `smc/data.py`，从 `wu_e2e/features.py` 审计后取用；先逐列做因果审查，剔除 future swing/FVG fill），记录 `signal_ts`, `symbol`, `direction`, `features`, `entry/exit_ts`, `exit_bar_close_ms`（标签成熟时间）, `r_net`, `net_pnl`, `fees`, `outcome`, `block_id`；保存 parquet。
   - 因果/泄漏自检：调用/复用 `smc.causality.feature_future_mutilation_test`、`label_maturity_probe`（`max_lead_ms <= 0`）、`check_trade_causality` + `smc.purge.purge_mask` 边界检查。
   - 验收：候选数/回合数与基线一致；特征/标签因果探针全过；重复运行 parquet hash 一致。

### P1（2–4 天）：Gate v1（logistic/SGD）与严格 walk-forward

4. `branches/ml_gate/run_gate_v1.py`：
   - 训练样本 = 过去 matured 回合（IS-only；按月协议 expanding past-IS；purge/embargo 用 `max(H_exit, slow_memory_bars)`；测试 48/96/384 bars 敏感性）。
   - 特征标准化只在训练折拟合；模型 L2 logistic / SGD partial_fit；`sample_weight` 先设 1（P1 不加权），再测试 half-life（P2）。
   - 阈值/权重只在 IS 内层 purged CV 选（目标：IS net EV cluster LCB，min IS trades ≥200）；OOS 冻结评估一次。
   - 报告：pooled OOS 净 EV + cluster LCB、block bootstrap、WR monitor、WR_BE、按 block/symbol 分解；与 no-ML 基线、随机入场/标签置换对照。
   - 验收：若 OOS net EV LCB ≤ 0（在 base fee），如实记录负结果，不加复杂度；继续 P2 仅做预注册消融。

### P2（3–5 天）：Gate v2（浅层 LightGBM）+ 消融网格 + 多重检验

5. `branches/ml_gate/run_gate_v2.py`：浅层 LightGBM（参数见 §2.5）；同时跑：
   - 标签：`y_win` vs `y_r`（regression）vs 辅助 `y_tp1`；
   - 特征组消融：SMC 上下文 / 价格量价 / 高周期 / 跨资产（逐组去掉）；
   - purge/embargo：48 / 96 / 192 / 384 bars；
   - recency：half-life ∞ / 120d / 60d / 30d / 15d，以及多窗口 1m/2m/6m/24m ensemble（α 只在 IS OOF 校准）；
   - 成本网格：fee/slippage/funding 场景（§2.6）；
   - seeds ≥ 3；置换 null ≥ 200 次；全部写入 trial ledger；OOS 只有在主配置预注册后看一次（消融可以在 IS 内层评估，OOS 只对最终预注册的少数配置评估，避免 OOS 被用于搜索）。
   - 验收：通过 §6.4 谓词才进入 P3/P4；否则写负结果报告并停止 ML 路线。

### P3（若有信号或 ML 负结果后的最高价值方向）：数据与标签改进

6. **Funding 数据**：用 Bybit `/v5/market/funding/history`（官方文档已核验）回补 BTC/ETH/SOL/BNB 资金费，加入模拟器成本（按持仓跨 8h 结算计费）与特征（当前/过去 funding、funding 变化）；重跑基线确认资金费对 EV 的影响量级。
7. **LOB/逐笔数据评估**：当前 governed lake 无 L2；arXiv 2506.05764 表明 Bybit 公开 LOB 可获取但需另行采购/采集（单日样例不含 5 年）；记录为数据缺口，不把付费/不可得数据写进承诺。若未来有 L2，再评估浅层 LOB 特征/模型（先做 §1 的对照与成本）。
8. **标签/状态变量**：在**冻结几何**前提下（不改 TP/SL/30-70），测试预注册的辅助任务/状态变量（如 regime/session/volatility state、跨资产 BTC lead-lag），以及 meta-labeling 的 size 模型（side 仍由 SMC）。任何改动进 trial ledger。

### P4（仅当 P1/P2 通过验收）：流式生产路径

9. 按 §4 实现 `streaming/`：
   - `ingest.py`（closed-bar-only、idempotent upsert、gap log、manifest）；
   - `state.py`（ring buffer、增量特征、1h/4h 对齐、cross-asset）；
   - `labels.py`（pending rounds、保守盘中推进、matured buffer、成熟度 assert）；
   - `trainer.py`（独立进程，cadence refit、purged inner CV、模型 registry 原子发布）；
   - `infer.py`（gate/rank/size，fallback/halt，decision log）；
   - tests：幂等重放、缺口、增量 parity、流式 vs 批量回测 parity、未来突变、标签成熟度、故障恢复。
   - 验收：测试窗口的流式决策/成交/净 PnL 与批量模拟器一致（容差内并解释差异）；paper/testnet 小资金前瞻观察 ≥ 预注册周期后再谈实盘。

### 时间/止损线

- P0–P2 总体以“严格协议下 OOS 净 EV LCB > 0”为唯一继续信号；若在预注册主配置下失败，按 kill criterion 记录负结果，转向 P3 数据改进，**不得通过调 geometry/TP/SL/30-70 或在 OOS 上筛单来“救活”**（与 `FINAL_REPORT_zh.md` 结论一致）。
- 不启动大模型/RL/Transformer 工作项，除非 P3 引入新数据源（如 L2）且预注册的简单基线仍有正 EV LCB。

---

## 8. 来源核验日志

核验日期：2026-12-22 UTC。✅ = 直接读取原文；◐ = 仅搜索摘要/元数据（正文 403 或页面未渲染）；❌ = 与代码/证据冲突。

| 来源 | URL | 标签 | 核验备注 |
|---|---|---|---|
| G-Research Crypto Forecasting 数据页 | https://www.kaggle.com/competitions/g-research-crypto-forecasting/data | ✅ | 15m residualized return target；public LB targets 公开，官方称会有 perfect submissions for fun |
| G-Research 2nd place writeup | https://www.kaggle.com/competitions/g-research-crypto-forecasting/writeups/nathaniel-maddux-2nd-place-solution | ✅ | 6-fold walk-forward grouped CV、40w/40w、gap 1w、LightGBM、不分享特征/代码、目标 ~0.08 correlation plateau |
| G-Research 7th place writeup | https://www.kaggle.com/competitions/g-research-crypto-forecasting/writeups/patrick-yam-7th-place-solution | ✅ | 4 模型不同 sequence length；唯一新特征 time of day |
| G-Research 指标讨论 | https://www.kaggle.com/c/g-research-crypto-forecasting/discussion/286778 | ◐ | 搜索摘要提及 correlation；页面未完整渲染 |
| DRW 1st place writeup | https://www.kaggle.com/competitions/drw-crypto-market-prediction/writeups/drw-solution-1st | ✅ | 6 组 purged group TS split、gap=1（~2 月）、3-layer MLP + XGB、AE 特征、0.124 public / 0.131 private、SGD、0.6MSE+0.4Pearson |
| DRW 16th place writeup | https://www.kaggle.com/competitions/drw-crypto-market-prediction/writeups/private-17-solution | ✅ | 外层 TimeSeriesSplit + 内层 KFold nested CV、LOFO/SHAP/mRMR |
| DRW 竞赛页/数据 | https://www.kaggle.com/competitions/drw-crypto-market-prediction | ◐ | 评估 Pearson correlation（搜索摘要）；780 匿名特征 X1–X780（讨论更新摘要） |
| Kaggle “SMC Stacking” | https://www.kaggle.com/code/nofishno/smc-stacking/log | ✅ | description 标明 “Using data from Spotify Music Classification”；与 Smart Money Concepts 无关 |
| confiooo/do-order-blocks-work | https://github.com/confiooo/do-order-blocks-work | ✅ | 76 altcoins Binance 15m、leakage audit、matched candle、DSR 0.00、扣成本为负 |
| harshatangirala/smc-ict-research | https://github.com/harshatangirala/smc-ict-research | ✅ | 44 concepts × S&P500 daily、0/44 vs matched null、WF OOS −39bp、曾修 187,719 lookahead |
| 其 SSRN 记录 | https://papers.ssrn.com/sol3/papers.cfm?abstract_id=7483658 | ◐ | SSRN 403；搜索摘要确认题名/摘要 |
| AaroNLaU0307/quant-backtest-framework | https://github.com/AaroNLaU0307/quant-backtest-framework | ✅ | 0/210 BH-FDR、WF −0.329R、有效独立品种 3.45、2026-09-27 修 2 lookahead + 1 fill 后结论不变 |
| perpmath Bybit BTCUSDT 15m OB | https://perpmath.com/backtests/order-block-btcusdt/ | ✅ | Bybit 15m 1 年；−42.33% IS / −18.71% OOS；含 taker fee + slippage；保守 stop-first；无 funding |
| Nethukax/crypto-strategy-backtests | https://github.com/Nethukax/crypto-strategy-backtests | ✅ | 15m AMD/SMC，8 新币 PF 0.88 / −27.8R；postmortem 72% wrong direction；无特征可分 |
| TradingEdge Journal FVG ES/NQ | https://tradingedgejournal.com/blog/do-fair-value-gaps-work/ | ✅ | FVG hold 70% vs random band 72%；WF AUC 0.597 vs 0.597 (ES)、0.641 vs 0.646 (NQ) |
| MDPI Forecast 2026 | https://www.mdpi.com/2571-9394/8/3/40 | ✅ | holdout AUC 0.6087；MTF alignment leakage 虚高 ~0.20 AUC；gross +35.97% 但净收益可忽略；AUC≈0.60 不足 |
| arXiv 2607.17555 | https://arxiv.org/abs/2607.17555 | ✅（摘要） | 波动率目标 81–85% 正标签预测时已知；无学习 PR-AUC ~0.80 胜 XGBoost；purged expanding-window CV；3–12 月数据才超 GARCH |
| arXiv 2506.05764 | https://arxiv.org/html/2506.05764v2 | ✅ | Bybit 100ms LOB 单日 2025-01-30；简单模型/预处理可匹配深模型；单日 80/20 split（证据强度有限） |
| SSRN 7430998 SMC G10 FX | https://papers.ssrn.com/sol3/papers.cfm?abstract_id=7430998 | ◐ | SSRN 403；搜索摘要称 6 条规则 walk-forward 后无证据；未读全文 |
| SSRN 7430758 Multiple testing | https://papers.ssrn.com/sol3/papers.cfm?abstract_id=7430758 | ◐ | 搜索摘要：45 组合 0 通过 permutation + DSR（7708 trials）+ 正净；未读全文 |
| SSRN 7148099 FVG | https://papers.ssrn.com/sol3/papers.cfm?abstract_id=7148099 | ◐ | 搜索摘要：FVG 反应存在但不强于随机水平；未读全文 |
| hungpixi/xauusd-smc-signal-engine | https://github.com/hungpixi/xauusd-smc-signal-engine | ✅ + ❌ | README 声称 +0.183R；源码 `smc_features.py` / `walk_forward.py` 有 swing/OB/FVG 未来 bar、全量特征、同 bar Open 入场、无成本 → 结论无效 |
| semsankken HF model card | https://huggingface.co/semsankken/xauusd_smc_trading_classifier | ✅ | 3-class LSTM、80/20 split、accuracy 0.9834→0.9650 示例、class weight 0.1 Hold；无 EV/WF |
| MQL5 article 22526 | https://www.mql5.com/en/articles/22526 | ✅ | 12 特征 XGBoost ONNX；`StratifiedKFold(shuffle=True)` CV；in-sample AUC；回测仅 2 个月；无 OOS EV 细节 |
| MoAbdullahi smc-backtest comparison | https://github.com/MoAbdullahi/smc-backtest/blob/master/ENTRY_MODEL_COMPARISON.md | ✅ | 6–35 笔/组，作者自述不显著；momentum filter in-sample；非 ML |
| López de Prado 10 Reasons (GARP PDF) | https://www.garp.org/hubfs/Whitepapers/a1Z1W0000054x6lUAA.pdf | ✅ | Purging/embargo、CPCV、triple-barrier、meta-labeling、uniqueness weights、DSR |
| 10 Reasons SSRN | https://papers.ssrn.com/sol3/papers.cfm?abstract_id=3104816 | ◐ | 搜索摘要（SSRN 403） |
| Advances in Financial Machine Learning (Wiley) | https://www.wiley.com/en-us/advances-in-financial-machine-learning-p-9781119482086 | ✅（目录页） | Ch.7 Cross-Validation in Finance、7.4 Purged K-Fold CV |
| PBO/CSCV SSRN | https://papers.ssrn.com/sol3/Papers.cfm?abstract_id=2326253 | ◐ | 搜索摘要；CSCV |
| Deflated Sharpe Ratio | https://ssrn.com/abstract=2460551 | ◐ | 搜索摘要；JPM 40(5):94–107 |
| DoubleAdapt (KDD 2023) | https://arxiv.org/abs/2306.09862 | ✅（摘要） | incremental learning + concept drift + meta-learning for stock trend |
| River online ML | https://github.com/online-ml/river | ✅ | learn_one/predict_one、drift detection；README 建议多数场景 batch 足够 |
| ICAIF 2026 drift/retrain | https://dl.acm.org/doi/10.1145/3858063.3858710 | ◐ | ACM 403；搜索摘要：冻结/in-context/重训的边界 |
| Bybit funding history API | https://bybit-exchange.github.io/docs/v5/market/history-fund-rate | ✅ | GET /v5/market/funding/history，200/request，startTime/endTime |
| Bybit history data portal | https://www.bybit.com/derivatives/en/history-data | ✅（页面） | 公开历史数据门户存在；具体 LOB 覆盖需另核 |
| 本仓库基线/分支数据 | `artifacts/baseline_monthly/summary.json`、`all_trades.csv`；`docs/FINAL_REPORT_zh.md`；`artifacts/branches/wu_e2e/REPORT.md`；`artifacts/branches/bing_online_monthly/REPORT.md` | ✅（本地读取） | 基线 OOS 11,418 / WR 39.16% / EV −24.90 / avg win 985.19 / avg loss −674.97；聚类 SE 由 `all_trades.csv` 重算；`wu_e2e`/`bing_online` OOS ~40%/39% |

**未解决/未核验事项（诚实声明）**
- SSRN 三篇（7430998、7430758、7148099）与 ACM ICAIF 2026 正文未能读取（403），只引用搜索摘要，不能声称核验了其全部表格/数据。
- G-Research 精确官方 metric 文本与最终 leaderboard 分数未完整抓取（页面 JS 渲染）；已引用可读取的 writeup 与数据页。
- Kaggle 上搜索无法穷尽所有私有/已删除 notebook；“不存在可核验方案”指本次检索范围内未发现，不代表绝对不存在。
- 外部 SMC+ML 声明（XAUUSD/HF/MQL5）均为非 Bybit 15m 或方法有缺陷，不能外推到本仓库。
- 本文件中的算力时间是估算（未实际运行 ML 管线）；基线 146s/5 核来自 README。
