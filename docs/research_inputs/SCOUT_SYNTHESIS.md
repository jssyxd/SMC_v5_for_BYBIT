# Clean-v1 scout synthesis (2026-12-24)

Four read-only scouts audited the clean-v1 baseline (`fb70996`) in this workspace
plus the VPS, the legacy daily runtime and the external resources. Facts below are
verified in the repo / host / VPS unless marked [INFERENCE].

## 1. What the baseline is

- Bybit USDT-linear perpetuals, **3 symbols: BTCUSDT, ETHUSDT, BNBUSDT**, 15m bars.
  SOL exists in the lake but is outside `specs.SYMBOLS` / constitution §A.4.
- SMC v5 signal: EMA20/50/96, ATR14/50, vol SMA20, CLV, ATR ratio, pullback; 100-pt
  score; Dirichlet gate (`u<=0.30`, `C<0.30`, `max(b)>=0.50`, min_score 60 each).
- Execution geometry frozen in `bybit_lab/smc/params.py`: limit entry at
  `close -/+ 0.20*ATR14` valid `t+1..t+3`; `R=max(1.5*ATR14,0.5%)`; TP1 1.5R 30%,
  TP2 2.0R 70%; policy-A TP1 fallback; max 3 concurrent; 1% risk; 3x leverage;
  3-loss/48-bar cooldown; maker 2.0 bps / taker 5.5 bps per side; slippage 2 bps
  primary (0/2/5 sensitivity).
- Research candidate v27 = SMC pool + 22 features (15 scale-free + 7 cross-sectional
  ranks) + LightGBM triple-barrier net-R meta-label (96-bar timeout), fitted per fold,
  variant/threshold selected on 30-day validation tail, one-SE parsimony.
- Simulator: `bybit_lab/smc/simulator.py` `SMCBacktester.run(start_ms,end_ms,
  signal_fn=...)`; rounds/legs output; conservative SL-first intrabar; funding NOT in
  simulator, applied in `autoresearch/bench_recent.py` `augment_rounds`.
- Live: `live/bybit_smc_v5_live.py` (NautilusTrader 1.221, Bybit Demo, TP2 market,
  SL market, TP1 limit, TP1 fallback; state in `runtime_state.json`; on VPS running on
  demo account equity ~5043 USDT). `live/smc_core.py` holds `decide_signal/calc_sizing`.

## 2. Data / windows / gates (contract to preserve)

- Lake (local `W:/database/03_governed_lake/v2_parquet_lake/crypto/bybit_perpetuals`):
  15m rows=175,493/symbol, 2021-12-21..2026-12-23, 0 gaps/dups; also 30m/1h/4h.
  Funding `funding_rate_bybit`: 1,410 rows/symbol, 2025-09-10..2026-12-23, 8h, 0 gaps.
- VPS `/opt/smc-v5-data`: same + 1m (~690k rows, 2025-09-01..), mark/premium 15m
  (2025-09-19..), crypto_hft 1.16GB (48h trades/orderbook/mark/OI/liquidations).
- **Funding covers only ~470 days** -> W_2y/W_25y have no funding; W_1y partially.
  `realism.verify_funding_coverage` flags incomplete rounds -> `funding_costs_valid`
  false in current gated runs (306/3416 rounds). This is a real blocker to any PASS.
- `autoresearch/windows.py`: anchored D Asia/Shanghai; T_close <= D 10:30 local.
  W_25y [-1882,-1217) 0.02; W_2y [-1217,-487) 0.05; W_1y [-487,-122) 0.10;
  W_m2 [-122,-62) 0.50; W_m1 [-62,-32) 1.00; VALIDATION [-32,-3) weight 0;
  HOLDOUT [-2,T] weight 0. Each weighted window splits 50/50 at midpoint; purge/embargo
  4 bars (1h) on boundaries; labels mature only if outcome_close_ms <= cutoff-4bars.
- Gates (`stage_training._gates`): min 40 OOS trades, block5d bootstrap EV LCB > 0,
  PF > 1.2, maxDD <= 20%, sharpe > 0, all stage OOS EV > 0, >=6 month clusters,
  month-cluster LCB > 0, funding_costs_valid. Win rate diagnostic only.
- Current clean-v1 result (`autoresearch/stage_artifacts/summary.json`): OOS 3416
  trades, EV -8.36 USDT, PF 0.932, maxDD 35.5%, gate FAIL; holdout 22 trades EV -1.86;
  elapsed 950s on the workstation. Sealed 12m on VPS: EV -0.69, PF 0.852. **NO-GO.**

## 3. Legacy automation (to replace, not extend)

- `W:/tmpSMC_BYBIT_GROK_AUTOresearch/daily_cycle` is deployed at `/opt/smc-auto`
  with systemd timer `smc-auto-daily.timer` (10:30 Asia/Shanghai), state
  `/var/lib/smc-auto`. It runs an LLM (`omp`) daily cycle: data refresh -> partition
  research/evaluation views (D-3 / D 10:30) -> agent edits only `port_strategy.py` ->
  deterministic gatekeeper -> registry (empty, no champion). Last run 2026-12-24:
  NO_CHANGE, agent 614s, H01 rejected (EV -10.12, funding INVALID_COSTS).
- Keep: state machine idea, SQLite ledger, research/evaluation data views, fail-closed
  gatekeeper, immutable registry + atomic active pointer, metrics recompute, systemd.
- Replace: LLM agent invocation / line-diff integrity allowlist with deterministic
  training + evaluation; allowlist-parameter search with model training/registry.
- VPS: 1 vCPU, ~967MB RAM (2GB swap), **874MB free disk** (91% used), no GPU,
  no kaggle CLI. Existing `smc-v5-live.service` (demo) and snapshot server must stay.

## 4. Resources / cloud

- **Kaggle**: only token in `旧版/kaggle_env.md` works; it must be exported as
  `KAGGLE_API_TOKEN` (owner `opclown1`). `~/.kaggle/kaggle.json` + `access_token`
  (jssyxd) are dead. CLI 2.2.4; `kernels push` doubles as update; GPU 30h/week quota
  unused. Existing dataset `opclown1/smc-bybit-perps-lake-e2e-20261222` (41.9MB, 4
  symbols 15m/30m/1h/4h + code) and kernel `opclown1/smc-e2e-kaggle-rework` (CPU 41s).
- Hugging Face tokens both 401 (dead). GitHub token valid (jssyxd). Bybit Demo key
  valid on api-demo.bybit.com (read-write; never mainnet). VPS `smc-vps-key` valid.
- BYBIT / Kaggle / HF / GitHub / VPS all reachable without proxy.
- Recommended path: Kaggle dataset/version with baked parquet + code (no internet in
  kernel) -> CPU kernel for LightGBM/small E2E; GPU kernel for heavier neural training;
  download outputs with `kaggle kernels output`; push small artifacts to VPS via
  `vibeshell sftp` (VPS disk is tight).

## 5. User's selected plan (ChatGPT, condensed)

Goal: evolve clean-v1 from fixed SMC rules + LLM autoresearch into a deterministic,
low-resource, LLM-free **End-to-End + Model-Based RL + Scaling Law** research and demo
system that reuses NautilusTrader/Bybit Demo, the governed Bybit data, the risk engine,
the window/holdout contract and the model registry.

Architecture:
- **Evolution plane**: data refresh/validation -> dataset manifest -> training (Kaggle)
  -> deterministic walk-forward evaluation -> champion/challenger gate -> model
  registry. No LLM in the daily loop; optional low-frequency review only.
- **Execution plane**: lightweight VPS inference (model loaded once), action adapter,
  independent Risk Engine, existing Nautilus/Bybit Demo order state machine, kill
  switch. Model artifacts enter only through a signed/hashed manifest; fail-closed;
  Demo-only; no auto-live.
- **Models**: baseline B0 frozen SMC v5; B1 LightGBM meta-label; B2 E2E policy
  (TCN/Transformer, direct action/position from market+account state); B3+
  DreamerV3/RSSM world model + actor-critic. First version keeps v5 SL/TP geometry,
  later learns exits. Reward = net equity change - costs - drawdown/turnover penalties.
- **Scaling Law**: experiments across model size (params), data size (continuous
  chronological fractions), compute (updates/steps), market subset (BTC / BTC+ETH /
  BTC+ETH+BNB); >=3 seeds; record params, data, steps, GPU hours, validation/world-model
  loss, OOS Sharpe, net PnL, max DD, turnover, cost, trades; fit power law for loss;
  plot empirical performance curves.
- **Hard rules**: no lookahead/random time split; purge/embargo; one final holdout
  evaluation per frozen candidate; fees+slippage+funding in every backtest; no win
  rate as gate; every run stores config, git SHA, dataset hash, seed, weights.
