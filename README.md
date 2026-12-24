# SMC_v5_for_BYBIT

Bybit USDT-margined linear perpetual **SMC v5** strategy: causal research lab, weighted-window walk-forward results, NautilusTrader live deployment (TP2 market order, USDT risk sizing), dashboard and VPS operations. Universe: BTCUSDT, ETHUSDT, BNBUSDT.

> Risk warning: crypto perpetuals are high risk. The research reports in this repo are **NO-GO** for live capital on the tested protocols (net EV confidence lower bound negative). The live service starts in observation mode if account balance is zero and must not be funded before a passing forward/demo validation. Not investment advice.

## Repository layout

| Path | Purpose |
|---|---|
| `bybit_lab/` | Causal research lab: 15m Bybit data loader, features, SMC state machine, simulator, Nautilus backtest engine, walk-forward / slice / Monte Carlo scripts, audit utilities |
| `bybit_lab/branches/rework_slices/` | Two-slice 1m/2m/1y recency-weighted SMC+ML gate experiment (causal window truncation, purge, leakage diagnostics) |
| `live/` | NautilusTrader Bybit live strategy: TP2 market order, USDT-equity risk sizing (base-asset quantity, no contract-count sizing), TP1 30% limit, SL stop-market, TP1 fallback |
| `dashboard/` | Read-only dashboard UI and snapshot API for `/smc/` |
| `deploy/` | VPS installation, systemd units, nginx config, 12h watchdog/health monitor |
| `docs/` | Final conclusions, rework reports, slice reports, quant stack notes |
| `ml/` | **E2E v1 research stack**: funded-window protocol, causal feature panel, per-direction triple-barrier labels, neural direct-signal policy (MLP/TCN/Transformer), frozen-gate evaluation, scaling-law sweep, immutable model registry, demo-only inference adapter. See `ml/README.md`, `docs/E2E_ARCHITECTURE.md` |
| `scripts/e2e_cycle.py` | Deterministic E2E cycle runner: train -> evaluate -> gates -> register candidates -> demo-only decisions |
| `scripts/kaggle_dataset.py`, `scripts/kaggle_kernel.py`, `kaggle/` | Private Kaggle dataset/kernel packaging (baked lake + code, no internet, no secrets) |


## Research status (summary)

- Fees: Bybit maker 2.0 bps / taker 5.5 bps per leg; slippage sensitivity 0/2/5 bps.
- Two 50/50 IS/OOS slices (UTC, 2026-10-20..11-20 and 2026-11-20..12-20) with training windows 2026-11-20..12-20 (weight 1.0), 2026-09-20..11-20 (0.5), 2025-09-20..2026-09-20 (0.1):
  - S1 OOS: 46 trades, WR 26.09%, net −14,161.49 USDT, EV −307.86, 95% LCB −555.66 → FAIL.
  - S2 OOS: 57 trades, WR 47.37%, net +13,226.94 USDT, EV +232.05, 95% LCB −83.50 → FAIL.
- TP2 market-order ablation: converting TP2 from maker limit to taker market is fee-negative (win-rate-neutral) in the simulator; live implementation does it because the user requested fast TP2 execution. See `docs/reports/rework/` and `docs/FINAL_REWORK_zh.md`.
- Long-horizon natural-year WF + compounding + Monte Carlo: 0/5 year gates, Monte Carlo P(net≤0) ≥ 99.75%; see `docs/FINAL_REWORK_zh.md`.

## E2E v1 (this branch)

The `e2e-v1` line adds a deterministic, LLM-free end-to-end research loop on
top of the frozen clean-v1 machinery.  The policy plugs into the frozen SMC
execution state machine through the existing `signal_fn` contract, so sizing,
limit entry (t+1..t+3), SL/TP1/TP2, policy-A fallback, cooldown and the
portfolio cap are unchanged.

- Protocol: `e2e_funded_windows_v1` — all training/evaluation is scoped to the
  funding-covered span (funding starts 2025-09-10), with 4-bar purge/embargo
  and label maturity enforced.
- Labels: per-bar, per-direction triple-barrier net R including funding, with
  TP2 as a market exit to match the live path and no holding-time timeout
  (mirrors `SMCBacktester`).
- Selection: the abstention threshold is chosen on the causal validation tail
  that ends at the fold cutoff, never on the evaluated segment.
- Gates: `ml/gates.py` is asserted identical to `stage_training._gates`.
- Result of the first smoke run (small TCN, 40 steps, 2026-12-24 lake):
  1,820 OOS trades, net EV −32.76 USDT, gates REJECT.  **No alpha, no
  promotion**: the registry keeps candidates, the active pointer stays null.

## Quick start (research)

```bash
cd bybit_lab
python3 -m pytest -q tests/test_purge.py tests/test_foundation.py
python3 branches/rework_slices/runner.py --out /tmp/slices
python3 branches/rework_slices_audit/audit.py --phase precheck
```

## Live deployment (VPS)

See `docs/DEPLOYMENT_zh.md`. Target dashboard: `http://168.93.224.251/smc/`.

- Strategy: `live/bybit_smc_v5_live.py`
- Account: Bybit **Demo Trading** (5000 USDT); REST `https://api-demo.bybit.com`, private WS `wss://stream-demo.bybit.com/v5/private`, public market data `wss://stream.bybit.com/v5/public/linear`.
- Parameters: frozen v5 geometry from `bybit_lab/smc/params.py` (u_max=0.30, c_max=0.30, min_score 60/60/60, TP1 1.5R 30%, TP2 2.0R 70% market, SL 1.5×ATR/0.5%, risk 1% free equity, 3-loss 48-bar cooldown, max 3 concurrent, aggregate open risk 3%, entry limit 0.20×ATR valid 3 bars).
- Sizing: USDT free-equity risk budget → base-asset quantity aligned to Bybit `qtyStep` / `minOrderQty` / `minNotionalValue`; never integer contract count.
- TP2: market reduce-only order (taker) once TP2 is touched; not a resting limit order.

## Secrets

No API keys, passwords, tokens, or `.env` files are stored in this repository. VPS secrets live only on the VPS with `chmod 600`.
