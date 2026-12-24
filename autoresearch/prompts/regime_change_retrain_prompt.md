# Copy-paste prompt — market regime change / re-research / re-train

Market regime-change checklist for Bybit SMC v5 (`autoresearch` branch; do not touch `main` or live keys).

Trigger (any): rolling 30/60-round net EV < 0 for 10 trading days; PF < 1.0 for 20 rounds; drawdown breach; validation LCB < 0; BTC 20d realized-vol z-score > 2; cross-asset correlation break; funding/basis extreme; exchange fee/instrument change; scheduled 2-month retrain.

Steps:
1. **Freeze / attribute**: stop new entries if live; export last 30–90 days fills/orders/state; separate strategy decay from data gaps, exchange rule changes, funding/slippage, or deployment regressions.
2. **Refresh & audit data**: Bybit-only OHLCV (BTC/ETH/BNB) to latest, plus funding; run data invariants and rebuild cache. No other exchange data.
3. **Redefine windows**: pack contract (`windows.py`) — weighted windows end at D-32 (W_m1 1.00, W_m2 0.50, W_1y 0.10, W_2y 0.05, W_25y 0.02); validation [D-32, D-3) is selection-only; final holdout is the last two local days [D-2, T]; purge + embargo by label horizon and hold time.
4. **Re-train**: one hypothesis at a time; small LightGBM/linear/quantile model; scale-free features; uniqueness + recency weights; calibration on validation; log every candidate, params hash and data snapshot.
5. **Backtest & gates**: per-slice IS/OOS net EV, PnL, PF, Sharpe/Calmar, max DD, win rate (diagnostic), ablation, Monte Carlo (block/month-cluster bootstrap + compounding), costs/funding/slippage sensitivity, multiple-testing control, Credal-style audit. Gate: OOS net EV 95% LCB > 0, PF > 1.2, DD cap, min trades, rolling 3m stability.
6. **Production parity**: NautilusTrader 1m/tick multi-window parity, order-ID/fill-time reconciliation, 0/2/5 bps slippage and partial-fill sensitivity.
7. **Forward validation**: demo/shadow ≥4–8 weeks and ≥100 trades; then canary with halt/rollback. Retrain at least every 2 months.
8. **Rollback**: revert to last gate-passing version; never loosen gates or filter trades after the fact to manufacture a pass.

Output: incident/regime diagnosis, candidate version, full OOS table, audit verdict with residual overfitting risk, promotion recommendation, and rollback command/plan.
