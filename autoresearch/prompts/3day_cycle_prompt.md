# Copy-paste prompt — scheduled 3-day cycle

Run the every-3-days Bybit SMC autoresearch cycle on branch `autoresearch` (never modify `main`).

1. Refresh Bybit V5 linear perpetual 15m klines for `BTCUSDT, ETHUSDT, SOLUSDT, BNBUSDT` using `scripts/refresh_bybit_data.py`. Validate timestamp monotonicity, dedupe, OHLC envelope, positive prices, non-negative volume, 15m grid alignment; discard the still-forming bar.
2. Rebuild the causal feature cache and run `bash autoresearch.sh` with `BYBIT_LAB_ROOT` pointing to this repo's `bybit_lab/`. Baseline first, then at most 5 pre-registered hypotheses on validation only.
3. Enforce rolling walk-forward with purge/embargo (4 bars minimum at each boundary), recency weights, and frozen OOS evaluation on the two required recent slices. Never select parameters on OOS or final holdout.
4. Report: per-slice IS/OOS net EV, PnL, PF, Sharpe/Calmar, max DD, win rate (diagnostic only), 5-day-block and month-cluster bootstrap 95% LCB, slippage/funding sensitivity, ablation, multiple-testing control, Credal-style audit, gate pass/fail, and one next step.
5. Emit `METRIC name=value` summary and update `autoresearch/bench_artifacts/` in the working tree only. Do not auto-promote or deploy.

Respond with the latest artifacts' path, `gate_pass`, key OOS metrics, risks, and whether the candidate should stay in research-only mode.
