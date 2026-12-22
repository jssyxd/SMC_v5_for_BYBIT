# Core Gates: Purge Utilities & Label Maturity Probes

Worktree: `/home/da/桌面/iflow/SMC_Bybit/bybit_lab/.herd-dispatch/worktrees/core-gates`

## Files

- `smc/purge.py` (new): pure purge/boundary helpers.
- `smc/causality.py` (extended, backward compatible): label maturity probe, future mutilation test, leaky-ingester selftest, optional purge-boundary check in `check_trade_causality`.
- `tests/test_purge.py` (new): 12 fast synthetic/real-slice tests.

## APIs and formulas

### `smc.purge`

- `eligible_indices(close_ms, t_ms, horizon) -> np.ndarray`
  - Requires non-decreasing `close_ms`.
  - Returns sorted `j` with `close_ms[j + horizon] <= t_ms`, clamped to `0 .. n - horizon - 1`.
  - Implementation: `k = searchsorted(close_ms, t_ms, side="right") - 1`; `last = min(k - H, n - H - 1)`; `np.arange(0, last + 1)`; empty if `n <= H` or `last < 0`.
  - Boundary equality (`close_ms[j+H] == t_ms`) is eligible.
- `purge_bars(horizon, bar_ms=900000, slow_memory_bars=0) -> int`
  - `purge_bars = max(horizon, slow_memory_bars)`.
- `purge_mask(close_ms, train_end_ms, test_start_ms, horizon, bar_ms=900000, slow_memory_bars=0) -> dict`
  - Returns `{mask, purge_bars, boundary_ms=train_end_ms, violations, ok}`.
  - For `j = 0 .. n - horizon - 1` (mask length `max(0, n - horizon)`):
    - matured: `close_ms[j + horizon] <= train_end_ms`;
    - purge margin: `close_ms[j + horizon] <= test_start_ms - bar_ms * purge_bars`.
  - Explicit violations: `overlap: test_start_ms < train_end_ms`; `insufficient_embargo: gap_ms = test_start_ms - train_end_ms < bar_ms * purge_bars`.
  - Purging for SMC parameter selection trims trades whose signal/entry/exit falls within the purge window around the IS/OOS boundary.
- `boundary_trim_trades(trades, start_ms, end_ms, side, purge_bars, bar_ms=900000) -> (kept, dropped)`
  - Deterministic, preserves input order.
  - `side` in `is_end|is|train_end`: keep `entry_ts_ms >= start_ms` and `exit_ts_ms <= end_ms - purge_bars*bar_ms`.
  - `side` in `oos_start|oos|test_start`: keep `start_ms + purge_bars*bar_ms <= entry_ts_ms <= end_ms`.
  - Unknown `side` raises `ValueError`; accepts dicts or objects with `entry_ts_ms`/`exit_ts_ms`.

### `smc.causality` extensions

- `label_maturity_probe(records) -> {n, failures, n_failures, max_lead_ms, max_lead_bars, pass}`
  - Accepts dicts or objects with `decision_ts_ms` (t) and `outcome_close_ms`.
  - `max_lead_ms = max(outcome_close_ms - decision_ts_ms)`; fails iff any lead `> 0`.
  - Per-record `bar_ms` optional (default `specs.BAR_MS`) for `max_lead_bars`.
- `feature_future_mutilation_test(feature_fn, df, probes, feature_cols=None, factor=3.7) -> {probes, failures, n_failures, pass}`
  - Mutates OHLCV rows after each probe by `factor`; compares numeric feature rows `<= probe`.
- `maturity_mutation_selftest() -> {leaky, correct, leaky_detected, correct_passes, pass}`
  - Leaky ingester (known off-by-H bug): inclusive bound `j <= searchsorted(close_ms, t, "right") - H`; produces one record with `outcome_close_ms = t + bar_ms` (lead 1 bar) -> probe fails (`failures = 1`, `max_lead_bars = 1.0`).
  - Correct ingester via `eligible_indices` -> `failures = 0`, `max_lead <= 0`.
- `check_trade_causality(rounds, params_by_block=None, split=None, boundary_ms=None, purge_bars=0, bar_ms=900000)`
  - Existing callers unchanged (output keys unchanged when boundary args omitted).
  - With `split`/`boundary_ms`: flags IS exits `> boundary - purge` (`is_purge_boundary`) and OOS entries `< boundary + purge` (`oos_purge_boundary`); adds `purge_boundary` metadata.

## Test results

Command (from worktree root):

```bash
python3 -m pytest -q tests/test_purge.py tests/test_foundation.py::test_feature_causality tests/test_foundation.py::test_rolling_blocks_protocol
```

Result: `14 passed in 16.87s` (12 in `tests/test_purge.py` + `test_feature_causality` + `test_rolling_blocks_protocol`).

Coverage in `tests/test_purge.py`:
- `eligible_indices` vs brute force over horizons/times, equality and ±1 ms neighbors.
- `purge_mask` admits only matured samples, rejects overlap and short embargo, checks slow-memory longer than horizon.
- `label_maturity_probe` clean/leaked/dict/object/empty; known off-by-H leaky formula caught; `maturity_mutation_selftest` passes leaky/fail + correct/pass.
- `feature_future_mutilation_test` passes on `smc.data.compute_raw_features` for first 400 BTCUSDT 15m bars at probes 100/250, and catches a synthetic future-close leak.
- `boundary_trim_trades` IS-end and OOS-start trimming, order/determinism, invalid side.
- `check_trade_causality` backward compatibility + purge metadata.

## Notes / environment

- `.cache` is not symlinked into the worktree; `smc.specs.CACHE_DIR` already resolves to the shared main checkout `.cache` via `LAB_SHARED_ROOT`, and data loads from the governed lake.
- No edits to `branches/` or `simulator` files.
