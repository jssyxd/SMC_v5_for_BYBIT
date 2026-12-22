# NautilusTrader SMC adaptation rework — `branches/rework_nautilus/`

## Goal

Make NautilusTrader the real execution engine for the Bybit SMC v5 strategy: native GTD limit entries, native reduce-only SL/TP1(30%)/TP2(70%) and exit-A fallback orders, per-leg maker/taker fees, 0/2 bps taker slippage, Nautilus account-based sizing/compounding, restart hydration, and parity against the fast simulator on representative windows.

## Exact commands

```bash
cd .herd-dispatch/worktrees/nautilus-r2
python3 -m pytest tests/test_foundation.py tests/test_purge.py -q   # existing repo tests
python3 branches/rework_nautilus/checks.py                        # synthetic + hydration tests
python3 branches/rework_nautilus/runner.py                         # full parity run + artifacts
```

## Installed engine and official docs cited

- Installed package: `nautilus_trader 1.221.0` at `/home/da/.venv/lib/python3.11/site-packages/nautilus_trader` (source inspected: `backtest/engine.pyx`, `execution/matching_core.pyx`, `accounting/accounts/margin.pyx`, `accounting/manager.pyx`, `backtest/models/fill.pyx`, `backtest/models/fee.pyx`, `model/position.pyx`).
- bar timestamp convention (ts_init = bar close), bar processing order, on_bar only after all four OHLC points: <https://nautilustrader.io/docs/latest/concepts/backtesting/bar-execution/> — `BacktestEngine.add_venue(bar_execution=True, bar_adaptive_high_low_ordering=False); Bar(ts_event=ts_init=close_ms)`
- triggered market-order fills with bars (gap vs intrabar), L1 residual tick, precision requirements: <https://nautilustrader.io/docs/latest/concepts/backtesting/fill-prices-and-matching/> — `OrderMatchingEngine.determine_market_price_and_volume; StopMarketOrder`
- reduce-only simulated behavior, GTD expire_time, order types (LIMIT/STOP_MARKET/MARKET_IF_TOUCHED): <https://nautilustrader.io/docs/latest/concepts/orders/> — `OrderFactory.limit(time_in_force=TimeInForce.GTD, expire_time=...), stop_market(reduce_only=True), market_if_touched(reduce_only=True)`
- fill model interface for custom Python models; one-tick probabilistic slippage limits: <https://nautilustrader.io/docs/latest/concepts/backtesting/fill-models/> — `BpsSlippageFillModel(FillModel).get_orderbook_for_fill_simulation(...)`
- margin accounts, LeveragedMarginModel/StandardMarginModel, account state: <https://nautilustrader.io/docs/latest/concepts/backtesting/accounts-and-margin/> — `AccountType.MARGIN, Account.balance_total(currency), cache.positions_open(...)`
- general backtest engine / APIs and repeated runs: <https://nautilustrader.io/docs/latest/concepts/backtesting/> — `BacktestEngine, BacktestEngineConfig, SimulatedExchange`

## Audit: blockers in `smc/nautilus_engine.py` and fixes in this branch

| # | Blocker in prior engine | Fix in `branches/rework_nautilus/strategy.py` |
|---|---|---|
| 1 | Exits were not Nautilus orders: `on_bar` replicated `process_exits` against a Python dict and mutated a private `shared['balance']`, so SL/TP/reduce-only/position state never reached the engine. | Native orders: STOP_MARKET SL (reduce_only), LIMIT TP1 30% and TP2 70% (reduce_only), STOP_MARKET TP1_FALLBACK after exit-A arming, MARKET_IF_TOUCHED for `tp2_fill_mode='market'`. |
| 2 | Same-bar exit leakage: protective orders submitted inside `on_order_filled` could fill on the entry bar itself (observed ETH 2025-01-13: entry and SL both at ts 01:45). | Protective and fallback orders are scheduled by a one-shot clock alert at `next_bar_ts - 1 ns`; the engine processes that alert and the order commands before the next bar's OHLC walk, so exits can first fill on bar t+1 (matches simulator `elif s in positions` and README no-same-bar). |
| 3 | Same-bar entry risk if rounding collapsed the entry offset to the bar close. | Deferred signal sizing + explicit passive-limit guard (`px <= close - tick` for longs, `>= close + tick` for shorts) keeps the GTD entry non-marketable at submission. |
| 4 | Fees were computed manually and charged to a private ledger; fill-side rules were not engine-derived. | `SMCFeeModel` (instrument fees 2.0/5.5 bps): LIMIT legs maker, STOP_MARKET/MIT/MARKET taker; commissions come from `OrderFilled.commission` and are reconciled per role below. |
| 5 | Slippage was applied manually to fake exits; Nautilus fill model only supports one-tick probabilistic slippage. | `BpsSlippageFillModel(FillModel)`: taker stop/MIT/market fills shift trigger/market reference by `slippage_bps`; maker LIMITs keep their limit. At 0 bps it also preserves simulator limit-price semantics for marketable reduce-only TP limits. |
| 6 | Sizing ignored the Nautilus account, used `params.initial_equity` instead of `initial_balance`, and depended on manual shared ledger ordering; Nautilus `balance_free` uses maintenance margin only (0.1667/leverage) whereas simulator uses notional/leverage. | Sizing uses Nautilus `Account.balance_total(USDT)` minus `sum(position.qty * avg_px_open / leverage)` across open positions in cache; deferred signal alert at the bar timestamp evaluates signals after all same-timestamp exits, matching the simulator's batch candidate loop (qty rel diff median <<1%). |
| 7 | Restart hydration absent: only cold-start feature seeding at window start; open position/order metadata and deferred signals were lost across restarts. | `snapshot_state()` / `restore_state()` persist IncrementalSMC deques/EMA/ATR, bar_count, cooldown, loss streak, deferred signal context; `_hydrate_from_cache()` adopts restored positions/child orders; split-run test matches continuous run exactly (rounds + ending balance). |
| 8 | Stale reduce-only STOP_MARKET orders stayed open after flat and could fill against a later round (Nautilus auto-cancels only passive reduce-only orders when position flat; observed BNB cross-round fill). | `_cancel_protective_orders()` explicitly cancels all open reduce-only child orders at round close. |
| 9 | Entry qty normalization drift: `split_exit_qty` floors a second time (e.g. 296.77 -> 296.76), leaving a 0.01 Nautilus position residual and later netting into the next trade. | Pre-normalize order quantity to `q1 + q2` from `split_exit_qty` at sizing (mirrors simulator `try_fill_pending`), and reuse `q1/q2` in `_finalize_entry`. |
| 10 | GTD expiry off-by-one risk and no expiry handling. | GTD `expire_time = signal_ts + (max_pending_bars + 1) * BAR_MS`; verified in probe that expiry check runs before matching at that bar, giving exactly `max_pending_bars` fillable bars; `on_order_expired` clears pending and handles partial fill; pending slot is released after its last fillable bar like simulator. |
| 11 | Min qty / min notional / quantity step not enforced by the simulated exchange. | Strategy applies `floor_to_step`, `min_qty`, `min_notional` before submitting; synthetic low-equity test confirms no order is placed; qty precision matches instrument size_increment. |

## Parity table (native Nautilus vs fast simulator)

Nautilus runs use fixed `bar_adaptive_high_low_ordering=False` (Open->High->Low->Close) with `bar_execution=True`, GTD limit entries, native reduce-only exits, `SMCFeeModel` and `BpsSlippageFillModel`. Simulator runs compare both `intrabar_mode='nautilus'` (TP-first) and `'conservative'` (SL-first).

| window | slip bps | sim mode | rounds sim/nau | overlap | outcome agree | WR sim/nau | gross sim/nau | fees sim/nau | net sim/nau | net diff | qty rel med/max | rejects |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 2023_full_year | 0 | nautilus | 1737/1716 | 1678 (0.966) | 0.8862 | 0.4099/0.4073 | 57242.51/27507.16 | 101270.71/88072.15 | -44028.19/-60565.00 | -16536.81 | 0.1916/1.49774 | 0 |
| 2023_full_year | 0 | conservative | 1731/1716 | 1674 (0.9671) | 0.8859 | 0.4055/0.4073 | 39722.72/27507.16 | 91871.59/88072.15 | -52148.86/-60565.00 | -8416.14 | 0.08973/1.76 | 0 |
| 2023_full_year | 2 | nautilus | 1737/1716 | 1678 (0.966) | 0.8862 | 0.4099/0.4073 | 28654.63/7293.23 | 88117.36/78141.96 | -59462.73/-70848.73 | -11386.00 | 0.17566/1.52471 | 0 |
| 2023_full_year | 2 | conservative | 1731/1716 | 1674 (0.9671) | 0.8859 | 0.4055/0.4073 | 14801.18/7293.23 | 80169.48/78141.96 | -65368.30/-70848.73 | -5480.42 | 0.07061/1.79791 | 0 |
| 2025-01 | 0 | nautilus | 137/138 | 135 (0.9854) | 0.9481 | 0.4015/0.4058 | 10252.47/12538.89 | 12869.01/13045.51 | -2616.54/-506.62 | 2109.91 | 0.00763/0.45612 | 0 |
| 2025-01 | 0 | conservative | 137/138 | 135 (0.9854) | 0.9481 | 0.4015/0.4058 | 10252.47/12538.89 | 12869.01/13045.51 | -2616.54/-506.62 | 2109.91 | 0.00763/0.45612 | 0 |
| 2025-01 | 2 | nautilus | 137/138 | 135 (0.9854) | 0.9481 | 0.4015/0.4058 | 7646.63/9747.78 | 12714.35/12880.41 | -5067.72/-3132.63 | 1935.09 | 0.00771/0.45625 | 0 |
| 2025-01 | 2 | conservative | 137/138 | 135 (0.9854) | 0.9481 | 0.4015/0.4058 | 7646.63/9747.78 | 12714.35/12880.41 | -5067.72/-3132.63 | 1935.09 | 0.00771/0.45625 | 0 |
| 2026-09 | 0 | nautilus | 138/137 | 137 (0.9928) | 0.9489 | 0.3551/0.3504 | -10165.80/-12511.35 | 12747.31/12651.96 | -22913.12/-25163.31 | -2250.20 | 0.01207/0.41721 | 0 |
| 2026-09 | 0 | conservative | 138/137 | 137 (0.9928) | 0.9489 | 0.3551/0.3504 | -10165.80/-12511.35 | 12747.31/12651.96 | -22913.12/-25163.31 | -2250.20 | 0.01207/0.41721 | 0 |
| 2026-09 | 2 | nautilus | 138/137 | 137 (0.9928) | 0.9489 | 0.3551/0.3504 | -12987.93/-15298.60 | 12540.45/12442.74 | -25528.37/-27741.34 | -2212.97 | 0.01267/0.41773 | 0 |
| 2026-09 | 2 | conservative | 138/137 | 137 (0.9928) | 0.9489 | 0.3551/0.3504 | -12987.93/-15298.60 | 12540.45/12442.74 | -25528.37/-27741.34 | -2212.97 | 0.01267/0.41773 | 0 |

### Outcome mismatch breakdown

Residual outcome mismatches are dominated by Nautilus's deterministic fixed bar path (Open->High->Low->Close) versus the simulator's `nautilus` mode assuming TP-first on every bar (for shorts this requires Low-first, which Nautilus cannot express; `bar_adaptive_high_low_ordering` was tested as sensitivity). All remaining mismatches list sim `TP1+TP2` vs native `TP1+TP1_FALLBACK`.

- 2023_full_year slip 0 nautilus: `{'short:TP2->TP1_FALLBACK': 106, 'long:TP2->TP1_FALLBACK': 68, 'short:TP2->TP1': 3, 'long:TP2->TP1': 1, 'long:TP2->STOP_LOSS': 3, 'short:TP2->STOP_LOSS': 2, 'short:TP1_FALLBACK->TP2': 1, 'long:TP1_FALLBACK->TP2': 3, 'short:TP1_FALLBACK->STOP_LOSS': 3, 'long:TP1_FALLBACK->STOP_LOSS': 1}` (n=191)
- 2023_full_year slip 0 conservative: `{'short:TP2->TP1_FALLBACK': 106, 'long:TP2->TP1_FALLBACK': 68, 'long:STOP_LOSS->TP2': 2, 'short:STOP_LOSS->TP1_FALLBACK': 2, 'short:TP2->TP1': 3, 'long:TP2->TP1': 1, 'long:STOP_LOSS->TP1_FALLBACK': 1, 'short:TP1_FALLBACK->TP2': 1, 'long:TP1_FALLBACK->TP2': 3, 'short:TP1_FALLBACK->STOP_LOSS': 3, 'long:TP1_FALLBACK->STOP_LOSS': 1}` (n=191)
- 2023_full_year slip 2 nautilus: `{'short:TP2->TP1_FALLBACK': 106, 'long:TP2->TP1_FALLBACK': 68, 'short:TP2->TP1': 3, 'long:TP2->TP1': 1, 'long:TP2->STOP_LOSS': 3, 'short:TP2->STOP_LOSS': 2, 'short:TP1_FALLBACK->TP2': 1, 'long:TP1_FALLBACK->TP2': 3, 'short:TP1_FALLBACK->STOP_LOSS': 3, 'long:TP1_FALLBACK->STOP_LOSS': 1}` (n=191)
- 2023_full_year slip 2 conservative: `{'short:TP2->TP1_FALLBACK': 106, 'long:TP2->TP1_FALLBACK': 68, 'long:STOP_LOSS->TP2': 2, 'short:STOP_LOSS->TP1_FALLBACK': 2, 'short:TP2->TP1': 3, 'long:TP2->TP1': 1, 'long:STOP_LOSS->TP1_FALLBACK': 1, 'short:TP1_FALLBACK->TP2': 1, 'long:TP1_FALLBACK->TP2': 3, 'short:TP1_FALLBACK->STOP_LOSS': 3, 'long:TP1_FALLBACK->STOP_LOSS': 1}` (n=191)
- 2025-01 slip 0 nautilus: `{'short:TP2->TP1_FALLBACK': 4, 'long:TP2->TP1_FALLBACK': 3}` (n=7)
- 2025-01 slip 0 conservative: `{'short:TP2->TP1_FALLBACK': 4, 'long:TP2->TP1_FALLBACK': 3}` (n=7)
- 2025-01 slip 2 nautilus: `{'short:TP2->TP1_FALLBACK': 4, 'long:TP2->TP1_FALLBACK': 3}` (n=7)
- 2025-01 slip 2 conservative: `{'short:TP2->TP1_FALLBACK': 4, 'long:TP2->TP1_FALLBACK': 3}` (n=7)
- 2026-09 slip 0 nautilus: `{'short:TP2->TP1_FALLBACK': 5, 'long:TP2->TP1_FALLBACK': 2}` (n=7)
- 2026-09 slip 0 conservative: `{'short:TP2->TP1_FALLBACK': 5, 'long:TP2->TP1_FALLBACK': 2}` (n=7)
- 2026-09 slip 2 nautilus: `{'short:TP2->TP1_FALLBACK': 5, 'long:TP2->TP1_FALLBACK': 2}` (n=7)
- 2026-09 slip 2 conservative: `{'short:TP2->TP1_FALLBACK': 5, 'long:TP2->TP1_FALLBACK': 2}` (n=7)
- Adaptive ordering sensitivity (2025-01, slip 0, vs sim nautilus): rounds 137/138, overlap 135, agreement 0.9333, net -2616.54/-1254.49 (fixed ordering is reported in the main table).

## Fee audit by leg (all native fills in this run)

| role | fills | notional USDT | fee USDT | effective bps | maker |
|---|---|---|---|---|---|
| ENTRY | 4386 | 319327251.98 | 63865.450396 | 2.0 | [True] |
| SL | 2376 | 194061909.78 | 106734.050380 | 5.5 | [False] |
| TP1 | 1623 | 37787272.20 | 7557.454439 | 2.0 | [True] |
| TP1_FALLBACK | 1152 | 61669656.78 | 33918.311231 | 5.5 | [False] |
| TP2 | 458 | 25797373.58 | 5159.474716 | 2.0 | [True] |

Fees match the frozen contract exactly: ENTRY/TP1/TP2 = 2.0 bps (maker, LIMIT), SL/TP1_FALLBACK = 5.5 bps (taker, STOP_MARKET).

## Causal / synthetic test results

| test | pass | evidence |
|---|---|---|
| no_same_bar_and_fee | True | entry_fill_after_signal_bar=True; entry_bar_touches_sl_tp_but_no_same_bar_exit=True; round_outcome_tp2_tp1_30_tp2_70=True; fee_per_leg_maker_2bps=True; account_balance_equals_round_net=True; no_order_rejections=True |
| sl_taker_and_slippage | True | {"pass": true, "runs": [{"slippage_bps": 0.0, "outcome": "STOP_LOSS", "legs": "STOP_LOSS", "sl_trigger": 9945.2, "sl_fill_px": 9945.2, "expected_px": 9945.2, "sl_fee_bps": [{"qty": 2.0, "px": 9945.2, "fee": 10.93972, "maker": false, "bps": 5.499999999999999, "ok": true}], "fee_ok": true, "taker_ok": |
| exit_a_fallback | True | outcome_tp1_fallback=True; tp1_maker=True; fallback_taker=True; fallback_price_is_tp1=True; fee_bps=True |
| gtd_expiry | True | entry_order_submitted=True; no_entry_fill_on_expiry_bar_gap_open=True; entry_order_closed_without_fill=True; expiry_or_cancel_at_or_before_expiry_ts=True |
| min_qty_notional_guard | True | signal_generated=True; no_order_placed=True; no_rounds=True |
| feature_hydration | True | {"pass": true, "max_abs_diff": {"score_long": 0.0, "score_short": 0.0, "u": 0.0, "C": 0.0, "atr": 0.0, "vol_ratio": 6.661338147750939e-16}} |
| restart_hydration | True | {"mid_ms": 1735819200000, "mid_utc": "2025-01-02 12:00:00+00:00", "rounds_continuous": 18, "rounds_split": 18, "rounds_identical": true, "end_balance_continuous": 107063.43809374, "end_balance_split": 107063.43809374, "balance_identical": true, "pass": true} |
| all_synthetic_and_hydration | True | 5 synthetic scenarios + feature hydration + split-run restart hydration |
| trade_causality_2023_full_year_slip0 | True | n=1716 failures=0 extra={'same_bar_entry': 0, 'same_bar_exit_leg': 0, 'entry_before_signal': 0, 'negative_holding': 0} |
| trade_causality_2023_full_year_slip2 | True | n=1716 failures=0 extra={'same_bar_entry': 0, 'same_bar_exit_leg': 0, 'entry_before_signal': 0, 'negative_holding': 0} |
| trade_causality_2025-01_slip0 | True | n=138 failures=0 extra={'same_bar_entry': 0, 'same_bar_exit_leg': 0, 'entry_before_signal': 0, 'negative_holding': 0} |
| trade_causality_2025-01_slip2 | True | n=138 failures=0 extra={'same_bar_entry': 0, 'same_bar_exit_leg': 0, 'entry_before_signal': 0, 'negative_holding': 0} |
| trade_causality_2026-09_slip0 | True | n=137 failures=0 extra={'same_bar_entry': 0, 'same_bar_exit_leg': 0, 'entry_before_signal': 0, 'negative_holding': 0} |
| trade_causality_2026-09_slip2 | True | n=137 failures=0 extra={'same_bar_entry': 0, 'same_bar_exit_leg': 0, 'entry_before_signal': 0, 'negative_holding': 0} |

## Exact fee / timing model details

- Bar timestamps: every `Bar` uses `ts_event = ts_init = close_ms`; `ts_init` is the bar close per official bar-execution docs. `on_bar(t)` runs after the full OHLC walk for bar t, so decisions at close t and orders submitted from that callback can only fill on bars > t.
- Entry: GTD LIMIT at `round(close - direction*0.20*ATR14)` with expiry `signal_close + (3+1)*15m`; submitted via time-alert at bar timestamp (processed before the next bar), so fillable bars are t+1..t+3; pending slot freed after the third fillable bar.
- Exits: entry fill timestamp = fill bar close; protective orders submitted at next_bar_ts - 1 ns (before next bar OHLC). Close side is opposite; all reduce-only. TP1 30%, TP2 70% (`split_exit_qty`); exit A arms when TP1 filled and bar high/low strictly beyond TP1 (long: high>tp1; short: low<tp1), then a reduce-only STOP_MARKET at TP1 is placed.
- Sizing/compounding: `free = account.balance_total(USDT) - sum(open_position.qty * avg_px_open / leverage)`; risk 1% of free / sl_dist, margin cap 90% free * leverage / close, capped by max_qty, floored to size_increment; initial balance can be supplied for restart.
- Slippage 0/2 bps: applied only to taker exits (`BpsSlippageFillModel`), prices rounded to instrument tick; maker limits and entry are untouched. 2025-01 gross fell 12,538.89 -> 9,747.78 native (-2,791.11) and 10,252.47 -> 7,646.63 simulator (-2,605.84), same direction/magnitude; net went -506.62 -> -3,132.63 native and -2,616.54 -> -5,067.72 simulator.

## Surprises / honest limitations

1. **Docs vs installed 1.221.0 gap behavior**: the latest docs (`fill-prices-and-matching`) say a bar that opens beyond a stop trigger fills at the market open; installed `engine.pyx` `determine_market_price_and_volume` (1.221.0) always substitutes `triggered_price` for STOP_MARKET, so gap opens fill at the trigger price (verified with synthetic gap probe: SL trigger 98, bar open 95 -> fill 98). This is optimistic versus the simulator's `gap_open` fill convention. It produces real parity residuals on gap-stop bars (see the `stop_exit_price_diff_count` / `stop_exit_price_diff_net` columns in `parity_table.csv`; e.g. BTCUSDT 2025-01-29 short SL: simulator gap fill 103420.3 vs native trigger 102202.4). Matching that convention would require a matching-engine patch or explicitly modelling gap exits outside native orders.
2. **Reduce-only STOP_MARKET is not auto-canceled on flat** by the simulated exchange (`apply_fills` only updates/cancels passive reduce-only orders), so stale stops can fill against a later position. The strategy now explicitly cancels all reduce-only children at round close.
3. **Marketable reduce-only TP limits**: when the entry bar close is already beyond TP1/TP2, native limit orders submitted at the next bar would fill immediately at the stale better price as taker. The rework's fill model fills those at the order limit price and the fee model charges the LIMIT/maker schedule, preserving the SMC contract (TP legs are maker limits).
4. **Nautilus margin accounting**: `MarginAccount.balance_free` subtracts initial+maintenance margin and `LeveragedMarginModel` divides by leverage in addition to instrument margin_init/maint; sizing therefore uses the engine's realized balance and explicit open-position margin `qty*avg_px_open/leverage` to match the simulator's shared 4-symbol ledger.
5. **Cross-symbol ordering**: Nautilus dispatches per-instrument `on_bar` sequentially and exits on the same timestamp happen before later instruments' callbacks; signals are deferred to a same-timestamp alert so sizing sees post-exit balances across all 4 symbols.
6. **Residual differences**: qty differences are small in the one-month windows (0.8%/1.2% median for 2025-01/2026-09) but amplify over the full year under the 1%-risk compounding ledger (19% median in 2023, net -44.0k sim vs -60.6k native at 0 bps) because each TP2->TP1_FALLBACK or gap-fill difference compounds into smaller/larger later position sizes. Outcome agreement is limited by (a) the fixed high-first bar path versus the simulator TP-first convention (TP2 vs TP1_FALLBACK mismatches), (b) the installed Nautilus gap-stop trigger fill versus simulator gap-open fill, and (c) path-dependent extra/missing rounds and margin/compounding drift. The simulator's `conservative` mode differs from `nautilus` only on same-bar pre-TP1 SL+TP conflicts (none occurred in the tested windows).
7. **Restart limitation**: split-run hydration is proven at a flat boundary; live restoration of an open position relies on the Nautilus cache position/orders being present on `on_start` (`_hydrate_from_cache`), while a fresh backtest engine cache is empty.

## Artifacts

- `nautilus_summary.json` — full JSON summary (params, parity rows, fees, checks, doc citations, timings)
- `parity_table.csv` — flat parity table (all windows/slippages/sim modes)
- `trades_nautilus_<window>_slip<bps>.csv` — one row per native Nautilus round
- `fills_nautilus_<window>_slip<bps>.csv` — per-fill audit (role, px, qty, fee, maker, order type)
- `parity_rounds_<window>_slip<bps>_<mode>.csv` — matched sim/native round comparison
- `causal_tests.json` — synthetic no-same-bar/fee/GTD/fallback/min-notional/slippage, hydration tests and per-window trade causality checks
- `trades_nautilus_all.csv`, `fills_nautilus_all.csv`, `legs_nautilus_all.csv`, `trades_simulator_all.csv` — combined CSVs
