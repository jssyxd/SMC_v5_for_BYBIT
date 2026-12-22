# Independent audit — `artifacts/rework/slices_r2`

Verdict: **PASS** for the core protocol: lookahead/label maturity, purge/window correctness, metric integrity, canonical fit reproducibility, trade causality, and disjointness from the previous `slices/` round. **0 discrepancies**; **2 findings** (TP2 market same-bar maker path; TP2 market `accepted=true` flag shared with primary baseline).

Artifacts audited (run `2026-12-22T07:24:39Z`, commit `82e16f90a77526d5b687bbc1de497d716d002acc`, stable during audit):

| file | sha256 |
|---|---|
| `summary.json` | `c3cd8d4ded1f3a64a61807f7b3c1fa7879f2a6d7696e10fd75225e8104ebf0c6` |
| `causality.json` | `79e3a17d97b57a799f61490cc39fe4032b14ef359eee3ebddff9f3d6a2791224` |
| `training_ingest.csv` | `f5c3d6a349c4fe78a8fafc4bc5d6a2106afe9f147069cf3146b6b16e149d2028` |
| `REPORT.md` | `43df45b79e1a0f33f57349a5ea32f676cc0888241cd6d90c46eeb39ac2a6b132` |

Audit outputs: `precheck.json`, `audit.json`, `AUDIT.md` in this directory.
Verifier scripts (own worktree, no edits to worker code or shared `smc/`): `audit_r2/precheck.py`, `audit_r2/full_audit.py`.

## Exact commands

```bash
# from worktree slice-new-audit
python audit_r2/precheck.py     # writes artifacts/rework/slices_r2_audit/precheck.json
python audit_r2/full_audit.py   # writes artifacts/rework/slices_r2_audit/audit.json
```

The worker's own run command recorded in `summary.json`/`REPORT.md` was `python3 branches/rework_slices_r2/runner.py --out /home/da/桌面/iflow/SMC_Bybit/bybit_lab/artifacts/rework/slices_r2`; the audit did not import or execute that runner.

## Precheck (`precheck.json`, pass=true)

- Exact UTC half-open slices independently resolved:
  - R1 IS `[2026-08-20T00:00:00Z, 2026-09-05T00:00:00Z)` (16d), OOS `[2026-09-05, 2026-09-20)` (15d).
  - R2 IS `[2026-09-20T00:00:00Z, 2026-10-05T00:00:00Z)` (15d), OOS `[2026-10-05, 2026-10-20)` (15d).
  - No R1/R2 overlap; R1 OOS end == R2 IS start (2026-09-20); both splits 50/50-ish (16/15 and 15/15 days).
- Relative training windows at `T = OOS start` (UTC calendar-month offsets), all disjoint and ending at `T`:
  - R1 (T=`2026-09-05`): W_m1 `[2026-08-05, 2026-09-05)` 2976 bars; W_m2 `[2026-06-05, 2026-08-05)` 5856; W_1y `[2025-08-05, 2026-06-05)` 29184.
  - R2 (T=`2026-10-05`): W_m1 `[2026-09-05, 2026-10-05)` 2880; W_m2 `[2026-07-05, 2026-09-05)` 5952; W_1y `[2025-09-05, 2026-07-05)` 29088.
- Cutoff protocol: `H=4`, `BAR_MS=900000`, `purge_bars=4`, `label_cutoff_ms = T - max(0,purge_bars-H)*BAR_MS = T`; purge300 cutoff `T - 296*BAR`; decision cap `close_ms < T - 4*BAR`.
- Raw Bybit 15m coverage: all 4 symbols, 0 gaps, exact expected bar counts and grid alignment for all 10 windows (R1/R2 IS, OOS, and 6 training windows).
- Maturity mutation selftest: pass (leaky ingester fails with 3 failures/max 1 bar; correct ingester passes 0 failures/0 bar).
- Feature future-mutilation (15m bars and 1h/4h HTF after probe): raw SMC features all 4 symbols pass; 19 rework features all 4 symbols × 6 probes pass; feature cache matches fresh raw features.

## Full audit (`audit.json`, pass=true, 16/16 checks pass)

### Training data / labels / purge
- `training_ingest.csv` (primary `recency` only, 303,712 rows) matches independently reconstructed eligible rows exactly: R1 152,048 rows (W_m1 11,888 / W_m2 23,424 / W_1y 116,736; weight sums 11,888 / 11,712 / 11,673.6); R2 151,664 rows (W_m1 11,504 / W_m2 23,808 / W_1y 116,352; weight sums 11,504 / 11,904 / 11,635.2).
- Per-row checks: feature `close_ms` strictly inside the correct half-open window, expected weight, `outcome_close_ms = close_ms + 4*BAR`, `outcome_close_ms < T`, `close_ms < T - 4*BAR`; zero leaky rows, zero future-outcome rows, zero close-at/after-cap rows in primary.
- All variants' counts/weights/cutoffs independently reconstructed and matched `summary.json` and `causality.json` (`training_window_membership_weights`): recency/uniform/steep/recency_tp2_market/uniform_tp2_market 152,048 (R1) & 151,664 (R2); purge300 150,864 (R1) & 150,480 (R2); leaky_diagnostic 152,064 (R1) & 151,680 (R2).
- Probes: all causal ML variants have `n_failures=0` and `max_lead_bars <= 0` (`-1.0` for purge4, `-297.0` for purge300). `leaky_diagnostic` is marked `leaky_diagnostic=true`, `accepted=false`, expected failure: R1/R2 `n_failures=12`, `max_lead_bars=3.0`, `pass=false`, excluded from acceptance. `no_ml`/`no_ml_tp2_market` have no training rows/probe (not applicable).
- Models: canonical sort `(feature_ts_ms, symbol_rank)` verified for every slice/variant; `fit_order_sha256` and `ingest_sha256` reproduced; `SGDClassifier(shuffle=False)` confirmed; independent refits from reconstructed features reproduced intercept, `coef_l2_norm`, `n_iter`, class and weight stats for all 14/14 ML slice/variant cells. TP2-market variants reuse identical fits as their limit counterparts.

### Metrics, fees, slippage, TP2 market
- 59 metric groups recomputed with `smc.metrics.round_metrics` from saved CSVs (primary R1/R2 IS/OOS, all 9 variants × slice/split, aggregate_by_variant IS/OOS, and all_trades) match `summary.json` within `1e-6`. Only serialization note: `purge300/R2/IS` has `profit_factor=inf` (no losing trades), serialized as `null` in JSON; all finite fields match.
- Initial equity `100000.0`, maker fee `2.0 bps`, taker fee `5.5 bps`, primary slippage `0.0 bps`, sensitivity `[2.0, 5.0] bps` verified. Every leg fee matches `exit_px * qty * rate(maker)`; every round's fees also include entry maker fee `entry_px * qty_total * 2 bps`; leg qty/gross/net and round `win`/`legs`/`n_legs` sums match.
- Maker/taker flags: `TP1` and limit `TP2` are maker; `STOP_LOSS`, `TP1_FALLBACK` and `TP2_MARKET` are taker. `TP2_MARKET` legs occur only in market variants, are `maker=False`, and use the 5.5 bps taker fee.
- `params_hash` and frozen params are constant across R1/R2 and variants (`189c7f5e4590` for limit baseline, `e1b21b7ee298` for market; baseline geometry/gate unchanged).
- Slippage sensitivity trades counts stable and net PnL non-increasing for 2/5 bps; primary 0 bps metrics match primary table.
- TP2 market results are separated as variants/ablation (`ablations.recency_tp2_market.vs=recency`), standalone diagnostics, and a separate REPORT table; primary tables use limit `recency`.

### Trade causality / windows / prior round
- `check_trade_causality` with purge boundary passes for every variant × slice × split (36/36 groups): IS exit `<= T - purge*BAR`, OOS entry `>= T + purge*BAR`, ordered signal<entry<=exit, positive qty; no IS/OOS or R1/R2 trade overlaps.
- New evaluation periods are disjoint from previous `slices/` S1/S2: R2 OOS ends exactly at `2026-10-20T00:00:00Z` = previous S1 IS start (half-open touch, no overlap); new max exit `<= 1792454400000`; old trades start after it.
- No OOS tuning evidence: keyword scan clean, params frozen, threshold fixed 0.50, protocol states one fit per slice/variant frozen through OOS.

## Findings (not protocol failures)

1. **`TP2_MARKET_SAME_BAR_TP1_TP2_USES_MAKER` (medium, documented in limitations):** market variants still close same-bar TP1+TP2 touches through the pre-TP1 branch as maker `TP2` (tp2_fill_mode bypassed). Counts: `recency_tp2_market` 9 maker TP2 vs 7 `TP2_MARKET` (56% maker; R1 IS 1/2, R2 IS 6/3, R2 OOS 2/2; R1 OOS 0/0); `uniform_tp2_market` 9/7; `no_ml_tp2_market` 48/18. Extra fee if those maker TP2 legs were taker: recency_tp2_market +388.22 USDT, uniform +396.60, no_ml +1295.53. REPORT calls this "rare"; it is material for the market cost ablation (which is therefore only partial).
2. **`TP2_MARKET_ACCEPTED_FLAG_SHARED` (low):** `recency_tp2_market`, `uniform_tp2_market`, `no_ml_tp2_market` carry `accepted=true` like primary `recency`; they are separated structurally as ablations/REPORT sections, but a consumer filtering `accepted=true` would include market cost variants alongside the primary baseline.

## Proven vs inferred

**Proven (independently executed):** precheck/protocol/window/coverage, maturity selftest, feature future-mutilation, ingest row reconstruction/no-leak, variant counts/weights/probes, canonical order hashes and 14/14 SGD refits, 59 metric recomputations <1e-6, fee/leg/params/TP2_MARKET flag checks, trade causality/purge/date bounds, previous-round disjointness, frozen params/no-OOS-tuning text check.

**Inferred (not re-executed):** slippage sensitivity at 2/5 bps is checked from summary config, stable trade counts and PnL monotonicity, not recomputed via raw 2/5 bps simulations (only 0 bps trade CSVs are saved). No-OOS-tuning conclusion is from frozen params/hash/config and absence of positive OOS tuning text; the worker runner source was not imported or re-executed.
