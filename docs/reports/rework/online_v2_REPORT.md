# Rework online v2 report

Blocks: 58 (H1 (days 1-15) of each month / H2 (days 16-end) of each month); artifacts: `/home/da/桌面/iflow/SMC_Bybit/bybit_lab/artifacts/rework/online_v2`
Label used for primary/recency comparison: **Label A (direction, H=4)**; Label B (outcome) compared on 6 representative months.
Purge/embargo: warmup outcome < window_start (decision bar <= start - 4 bars = H); slice-alpha calibration cutoff = IS end - 4 bars; purge_bars=4.

## Commands
```bash
git merge master --no-edit  # imports smc/purge.py + extended smc/causality.py
python3 -m unittest branches.rework_online.tests.test_label_maturity -v
python3 -m pytest tests/test_purge.py -q
python3 branches/rework_online/run_rework.py --workers 2 --modes uniform,decay,slices --out /home/da/桌面/iflow/SMC_Bybit/bybit_lab/artifacts/rework/online_v2
```

## Verdict
- uniform (Label A, primary): OOS n=7274, WR=0.3925, net EV=-26.61, net LCB=-48.43, blocks passing net-LCB gate 0/58.
- decay does NOT improve uniform on OOS net-EV LCB (delta EV=-7.02, delta LCB=-7.09, delta WR=-0.0051, delta blocks pass=0; n=7196, WR=0.3874, net EV=-33.63, net LCB=-55.52).
- slices does NOT improve uniform on OOS net-EV LCB (delta EV=-4.48, delta LCB=-6.30, delta WR=0.0020, delta blocks pass=2; n=6492, WR=0.3945, net EV=-31.09, net LCB=-54.73).
- **Recommendation: no OOS net-EV LCB improvement over uniform from decay or the 4-slice ensemble; drop the added complexity and keep the uniform Label-A model**

## Label maturity hard gate (instrumented)
| mode | warmup ingested | step ingested | max_lead_bars | failures | pass |
|---|---:|---:|---:|---:|---|
| uniform | 6000 | 708 | 0.000 | 0 | True |
| decay | 6000 | 708 | 0.000 | 0 | True |
| slices | 276480 | 708 | 0.000 | 0 | True |

Probe uses the real `precompute_plong` gate path (warmup + cadence step); every ingested `(decision_ts, outcome_close_ms)` pair is recorded in `label_maturity_ingest.csv`. Assertion: failures==0 and max_lead_bars<=0 (outcome bar closed at or before the decision timestamp).
- leaky off-by-H selftest detected: True; correct ingester passes: True; pass=True (leaky max_lead_bars=1.0, correct max_lead_bars=0.0).
- purge sensitivity (slow_memory_bars=300): warmup cutoff <= window_start - 266400000 ms, n_ingested=7892, failures=0, pass=True.

## Recency weighting comparison (purged monthly WF, IS=H1, OOS=H2)
| mode | IS n | IS WR | IS net EV | OOS n | OOS WR | OOS net EV | OOS net EV LCB | OOS fees | OOS fee/trade | net-LCB gate blocks | legacy WR>60% blocks |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| uniform | 7043 | 0.4096 | 8.17 | 7274 | 0.3925 | -26.61 | -48.43 | 438927 | 60.34 | 0/58 | 0/58 |
| decay | 7076 | 0.4080 | 5.08 | 7196 | 0.3874 | -33.63 | -55.52 | 433161 | 60.19 | 0/58 | 0/58 |
| slices | 6298 | 0.4158 | 21.22 | 6492 | 0.3945 | -31.09 | -54.73 | 396272 | 61.04 | 2/58 | 0/58 |

IS metrics and full per-block rows are in `summary.json` (`mode_comparison`). Acceptance uses OOS net expectancy LCB > 0 + >=20 trades/block; `protocol.win_threshold=0.60` is retained only for audit compatibility (WR>60% is NOT the gate).

## Label alignment comparison (representative 6 months)
Months: 2024-07, 2024-08, 2024-09, 2024-10, 2024-11, 2024-12 (uniform weighting, same gate params/purge; training label matches evaluation label family per run).
| label | IS n | OOS n | OOS WR | OOS net EV | OOS net EV LCB | OOS fees | net-LCB gate blocks |
|---|---:|---:|---:|---:|---:|---:|---:|
| A_direction | 798 | 851 | 0.3843 | -56.37 | -116.89 | 52082 | 0/6 |
| B_outcome | 977 | 948 | 0.3871 | -44.68 | -101.42 | 55829 | 0/6 |

## Primary (uniform / Label A) summary & gate counts
- IS: trades=7043, WR=0.4096, net=57564.76, net EV=8.17, net LCB=-14.95
- OOS: trades=7274, WR=0.3925, net=-193563.60, net EV=-26.61, net LCB=-48.43
- blocks passing net-LCB gate (IS+OOS min trades & OOS net LCB>0): 0/58
- aggregate acceptance: {"oos_net_expectancy_lcb_ok": false, "oos_min_trades_ok": true, "min_total_trades": 1160, "pass": false}
- blocks OOS net LCB>0: 0/58; blocks OOS WR>60% (legacy, not gated): 0/58
- blocks passing legacy WR>60% gate: 0

## Artifact audit / trade causality
- trade_causality: True (n_rounds=14317, failures=0)
- audit_artifact_dir: pass=True, checks={"summary_exists": true, "IS_trades_exists": true, "IS_metrics_match": {"pass": true, "diffs": {"trades": 0.0, "wins": 0.0, "win_rate": 0.0, "net_pnl": 0.0, "gross_pnl": 0.0, "fees": 0.0}}, "OOS_trades_exists": true, "OOS_metrics_match": {"pass": true, "diffs": {"trades": 0.0, "wins": 0.0, "win_rate": 0.0, "net_pnl": 0.0, "gross_pnl": 0.0, "fees": 0.0}}, "gate_threshold_60": true, "blocks_gate_pass": 0}
- causality.pass: True
- artifacts: summary.json, is_trades.csv, oos_trades.csv, all_trades.csv, legs.csv, selected_params_by_block.json, causality.json, label_maturity_ingest.csv, REPORT.md

## Negative findings / limitations
- decay OOS net-EV LCB does not improve over uniform (-55.52 vs -48.43); prefer dropping complexity.
- slices OOS net-EV LCB does not improve over uniform (-54.73 vs -48.43); prefer dropping complexity.
- Label B outcome beats Label A direction on representative months (OOS net LCB -101.42 vs -116.89; trades 948 vs 851) but was only run on 6 months.
- Label B (outcome) is evaluated on a representative 6-month set, not all 58 months.
- Slices ensemble alpha calibration uses IS matured labels (log-loss), purged by H bars; no OOS calibration.
- Slice fits use a deterministic stride subsample capped at SLICE_FIT_CAP=6000 samples to bound compute (the 24m slice still spans 24 months); uniform/decay fits are unchanged.
- Frozen gate params are reused from baseline_monthly IS selection; not re-selected.
- Slow-memory purge (300 bars) is verified structurally in causality.json, not re-run across all 58 months (primary purge = H = 4 bars).
