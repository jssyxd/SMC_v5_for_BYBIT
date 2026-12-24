# OPS: Retrain & Rollback (SMC v5 Bybit)

## Status

Research candidate only. No live promotion, no capital at risk.

The current three-stage result is net negative out-of-sample: `autoresearch/stage_artifacts/summary.json`
reports `overall_oos.profit_factor = 0.907` and `overall_oos.net_expectancy = -19.83` USDT per
trade. Both are below every promotion gate, so the retrain/rollback loop below is pre-registered
procedure, not an active operating loop. Nothing below promotes automatically
(`autoresearch/CADENCE.json: "automatic_live_promotion": false`).

## Retrain cadence

- Retrain every **2 months** (production freeze interval).
- **Validation = the last full calendar month** of available history. The retrain selects on
  that month's tail.
- After freezing, the next month is the **OOS window** the frozen model must survive before any
  promotion. Do not re-fit during the OOS month.
- Never tune on the T-2..T release window or the sealed 12-month holdout. Holdout is for
  pre-launch backtest and post-hoc verification only (`summary.json: protocol.holdout_use`).

## Snapshot versioning and hashes

Every retrain is an immutable snapshot. The record of a snapshot is the
`autoresearch/stage_artifacts/summary.json` it writes, which already carries:

- `protocol.code_sha256` — sha256 of `port_strategy.py` and `stage_training.py`.
- `protocol.windows` — the exact train/validation/holdout boundaries in ms.
- `params_hash` per trade row — the frozen gate parameters that produced it
  (`bybit_lab/smc/params.py: StrategyParams.hash()`, sha256 of sorted JSON, 12 hex chars).

A retrain must additionally pin the **data** snapshot: the governed lake path plus the sha256 of
the parquet files it read (`BYBIT_DATA_ROOT/<SYM>/15m/<SYM>_15m.parquet`). Reproduce a snapshot
by re-running `stage_training.py` against the same data hash and code hash and comparing the
resulting `summary.json` metrics.

## Shadow / Demo gate

Before any small capital is committed, the frozen model runs forward on shadow or Demo:

- At least **4-8 weeks** of forward time AND at least **100 trades**.
- Demo fills are reconciled to backtest rounds with `autoresearch/reconcile_demo.py`. The demo
  CSV has no exchange order/clOrdId, so matching is by symbol + direction + entry bar + entry
  price (0.5%); exact order-ID reconciliation is not possible with the current export.

## Rollback triggers

Halt and roll back when any one of these fires on the promoted model's realized (forward) book:

1. **Rolling EV < 0** — net expectancy with its 95% Wilson lower bound <= 0 over a rolling
   3-month window.
2. **Profit factor < 1.0** over the same window.
3. **Drawdown breach** — equity drawdown from peak >= 20% (`RiskConfig.max_drawdown_circuit_pct`).

## Rollback steps

1. Halt new entries. The `autoresearch/risk_overlay.py` circuit breaker blocks entries at the
   20% drawdown automatically; for the EV/PF triggers, set a manual halt flag in the live config.
2. Close (or hedge) all open positions against the current snapshot's symbols.
3. Revert to the previous promoted snapshot: restore its `params_hash`, code hash, and data hash,
   and reload that model.
4. Record the rollback event with the trigger metric and the snapshot hashes on both sides, so the
   next retrain starts from the known-good state.

## Promotion checklist (pre-registered, all required)

From `autoresearch/CADENCE.json` — nothing is promoted unless every item holds:

- All OOS gates pass (95% LCB net expectancy > 0, PF > 1.2, max DD <= 20%, min 40 OOS trades,
  3-month rolling stability; win rate is not a gate).
- Forward Demo/Shadow 4-8 weeks AND >= 100 trades.
- Manual approval.
- Rollback plan (this document).

## Production risk model

The risk/execution overlay (`autoresearch/risk_overlay.py: RiskConfig`) is the production risk
model once anything promotes: vol-target sizing with risk-per-trade and leverage caps, 3
concurrent positions, 20% drawdown circuit breaker, daily loss limit, and a post-breach cooldown.
Its defaults mirror the pack risk policy (1% risk, 3x leverage, 3 concurrent, 3% aggregate open risk, 48-bar cooldown).
