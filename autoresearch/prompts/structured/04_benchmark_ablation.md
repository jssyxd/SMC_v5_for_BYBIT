# Structured prompt 04 — Benchmark, costs, ablation

**Task**: run the canonical benchmark and required ablations.

**Commands**:
```bash
cd autoresearch
BYBIT_DATA_ROOT="$BYBIT_DATA_ROOT" BYBIT_LAB_ROOT="$(cd .. && pwd)/bybit_lab" bash autoresearch.sh
```

**Required reporting**:
- Slice 1 `2026-11-20..12-20` and Slice 2 `2026-10-20..11-20`: IS/OOS separately.
- Net expectancy, PnL, PF, Sharpe, Calmar, max DD, win rate (diagnostic only).
- Costs: maker 2.0 bps / taker 5.5 bps per side; slippage 0/2/5 bps; funding overlay; spread/queue/partial-fill caveats.
- Ablation: remove ML gate, factor/feature group, recency weights, purge/embargo sensitivity.
- Benchmark comparison against the Champion summary is fail-closed; missing benchmark is INVALID_BENCHMARK.

**Gate**: OOS net EV 95% LCB > 0; PF > 1.2; DD cap; min trades; rolling 3m stability.
