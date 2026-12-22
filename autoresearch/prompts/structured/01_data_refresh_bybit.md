# Structured prompt 01 — Data refresh (every 3 days)

**Task**: refresh only Bybit V5 linear perpetual 15m klines for `BTCUSDT, ETHUSDT, SOLUSDT, BNBUSDT`.

**Command**:
```bash
python autoresearch/scripts/refresh_bybit_data.py --days 760 --out "$BYBIT_DATA_ROOT"
```

**Required validation**:
- timestamps strictly increasing, unique, aligned to 15m grid;
- OHLC envelope (`high >= max(open, close)`, `low <= min(open, close)`, `high >= low`);
- positive prices and non-negative volume/quote_volume;
- no still-forming bar; drop any bar not closed;
- record row count, start/end UTC, and missing-bar count.

**Privacy/provenance**: public market data only; never use API keys or other exchanges. If funding data is unavailable, state that gap explicitly.
