# Deterministic Bybit 15m data sync

This data collector has **no LLM dependency and no exchange API key requirement**.
It calls Bybit V5 public market data directly and writes the same Parquet layout
expected by `bybit_lab/smc/data.py`, plus the funding lake that
`autoresearch/feature_lab.py` and `ml/features.py` read:

```
/data/bybit_perpetuals/
├── BTCUSDT/15m/BTCUSDT_15m.parquet        trade klines
├── BTCUSDT/15m/BTCUSDT_mark_15m.parquet   mark price (--with-mark)
├── ETHUSDT/15m/ETHUSDT_15m.parquet
├── SOLUSDT/15m/SOLUSDT_15m.parquet
├── BNBUSDT/15m/BNBUSDT_15m.parquet
└── data-manifest.json                     sha256 + coverage for every file

/data/funding_rate_bybit/                  (default: {root}/../funding_rate_bybit)
├── BTCUSDT/BTCUSDT_funding_rate.parquet
├── ETHUSDT/ETHUSDT_funding_rate.parquet
├── SOLUSDT/SOLUSDT_funding_rate.parquet
└── BNBUSDT/BNBUSDT_funding_rate.parquet
```

## 1. Install on the 1-core / 1GB VPS

Use the existing Python environment if it already has pandas and pyarrow.
Otherwise create a small venv:

```bash
cd /path/to/SMC_v5_for_BYBIT/bybit_lab
python3 -m venv .venv-sync
. .venv-sync/bin/activate
pip install -r automation/requirements-sync.txt
```

For a first historical backfill (klines + funding):

```bash
python automation/sync_bybit_ohlcv.py --root /data/bybit_perpetuals
```

The default first start is 2021-12-21T19:30:00Z to align with the existing
research dataset. Override with `--start` only when intentionally changing
the research history boundary.

Funding starts at `--funding-start` (default 2025-09-10T00:00:00Z), the
coverage the E2E funded-window pack is anchored on. Bybit serves funding back
to 2020, but SOLUSDT settled every **2h** between 2022-11-10 and 2022-12-20,
which the 8h cost model in `autoresearch/realism.py` cannot represent. The
default floor keeps every symbol on one 8h grid; moving it earlier requires
first changing that cost model.

## 2. Incremental updates

Run the same command every 15 minutes:

```bash
python automation/sync_bybit_ohlcv.py --root /data/bybit_perpetuals
```

It resumes from the last stored candle, fetches only completed 15m candles,
retries transient API errors, de-duplicates timestamps, validates OHLCV and
the complete 15m grid, writes Parquet atomically, and updates SHA256 manifest.
A detected gap stops publication rather than silently accepting incomplete data.

Each run also advances the funding lake and, with `--with-mark`, the mark-price
series. Funding settlements are validated against a continuous 8h grid, so a
missing settlement is a hard failure, not a silently smaller cost.

Use a systemd timer or cron; do not run overlapping copies. The script has an
exclusive lock outside the dataset folder. Suggested cron (adjust the venv path):

```cron
2,17,32,47 * * * * /path/to/SMC_v5_for_BYBIT/bybit_lab/.venv-sync/bin/python /path/to/SMC_v5_for_BYBIT/bybit_lab/automation/sync_bybit_ohlcv.py --root /data/bybit_perpetuals --with-mark >> /var/log/bybit-data-sync.log 2>&1
```

The offset gives the just-closed candle time to settle. If a run fails, the next
run resumes from the last successfully stored candle.

## 3. Optional Kaggle Dataset publication

Keep Kaggle credentials on the VPS only. Configure the Kaggle API token using
Kaggle's supported credential mechanism; never commit it to Git or place it in
the dataset directory.

Create a private Kaggle Dataset once. In the data root, initialize metadata:

```bash
kaggle datasets init -p /data/bybit_perpetuals
```

Edit `/data/bybit_perpetuals/dataset-metadata.json` so its `id` is
`<your-kaggle-username>/<your-dataset-slug>` and its `licenses` field
reflects the license/terms you are actually entitled to use. The script
intentionally refuses to invent a license or overwrite a mismatched dataset ID.

After the first dataset is created, daily version publication can run:

```bash
KAGGLE_DATASET_ID=<username>/<dataset-slug> \
  python automation/sync_bybit_ohlcv.py --root /data/bybit_perpetuals --publish-kaggle
```

For the first creation only, add `--create-kaggle-dataset`. Keep the dataset
private unless you have verified the applicable data redistribution rights.
Kaggle CLI supports dataset creation and versioning; see the official docs:
https://github.com/Kaggle/kaggle-cli/blob/main/docs/datasets.md

Do **not** publish a new Kaggle version every 15 minutes. Sync locally every
15 minutes, publish one dataset version daily (or before a planned training run).
Kaggle is a training input, not a live trading dependency.

## 4. Research integration

Set these environment variables for the existing research code:

```bash
export BYBIT_DATA_ROOT=/data/bybit_perpetuals
export BYBIT_FUNDING_ROOT=/data/funding_rate_bybit
```

The existing `smc/data.py` loader then reads the same filenames without changing
strategy code, and `ml/features.py` picks up the funding lake. Kaggle
notebooks should set both to the mounted Kaggle input directory.

## 5. Pi / Hermes role

Do not let Pi or Hermes fetch, transform, repair, or publish market data. The
Python collector is the source of truth. A lightweight agent may read
`data-manifest.json` and logs, explain a failed validation, and propose a repair
command, but must not execute that repair or modify historical data without
explicit approval.

## Important limitations

- It collects **15m OHLCV, 8h funding and (optionally) 15m mark price**. It
  does not fetch index-price candles, trades, or order-book history.
- Funding is limited to the 8h settlement grid the cost model assumes; see
  `--funding-start` above for why the default floor is not earlier.
- It does not automatically rewrite old candles. If an upstream correction or
  historical gap is detected, stop and run a separately reviewed repair.
- Do not treat OHLCV completeness as proof that the trading strategy has edge.
  The current repository's research status remains NO-GO until independent
  OOS and forward-demo gates pass.
