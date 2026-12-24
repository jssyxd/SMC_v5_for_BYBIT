# E2E v1 operations runbook

Scope: the deterministic E2E loop (`ml/`, `scripts/e2e_cycle.py`), the Kaggle
training path, the registry and the demo-only inference adapter.  Nothing here
places orders; the running Bybit demo service (`smc-v5-live.service` on the
VPS) is not touched by any of these steps.

## 0. Machine layout

| Host | Role | Constraint |
|---|---|---|
| Workstation (this one) | data lake, experiments, Kaggle push/poll, registry authoring | torch in `C:/Users/da/smc-e2e-venv` (2.9.1+cpu) |
| Kaggle (`opclown1/smc-e2e-train`) | CPU training/scaling cells | private dataset `opclown1/smc-e2e-ml`, no internet in kernel, 30 h/week GPU quota unused |
| VPS `168.93.224.251` | lake refresh, funding backfill, independent evaluation, registry, demo service | 1 vCPU / 967 MB RAM / ~870 MB free disk, no Kaggle CLI, no GPU |

Secrets: the Kaggle token lives only in `W:/SMC-E2E/旧版/kaggle_env.md` and is
exported as `KAGGLE_API_TOKEN`; the Bybit demo key lives only in the VPS
`.env`.  Nothing is written into the repository, the dataset or the kernel.

## 1. Data

```bash
export BYBIT_DATA_ROOT='W:/database/03_governed_lake/v2_parquet_lake/crypto/bybit_perpetuals'
export BYBIT_FUNDING_ROOT='W:/database/03_governed_lake/v2_parquet_lake/crypto/funding_rate_bybit'
export BYBIT_LAB_ROOT="$PWD/bybit_lab"
export BYBIT_LAB_CACHE="$PWD/.cache"

# incremental 15m + funding (+ --with-mark for mark price)
python bybit_lab/automation/sync_bybit_ohlcv.py --root "$BYBIT_DATA_ROOT"

# one-off funding history backfill (Bybit serves 2021-12-21 onward)
python scripts/backfill_funding.py --out "$BYBIT_FUNDING_ROOT" \
    --symbols BTCUSDT ETHUSDT BNBUSDT --start 2021-12-21T00:00:00Z
```

Funding coverage is the gate precondition: `ml/windows_full.py` refuses to
build a pack whose earliest round would lack funding, and
`ml/gates.py` fails closed when `verify_funding_coverage` reports
`INVALID_COSTS`.

## 2. Local research loop

```bash
# funded fold protocol (train -> evaluate -> gates -> register candidates)
python scripts/e2e_cycle.py folds --out ml_runs/cycle --steps 200 --protocol auto

# validation-only scaling sweep (holdout never touched)
python scripts/e2e_cycle.py scaling --out ml_runs/scaling \
    --axis data_size --axis model_size --axis compute --seeds 0 1 2 --steps 400

# registry + ledger snapshot
python scripts/e2e_cycle.py status --registry ml_runs/registry --db ml_runs/ledger.sqlite3
```

`--protocol auto` picks `full` (clean-v1 pack geometry, requires complete
funding) when the funding lake covers the lake's first bar, otherwise the
460-day `funded` pack.

## 3. Kaggle training

```bash
export KAGGLE_API_TOKEN=<opclown1 token from 旧版/kaggle_env.md>

# stage + (re)publish the private dataset (lake + code, no secrets)
python scripts/kaggle_dataset.py build --out .cache/kaggle_ds --dry-run
python scripts/kaggle_dataset.py create  --dir .cache/kaggle_ds      # first time
python scripts/kaggle_dataset.py version --dir .cache/kaggle_ds -m "cycle <date>"

# stage one cell and run it
cat > cell.json <<'JSON'
{"cell": "scaling", "module": "ml.scaling",
 "args": ["run", "--axis", "data_size", "--levels", "0.5", "--seeds", "0",
          "--outdir", "ml_runs/kaggle_cell"]}
JSON
python scripts/kaggle_kernel.py stage --out .cache/kernel --cell-json cell.json
python scripts/kaggle_kernel.py push  --dir .cache/kernel
python scripts/kaggle_kernel.py poll  --path .cache/kaggle_out --timeout 3600
```

Verified on 2026-12-24: dataset `opclown1/smc-e2e-ml` created (private, 20 MB
zip, 5,490 funding settlements per symbol), kernel `opclown1/smc-e2e-train`
pushed and completed in 7m15s; the downloaded `results.json` matched the local
run to 1e-6 (val_loss 0.187195, val EV −12.59 USDT, 298 validation trades).

Quirk: the Kaggle CLI resolves `-p` relative to the *current* directory, so
the wrapper always passes an absolute path; folders are uploaded with
`-r zip` (directory resources are skipped otherwise).

## 4. Registry and promotion

Candidates are published as immutable versions with sha256 manifests:

```bash
python -m ml.registry list --registry ml_runs/registry
python -m ml.registry verify <version> --registry ml_runs/registry
python -m ml.registry activate <version> --registry ml_runs/registry   # manual only
```

Rules enforced by code: a version directory is never modified, `verify`
recomputes every hash, `activate` verifies first and swaps `active.json`
atomically, `rollback` restores the previous pointer, and the total artifact
size is capped (50 MiB default).  Nothing in the pipeline activates a version
by itself; promotion stays a human decision (L4 gate).

## 5. Demo inference (no orders)

```bash
BYBIT_DEMO=1 python -m ml.infer \
    --artifact ml_runs/registry/<version> --out ml_runs/decisions.jsonl
```

The adapter verifies the artifact hash before loading torch, refuses to run
outside demo mode unless `E2E_ALLOW_LIVE=1`, enforces leverage ≤ 3,
risk ≤ 1 % and ≤ 3 concurrent positions, and never calls a trading API.  The
JSONL records carry `model_id`, `model_hash`, `feature_schema_hash`,
`expected_net_r`, `sl_dist`, `atr_sig` and `demo_only: true` so a decision can
be traced back to the exact artifact.

## 6. VPS operations

```bash
# refresh the lake and the funding history on the VPS
vibeshell ssh smc-vps-key -- '/opt/smc-v5-research-venv/bin/python \
    /opt/smc-v5-src/scripts/backfill_funding.py \
    --out /opt/smc-v5-data/funding_rate_bybit --symbols BTCUSDT ETHUSDT BNBUSDT'

# status of the legacy LLM cycle (research only, places no orders)
vibeshell ssh smc-vps-key -- 'PYTHONPATH=/opt/smc-auto \
    /opt/smc-v5-research-venv/bin/python -m smc_auto.cli \
    --config-dir /opt/smc-auto/config --state-root /var/lib/smc-auto status'
```

The VPS funding lake was backfilled to 5,490 settlements per symbol on
2026-12-25 (871 MB free disk afterwards).  Keep the artifact handoff small:
only manifests, weights and metric JSONs belong on the VPS.

## 7. What is *not* automated yet

- The daily scheduler still runs the legacy LLM research cycle
  (`smc-auto-daily.timer`).  Replacing it with the deterministic E2E cycle is
  the next milestone; until then both can run, but only the E2E path can
  publish candidates.
- The demo live strategy (`live/bybit_smc_v5_live.py`) still uses the SMC
  gate.  Wiring the E2E policy into it requires a separate review of the
  action adapter and the risk engine; the inference adapter here is the
  reviewed seam, not a live integration.
- `DreamerV3`/`RSSM` world model, learned exits and target-position actions are
  v2 (see `docs/E2E_ARCHITECTURE.md`).
