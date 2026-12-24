# Kaggle dataset & kernel — SMC E2E v1

Private Kaggle assets for offline training/scaling of the E2E direct-signal
policy.  Owner: **`opclown1`**.  Both the dataset and the kernel are private.

| Asset | Kaggle id |
|-------|-----------|
| Dataset | `opclown1/smc-e2e-ml` |
| Kernel  | `opclown1/smc-e2e-train` |

## Authentication quirk (read first)

Kaggle auth uses the environment variable **`KAGGLE_API_TOKEN`** and nothing
else.  The old token under `~/.kaggle/kaggle.json` is **dead** — do not trust
it, and never copy any token into the repo.

```bash
# On the workstation only (never commit, never print):
export KAGGLE_API_TOKEN='<the one token that works>'
```

No secret is ever written by these scripts into the dataset, the kernel, the
manifests, or the metadata.  `scripts/kaggle_dataset.py build` runs a secret
scan and refuses to finish if it finds anything.

## Dataset: build / create / version

```bash
# Stage locally (parquet + funding + code + manifests). No Kaggle contact.
python scripts/kaggle_dataset.py build --out .cache/kaggle_ds

# Validate only (same local staging, explicit no-network intent).
python scripts/kaggle_dataset.py build --out .cache/kaggle_dryrun --dry-run

# Create the private dataset on Kaggle (first time).
python scripts/kaggle_dataset.py create --dir .cache/kaggle_ds

# Publish a new private version.
python scripts/kaggle_dataset.py version --dir .cache/kaggle_ds -m "update klines"

# Status.
python scripts/kaggle_dataset.py status
```

`build` stages `parquet/klines/{SYM}/15m/*.parquet`,
`parquet/funding/{SYM}/*.parquet`, `code/{ml,bybit_lab/smc,autoresearch}`,
`dataset_manifest.json` (per-file sha256 + rows + coverage) and
`dataset-metadata.json` (id `opclown1/smc-e2e-ml`).  It warns above 500 MiB
(`--max-size`) and fails closed on any secret-looking string.

## Kernel: stage / push / status / logs / output

```bash
# Stage a train cell.
cat > .cache/cell_train.json <<'EOF'
{"cell": "train", "module": "ml.train", "args": ["--fold", "0", "--out", "/kaggle/working/artifact"]}
EOF
python scripts/kaggle_kernel.py stage --out .cache/kernel --cell-json .cache/cell_train.json

# Stage a scaling cell.
cat > .cache/cell_scale.json <<'EOF'
{"cell": "scaling", "module": "ml.scaling", "args": ["--out", "/kaggle/working/scaling"]}
EOF
python scripts/kaggle_kernel.py stage --out .cache/kernel --cell-json .cache/cell_scale.json

# Push (private; kernels push doubles as update).
python scripts/kaggle_kernel.py push --dir .cache/kernel

# Status / logs (status shows the run log tail).
python scripts/kaggle_kernel.py status
python scripts/kaggle_kernel.py logs

# Download output.
python scripts/kaggle_kernel.py output --path .cache/kernel_out
```

`stage` bakes the cell into `e2e_kernel.py` (replaces the `CELL = None`
sentinel) and writes `kernel-metadata.json` (id `opclown1/smc-e2e-train`,
private, CPU, `enable_internet: false`, `dataset_sources: [opclown1/smc-e2e-ml]`).

Only `ml.train` and `ml.scaling` are allowed cells; `--live`, `--data-root`,
`--funding-root` in cell args are rejected.  The kernel reads the dataset at
`/kaggle/input/.../opclown1/smc-e2e-ml`, sets `BYBIT_DATA_ROOT` /
`BYBIT_FUNDING_ROOT` to the baked parquet, runs the cell as a subprocess, and
writes `/kaggle/working` artifacts + `REPORT.md` (hashes, exit code, no-secret
and no-holdout notes).

## Dry-run

Every subcommand accepts `--dry-run`: it stages/validates locally and prints
the exact `kaggle ...` command it would run instead of contacting Kaggle.
