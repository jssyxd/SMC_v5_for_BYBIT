# E2E v1 research stack (`ml/`)

Deterministic, LLM-free end-to-end research loop for the SMC v5 Bybit
baseline.  It reuses the frozen clean-v1 machinery (causal features, SMC
execution simulator, cost/funding overlay, window/purge/gate contract) and
adds a learned direct-signal policy, a scaling-law sweep, an immutable model
registry and a demo-only inference adapter.

Design record: `docs/E2E_ARCHITECTURE.md` (panel decisions and must-fixes).
Frozen implementation contract: `docs/E2E_V1_SPEC.md`.

## Modules

| Module | Role |
|---|---|
| `ml/contracts.py` | Frozen constants, `EntryAction`, `FeaturePanel`, `LabelSet` |
| `ml/config.py` | `E2EConfig` (typed, hashed) |
| `ml/windows_e2e.py` | `e2e_funded_windows_v1`: funded window pack + fold definitions |
| `ml/features.py` | Causal 41-feature panel (SMC + raw market + funding + HTF + cross-sectional), manifest hashing |
| `ml/labels.py` | Per-direction triple-barrier net-R labels (funding, TP2 market, no timeout) |
| `ml/selection.py` | Causal abstention-threshold selection on the pre-cutoff validation tail |
| `ml/models.py` | `MLPPolicy` / `TCNPolicy` / `TransformerPolicy` → `[B,4]` = (logit_long, logit_short, E[R|long], E[R|short]) |
| `ml/dataset.py` | Maturity/purge-aware sample selection + causal window gather |
| `ml/train.py` | Fold training, artifacts (`model.pt`, `config.json`, `manifest.json`, `metrics.json`) |
| `ml/gates.py` | Faithful replica of `stage_training._gates` (9 frozen checks) |
| `ml/evaluate.py` | `signal_fn` contract, segment/fold runners, summary + report |
| `ml/scaling.py` | Validation-only scaling matrix + power-law fit/analysis |
| `ml/registry.py` | Immutable registry, sha256 manifests, atomic activation, rollback |
| `ml/infer.py` | Demo-only decision adapter with risk guard (never places orders) |
| `ml/ledger.py` | SQLite WAL experiment ledger |

## Running it

```bash
export BYBIT_DATA_ROOT='W:/database/03_governed_lake/v2_parquet_lake/crypto/bybit_perpetuals'
export BYBIT_FUNDING_ROOT='W:/database/03_governed_lake/v2_parquet_lake/crypto/funding_rate_bybit'
export BYBIT_LAB_ROOT="$PWD/bybit_lab"

# 1) funded fold protocol: train -> evaluate -> gates -> register candidates
python scripts/e2e_cycle.py folds --out ml_runs/cycle --steps 200

# 2) validation-only scaling sweep (holdout is never touched)
python scripts/e2e_cycle.py scaling --out ml_runs/scaling --axis data_size \
    --levels 0.25 0.5 0.75 1.0 --seeds 0 1 2

# 3) demo-only inference from a published artifact
BYBIT_DEMO=1 python -m ml.infer --artifact ml_runs/registry/<version> \
    --out ml_runs/decisions.jsonl

# 4) registry + ledger snapshot
python scripts/e2e_cycle.py status --registry ml_runs/registry \
    --db ml_runs/ledger.sqlite3
```

## Protocol rules that the code enforces

- Only labels matured at or before `cutoff - 4 bars` enter a fit; every
  window boundary is trimmed by the 4-bar purge/embargo.
- The abstention threshold is chosen on the causal validation tail that ends
  at the fold cutoff — never on the evaluated segment.
- Funding must cover every evaluated round, otherwise the run is
  `INVALID_COSTS` and the gate fails.
- HOLDOUT is excluded from the OOS gate pool and from the scaling sweep.
- `ml.gates.gate_checks` is asserted to be identical to
  `autoresearch.stage_training._gates` in the test suite.
- Inference refuses to run outside demo mode (unless `E2E_ALLOW_LIVE=1`) and
  never places orders; the registry never activates a version on its own.

## Tests

```bash
C:/Users/da/smc-e2e-venv/Scripts/python.exe -m pytest ml/tests -q
```

Torch lives in a separate venv on this workstation
(`C:/Users/da/smc-e2e-venv`, torch 2.9.1+cpu) because the Windows wheel does
not install into the system interpreter cleanly.
