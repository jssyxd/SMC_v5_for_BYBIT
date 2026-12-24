# SMC → E2E v1 architecture decision record (2026-12-24)

Status: accepted for implementation on branch `e2e-v1`
(`clean-v1 fb70996` + `bybit_lab/automation` from
`automation/deterministic-research-loop 21373e9`).

This record aggregates: 4 read-only slice scouts (data/protocol, strategy/execution,
runtime/VPS, resources/cloud), a 4-role review panel (architect, red-team skeptic,
cloud/VPS planner, ML method researcher), and the user's ChatGPT plan
("training method / pass gates / E2E / scaling law"). Full scout facts are in
`docs/research_inputs/SCOUT_SYNTHESIS.md`; the frozen implementation contract is
`docs/E2E_V1_SPEC.md`.

## 1. Starting facts (verified)

- clean-v1 is a 3-symbol (BTC/ETH/BNB) 15m Bybit USDT-perp SMC v5 system:
  frozen signal geometry + LightGBM triple-barrier meta-label (v27), NautilusTrader
  live/demo execution, SQLite/state ledger and a read-only dashboard.
- Baseline is **NO-GO**: clean-v1 `stage_artifacts/summary.json` OOS 3,416 trades,
  EV −8.36 USDT, PF 0.932, maxDD 35.5%, gate FAIL; sealed-12m VPS run EV −0.69,
  PF 0.852. 0/5 natural-year gates, Monte Carlo P(net≤0) ≥ 99.75%.
- `autoresearch/windows.py` pack protocol: W_25y..W_m1 weights
  `0.02/0.05/0.10/0.50/1.00`, VALIDATION weight 0, HOLDOUT `[D-2, T]` weight 0,
  purge/embargo 4 bars, label maturity `outcome_close_ms <= cutoff-4 bars`.
- **Funding blocker (resolved on 2026-12-25)**: the funding lake only started
  2025-09-10 (~470 days), so W_25y/W_2y had no funding and the gated runs
  flagged 306/3,416 rounds `INVALID_COSTS` → `funding_costs_valid=false`,
  i.e. no candidate could ever pass.  `scripts/backfill_funding.py` now pulls
  the complete Bybit settlement history (2021-12-21.., 5,490 settlements per
  symbol, 0 gaps) into the local and the VPS lake, and `ml/windows_full.py`
  re-enables the clean-v1 pack geometry behind a fail-closed funding
  precondition.
- **Execution mismatch**: meta-label uses 96-bar timeout and limit TP2, while
  `SMCBacktester` has no timeout and live closes TP2 as market. Labels and live
  were not the same trade.
- Legacy daily runtime (`/opt/smc-auto`, W:/tmpSMC_BYBIT_GROK_AUTOresearch/daily_cycle)
  runs an LLM (`omp`) daily to edit `port_strategy.py`; last run NO_CHANGE
  (614 s agent, H01 rejected, funding INVALID). It is heavy and unstable.
- VPS: 1 vCPU, ~967 MB RAM, 2 GB swap, **874 MB free disk**, no GPU, no Kaggle CLI.
  Existing demo strategy + snapshot server are live and must not be disturbed.
- Kaggle: only `KAGGLE_API_TOKEN` (owner `opclown1`) works; existing 42 MB lake
  dataset and a 41 s CPU kernel exist; 30 h/week GPU quota unused. HF tokens 401.
  GitHub token and Bybit Demo key valid. No proxy needed.

## 2. Panel verdicts and must-fixes

| Role | Verdict | Key points |
|---|---|---|
| E2E Architect | APPROVE with narrowed v1 | Plug policy into frozen `SMCBacktester` via `signal_fn`; no new env in v1; B0/B1/B2 now, B3 (RSSM/Dreamer) and learned exits in v2; scope alpha eval to funded span; no champion in v1 |
| Red-team skeptic | PLAN AS SPECIFIED WOULD BE MEANINGLESS | Funding gate unsatisfiable; labels exclude funding; TP2 limit vs live market; 96-bar timeout mismatch; cross-sectional features undefined for single-symbol scaling arm; multiple-testing/seed-axis traps; 2-day holdout is diagnostic only |
| Cloud/VPS planner | APPROVE with two blockers | Workstation owns Kaggle push/poll/output; VPS owns eval/registry (no Kaggle CLI, 874 MB free); keep ledger/views/gatekeeper/registry/systemd; replace LLM research stage with deterministic training; artifact size cap ≤50 MB |
| ML method researcher | E2E v1 = supervised direct-signal policy | Per-direction triple-barrier net-R labels executed through `signal_fn`; deterministic, <1 GPU-hr, emits round rows `summarize`/gates already consume; add raw non-SMC features; defer PPO/DreamerV3 |

Blocking issues resolved in v1 design below:
1. Funding: fail-closed, with **two** protocols — `e2e_funded_windows_v1`
   (460-day span, works with a short funding history) and
   `e2e_full_windows_v1` (clean-v1 pack geometry, enabled once the funding
   backfill closed the gap).  `scripts/e2e_cycle.py --protocol auto` picks
   the full pack when funding covers the lake's first bar.
2. Labels: E2E labels include funding and mirror the live/simulator exit path
   (TP2 market, no timeout, policy-A fallback). clean-v1 files are not modified.
3. Feature set: add raw non-SMC scale-free features (returns, realized vol,
   range/body, vol z, funding, time-of-day, 1h/4h trend, cross-asset relative)
   so the network is not forced to only re-learn SMC.
4. Scaling law: holdout is never used for the sweep; evaluate on validation
   loss + validation-window trades; ≥3 seeds; pre-register matrix; report seed
   spread; fit power law on loss only, empirical curves for OOS metrics.
5. Deployment: registry verifies sha256 + manifest; inference adapter has a
   demo-only guard and independent risk caps; no order placement in v1.


### Measured after implementation (2026-12-24/25 lake)

| Run | Protocol | OOS trades | OOS EV | PF | maxDD | Gates |
|---|---|---|---|---|---|---|
| B0 frozen SMC v5 | funded (460d) | 767 | −56.71 | 0.857 | 46.4% | REJECT |
| B0 frozen SMC v5 | full pack | 3,282 | −10.82 | 0.908 | 45.0% | REJECT |
| B2 E2E policy (TCN h16-l2, 40 steps) | funded (460d) | 1,820 | −32.76 | 0.912 | 35.1% | REJECT |
| B2 E2E policy (TCN h16-l2, 40 steps) | full pack | 5,865 | −5.13 | 0.912 | 35.1% | REJECT |

Reading: the E2E policy trades more often and roughly halves the per-trade
loss relative to the frozen baseline, but the result is still negative, so
the gates reject it and no version is activated.  These runs are smoke-scale
(40 optimizer steps, one seed); the point is that the loop is wired and
honest, not that it has an edge.  The scaling sweep (33 cells over data_size,
model_size and compute, 3 seeds each) shows the validation loss is flat in
data size (alpha ≈ 0.01) and mildly decreasing in model size (alpha ≈ 0.15,
 r² 0.95), i.e. no evidence that more data or more parameters creates
trading value at this scale.

## 3. Chosen E2E v1 design

### Action / hook
Equation: `a_t = π_θ(X_{t-L:t}, P_t)` → `(direction, priority)`.

The policy plugs into the **frozen** SMC execution state machine:

```
signal_fn(symbol, i, ts_ms, backtester) -> (direction, priority, sl_dist, atr_sig) | None
```

- `direction ∈ {-1,+1}`; abstain (`None`) if predicted net R ≤ threshold.
- `priority = 100 * sigmoid(logit_chosen) > 0` feeds the frozen batch portfolio
  weight `priority / sum(priorities)`.
- `sl_dist = max(1.5*ATR14, 0.005*close)`, `atr_sig = ATR14` (frozen v5).
- Sizing, limit entry (valid t+1..t+3, never t), SL/TP1/TP2, TP1 fallback,
  cooldown (3 losses → 48 bars), max 3 concurrent and 1% risk remain frozen.
- B0 = SMC v5 (`signal_fn=None`), B1 = existing LightGBM meta-label
  (`port_strategy`), B2 = neural E2E policy. B3 (RSSM/DreamerV3 + learned
  exits + target-position env) is deferred.

### Model and training
- Predict per bar and symbol: `p(win|long)`, `p(win|short)`,
  `E[R_net|long]`, `E[R_net|short]` from a causal context window
  (default 64 bars; MLP/TCN; Transformer optional).
- Loss: weighted BCE(win) + λ·Huber(clipped net R), weights = recency window
  weight × label uniqueness `1/concurrency`.
- Deterministic CPU training (`threads=1`, fixed seed, grad clip 1.0); artifact
  contains `model.pt`, `config.json`, `manifest.json`, `metrics.json`.
- Forward path: fit on weighted windows matured before fold cutoff; evaluate
  IS/OOS segments with 4-bar purge/embargo; holdout evaluated once for a frozen
  candidate only.

### Funded window protocol (`e2e_funded_windows_v1`)
Anchored on `D` Asia/Shanghai; `T` = latest fully closed 15m bar ≤ D 10:30 local:

| Window | Range | Weight | Use |
|---|---|---|---|
| W_4 | [D-460, D-330) | 0.10 | train |
| W_3 | [D-330, D-210) | 0.25 | train |
| W_2 | [D-210, D-120) | 0.50 | train |
| W_1 | [D-120, D-32) | 1.00 | train |
| VALIDATION | [D-32, D-3) | 0 | selection only |
| HOLDOUT | [D-2, T] | 0 | one frozen final test |

Window start must be ≥ funding lake start; otherwise fail closed. Each weighted
window splits 50/50 at its midpoint into IS/OOS eval segments with 4-bar
purge/embargo. Clean-v1's `autoresearch/windows.py` is untouched.

### Gates (unchanged contract, split by level)
- Data/code (L0): schema, no gaps/dups, causal features, label maturity,
  purge/embargo, trade reload/recompute, sha256 manifest.
- Research (L1): OOS trades ≥ 40, block5d bootstrap EV LCB > 0, PF > 1.2,
  maxDD ≤ 20%, Sharpe > 0, all weighted stages OOS EV > 0, month clusters ≥ 6,
  month-cluster LCB > 0, funding costs valid.
- Robustness (L2): per-asset/per-regime metrics, slippage sensitivity,
  Monte Carlo, parameter/data perturbations — diagnostic in v1.
- Demo (L3): ≥90 days forward observation, reconciliation, order/fill
  attribution, weekly dashboard review — not started in v1.
- Release (L4): manual approval only; never automatic.

### Scaling law
- Axes: model size (hidden/layers), data size (chronological prefix of funded
  training span), compute (optimizer steps), market subset
  (`BTC`, `BTC+ETH`, `BTC+ETH+BNB`), seeds ≥ 3.
- Record: params, bars, samples, steps, seed, CPU/GPU-hours, train/val loss,
  OOS/validation Sharpe, net PnL, maxDD, turnover, cost, trades, config hash,
  dataset hash.
- Fit loss power law `L(N,D,C) = L∞ + aN^-α + bD^-β + cC^-γ` (univariate first);
  report empirical curves for trading metrics, not assumed power laws.
- Single-symbol arms use zeroed cross-sectional features and are labelled with
  their feature schema (dependency on market subset is disclosed).

## 4. System architecture

```
Data plane       Bybit V5 public API -> VPS incremental sync (15m + funding)
                 -> governed parquet lake -> validation -> manifest sha256
                 -> workstation builds private Kaggle dataset (code + lake)
Evolution plane  Kaggle script kernel: train B0/B1/B2 + scaling matrix
                 -> model artifact + summary + gate report (hashed)
                 -> workstation downloads -> VPS inbox
                 -> independent recompute + gatekeeper + immutable registry
Execution plane  VPS inference (model loaded once) -> action adapter
                 -> independent Risk Engine (3x/1% /3 concurrent/DD breaker)
                 -> existing NautilusTrader Bybit Demo order state machine
                 -> dashboard / ledger monitoring (no LLM in daily loop)
```

```mermaid
flowchart LR
  A[Bybit public API] --> B[VPS sync 15m/funding]
  B --> C[Governed parquet + manifest]
  C --> D[Kaggle private dataset]
  D --> E[Kaggle kernel: train/scale]
  E --> F[Artifact + gate report hashes]
  F --> G[VPS independent recompute + registry]
  G -->|PASS + manual approval| H[Nautilus Bybit Demo]
  G -->|REJECT/ABSTAIN| I[Ledger + dashboard]
```

### Module map
- `ml/windows_e2e.py` funded windows/folds
- `ml/features.py` causal feature panel + manifest
- `ml/labels.py` per-direction triple-barrier net-R labels (funding, market TP2)
- `ml/dataset.py`, `ml/models.py`, `ml/train.py` policy model + fold training
- `ml/gates.py`, `ml/evaluate.py` segment/fold evaluation and gates
- `ml/scaling.py` matrix generation, validation-only runs, power-law analysis
- `ml/registry.py`, `ml/infer.py`, `ml/ledger.py` artifact registry, inference adapter, ledger
- `scripts/kaggle_dataset.py`, `scripts/kaggle_kernel.py`, `kaggle/` Kaggle packaging
- `bybit_lab/automation/sync_bybit_ohlcv.py` deterministic 15m OHLCV sync (existing);
  funding/mark sync extension is a follow-up.

## 5. Roadmap (user plan → milestones)

1. **M1 — delivered on this branch**: data layer (causal 41-feature panel,
   per-direction triple-barrier labels with funding), both window protocols,
   causal threshold selection, neural policy (MLP/TCN/Transformer), frozen-gate
   evaluation, scaling sweep with power-law fit, immutable registry, demo-only
   inference adapter, SQLite ledger, deterministic cycle runner, Kaggle
   dataset/kernel packaging (published and run end to end), funding backfill.
   No promotion: gates REJECT and the active pointer stays null.
2. **M2**: LightGBM meta-label (B1) re-wired through the same protocol for a
   like-for-like comparison against B0/B2; champion/challenger comparison on
   the full pack; replace the VPS LLM research stage with the deterministic
   cycle (keeping ledger/views/gatekeeper/registry/systemd).
3. **M3**: offline-RL experiments with realistic fills/funding on top of the
   same environment; larger training budgets on Kaggle GPU; a real scaling
   matrix (≥3 seeds × 4 levels per axis) as the recorded evidence.
4. **M4**: RSSM/DreamerV3 world model + learned exits/target positions →
   Demo forward observation (≥90 days) → manual release (L4).

## 6. Non-goals / v2
- No automatic live promotion; no live API keys on Kaggle or in the research
  tree; Demo only.
- No RSSM/DreamerV3 world model, no learned exits, no target-position
  environment in v1 (see section 3 and `docs/E2E_V1_SPEC.md`).
- No large LLM loop in the daily path; optional low-frequency review only.
- No claim of alpha: E2E v1 is a measurement/research instrument. Expected
  verdict on current data is REJECT/ABSTAIN until validated.
