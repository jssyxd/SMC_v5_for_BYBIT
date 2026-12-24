# E2E v1 implementation spec (frozen contracts for parallel agents)

Branch: `e2e-v1` = clean-v1 (`fb70996`) + `bybit_lab/automation` sync from
`automation/deterministic-research-loop` (`21373e9`).  See
`docs/research_inputs/SCOUT_SYNTHESIS.md` for verified repo/VPS/Kaggle facts.

## Decisions (from the 4-role review)

1. **Hook**: E2E policy plugs into the frozen SMC execution state machine via
   `SMCBacktester.run(signal_fn=...)`.  `signal_fn(symbol, i, ts_ms, backtester)
   -> (direction, priority, sl_dist, atr_sig) | None`.  It bypasses the SMC
   score/Dirichlet gate; sizing, limit entry (t+1..t+3), SL/TP1/TP2, policy-A
   fallback, cooldown and portfolio cap stay frozen.  `priority > 0` drives the
   batch portfolio weight `priority / sum(priorities)`.
2. **No new target-weight env in v1**.  Learned exits + target positions +
   RSSM/DreamerV3 are v2.  v1 baselines: B0 frozen SMC (signal_fn=None),
   B1 LightGBM meta-label (existing `port_strategy`), B2 neural E2E policy.
3. **E2E v1 model**: supervised direct-signal policy.  For every causal bar and
   symbol, predict both directions from a causal context window:
   - win probability `p(win | long)`, `p(win | short)`
   - expected net R `E[R_net | long]`, `E[R_net | short]`
   Loss = weighted BCE(win) + `loss_reg_weight` * Huber(clipped net R).
   Inference: choose the direction with the higher predicted net R; abstain if
   `max(E[R_net]) <= ev_threshold` or win prob < `min_prob`.  `priority =
   100 * sigmoid(logit_chosen)`, strictly positive.  `sl_dist =
   max(1.5*ATR14, 0.005*close)`, `atr_sig = ATR14`.
4. **Labels**: per-bar per-direction triple-barrier outcome using frozen v5
   geometry.  Mirror the *simulator/live* path: limit entry, SL conservative,
   TP1 30% maker, TP2 70% **market** (taker + slippage), TP1 fallback policy A,
   **no 96-bar timeout** (matches SMCBacktester).  Add funding cost from the
   Bybit funding lake; mark `funding_complete=False` if the holding interval
   lacks settlements.  Labels may only be trained when matured:
   `outcome_close_ms <= cutoff - EMBARGO_MS` and `feature_close_ms <= cutoff -
   PURGE_MS`.
5. **Funding-covered protocol** (`e2e_funded_windows_v1`): funding only starts
   2025-09-10, so all E2E training/eval/scaling is scoped to a funded window
   pack anchored on `D` (Asia/Shanghai, T = latest closed 15m bar <= D 10:30):
   - `W_4 [D-460, D-330)` weight 0.10
   - `W_3 [D-330, D-210)` weight 0.25
   - `W_2 [D-210, D-120)` weight 0.50
   - `W_1 [D-120, D-32)` weight 1.00
   - `VALIDATION [D-32, D-3)` weight 0 (selection only)
   - `HOLDOUT [D-2, T]` weight 0 (one frozen evaluation only)
   Each weighted window splits 50/50 at its midpoint into IS/OOS eval segments,
   purge/embargo 4 bars on every boundary.  Holdout is never used for
   selection/scaling; scaling sweep uses validation loss + validation-window
   simulation only.
6. **Fixes along the E2E path** (do not change clean-v1 baseline files):
   labels include funding; TP2 market matches live; no timeout mismatch;
   raw non-SMC features added so the network is not forced to re-learn SMC.
   Clean-v1's `autoresearch/` and `bybit_lab/` remain untouched (except new
   files under `ml/`, `kaggle/`, `scripts/`, `docs/`, tests).
7. **No promotion in v1** unless all gates pass; expected verdict is
   REJECT/ABSTAIN and `active` pointer stays null.  Demo only; fail-closed;
   no secrets in repo.
8. **Infra**: workstation owns Kaggle dataset/kernel push/poll/output
   (`KAGGLE_API_TOKEN`, owner `opclown1`); VPS (1 vCPU/1GB/874MB free, no
   Kaggle CLI) owns data sync, independent evaluation and immutable registry.
   Running VPS services are not touched.

## Module ownership and interfaces

### Agent A — data layer (no torch)
- `ml/windows_e2e.py`: `funded_pack_windows(t_close_ms, funding_start_ms,
  cycle_date=None) -> dict` (same shape as `autoresearch.windows.pack_windows`,
  plus `funding_start_ms`); `weighted_window_list(pack)`;
  `validation_window(pack)`; `fold_definitions(pack) -> list[dict]` where each
  fold has `stage, split, fold_cutoff_ms, eval_start_ms, eval_end_ms,
  window_start_ms, window_end_ms, weight`; IS/OOS eval ranges trim
  `PURGE_MS` at the midpoint; `HOLDOUT` cutoff = holdout start.
- `ml/features.py`: `FEATURE_NAMES` tuple; `build_feature_panel(frames,
  funding=None, symbols=None, extra_frames=None) -> FeaturePanel`;
  `load_panel(data_root=None, funding_root=None, symbols=None) -> FeaturePanel`;
  `panel_manifest(...)`.  All features strictly causal at close_ms; add raw
  non-SMC features + cross-sectional ranks + funding + time-of-day; 1h/4h
  trend as-of merge if available.  `valid[t]` requires warmup.
- `ml/labels.py`: `build_trade_labels(panel, spec=None, tp2_fill_mode='market',
  include_funding=True, max_hold_bars=0) -> LabelSet`; per-bar direction
  `[long, short]` outcome arrays; funding cost from funding events; label
  frequency/uniqueness from overlapping outcome intervals; manifest.
- `ml/tests/test_data_layer.py`.

### Agent B — model + training (torch)
- `ml/models.py`: `DualHead` outputs `[B,4]` = `(logit_long, logit_short,
  er_long, er_short)`; `MLPPolicy`, `TCNPolicy`, `TransformerPolicy` (optional),
  `build_model(cfg)`; `count_parameters`; `predict_windows(model, panel,
  indices, context_len, device='cpu') -> np.ndarray [N,4]`.
- `ml/dataset.py`: sample index builder from `LabelSet`/`FeaturePanel` with
  maturity + window weights + uniqueness; torch Dataset (lazy context gather)
  and weighted batch sampling.
- `ml/train.py`: fold training (`fit_fold(cfg, panel, labels, folds, fold,
  ...)`), deterministic seeding (`torch.manual_seed`, threads=1), loss,
  validation loss, artifact save (`model.pt`, `config.json`, `manifest.json`,
  `metrics.json`), CLI `python -m ml.train --fold ... --out ...`.
- `ml/tests/test_model.py` (synthetic + tiny real-data smoke).

### Agent C — evaluation + scaling
- `ml/gates.py`: `gate_checks(stage_rows, oos_rows, funding_coverage)` mirroring
  `stage_training._gates`; `summarize`/bootstrap reuse `autoresearch` helpers.
- `ml/evaluate.py`: `build_signal_fn(predictions, panel, cfg)`; `run_segment`;
  `run_folds(model_or_fit_fn, ...)` producing `summary.json`, trades CSVs,
  `holdout_trades.csv`, `report.md`; B0 baseline via `signal_fn=None`; B1 via
  existing `port_strategy.build_signal_fn` or clean-v1 `stage_training` reuse.
- `ml/scaling.py`: matrix generator (axes: model_size hidden/layers, data
  fraction chronological prefix of funded IS span, compute steps, market subset
  BTC / BTC+ETH / BTC+ETH+BNB, seeds >=3); `run_matrix` validation-only;
  `fit_power_law(L, N)`; `analyze` -> `scaling_report.json`; CLI.
- `ml/tests/test_eval.py`.

### Agent D — registry + inference + Kaggle
- `ml/registry.py`: immutable version dir publish/verify/activate/rollback,
  sha256 manifest, atomic active pointer, size cap; fail-closed.
- `ml/infer.py`: load artifact + manifest verify; latest-bar decision JSON;
  risk guard (leverage 3, risk 1%, max 3 concurrent, demo-only guard); no order
  placement.
- `ml/ledger.py`: SQLite experiment ledger (runs, trials, decisions).
- `scripts/kaggle_dataset.py`, `scripts/kaggle_kernel.py`, `kaggle/` templates
  (`kernel-metadata.json`, `e2e_kernel.py`): build private dataset dir (3 syms
  15m + funding + code + manifest, no secrets), push/create/version, push
  kernel, poll, download output; `--dry-run`; token from env
  `KAGGLE_API_TOKEN`; owner `opclown1`.
- `ml/tests/test_registry_kaggle.py`.

## Definition of done for E2E v1 foundation
1. Data layer builds funded panel/labels on real lake; causality + maturity
   tests pass.
2. B2 trains deterministically on a small funded slice and evaluates through
   `SMCBacktester`; gates produce a verdict; no holdout leak.
3. Scaling law runs >=1 axis x >=3 levels x >=2 seeds on validation metrics
   and fits a power law.
4. Registry publish/verify/activate/rollback works with tamper rejection;
   inference adapter emits a valid signal contract with risk guard.
5. Kaggle dataset/kernel builder dry-run passes; real push only if token/quota
   available.
6. Existing clean-v1 tests still pass; docs record design + agent discussion.
