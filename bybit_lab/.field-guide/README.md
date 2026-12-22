# Field guide (surprises only)

Append-only list of non-obvious environment quirks and failed approaches learned by herd-dispatch workers.

- 2026-12-22: `herdr` external CLI workers (kind `opencode`, kind `pi`) were unusable on this host: opencode default model returned "Access to model denied"; pi returned HTTP 429 "Token Plan 用量上限" for all minimax-cn models. Re-dispatch those tasks as `omp`.
- 2026-12-22: Herdr server restart/shutdown kills all live worker panes/agents, but git worktrees under `.herd-dispatch/worktrees/` and shared `artifacts/` survive. Resume workers with `herd-dispatch assign --cwd <existing worktree> --name <newname>` instead of creating a fresh worktree, and preserve `git status` uncommitted partial files.
- 2026-12-22: `herd-dispatch assign --cwd <worktree>` writes the job index under `<worktree>/.herd-dispatch/index.json`; `watch`/`collect` must be called with the same `--cwd` or they report `no recorded job named`.
- 2026-12-22: omp TUI can receive a herdr prompt as a pending `txt #1` attachment without submitting (delivery unconfirmed, status idle). Sending logical `enter` via `herdr agent send-keys <name> enter` submits the already-delivered text; do not resend the prompt.
- 2026-12-22: `SGDClassifier` is sensitive to training-row order even with fixed `random_state`; two workers with identical row counts but different assembly order (symbol-major vs window-major) produced materially different gates. Canonical sort by `(feature_ts_ms, symbol_rank)` plus `shuffle=False` makes refits reproducible; audit recomputed the hashes and matched all 20 cells.
- 2026-12-22: opencode/pi probe retried: opencode still returned "Access to model denied"; pi still returned HTTP 429 Token Plan quota for all minimax-cn models. Use omp workers.
