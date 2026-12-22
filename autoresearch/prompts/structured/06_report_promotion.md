# Structured prompt 06 — Report, promotion and rollback

**Task**: write the cycle report and a conservative decision.

**Report sections**:
1. Version and change summary (features count, split, purge/embargo, costs, hypotheses tested).
2. Per-slice IS/OOS table: net EV, PnL, PF, Sharpe, Calmar, max DD, win rate (diagnostic), LCB.
3. Ablation + Monte Carlo + Credal-style audit verdict.
4. Gate result: `gate_pass` and blockers.
5. Residual overfitting risk and data gaps.
6. Decision: keep research-only / archive / needs forward validation.
7. Next single concrete step.

**Promotion rule**: no automatic live promotion. Require all OOS gates + demo/shadow forward validation ≥4–8 weeks and ≥100 trades + manual approval + rollback plan. If anything fails, preserve prior frozen version and log rollback.
