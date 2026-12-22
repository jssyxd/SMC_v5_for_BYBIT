# Structured prompt 05 — Monte Carlo + Credal-style audit

**Task**: stress-test the frozen candidate without re-selection.

**Monte Carlo**:
- 5-day block bootstrap and monthly-cluster bootstrap (95% CI lower bound on net EV);
- IID / symbol-permutation / day-block sensitivity when sample allows;
- compounding equity and ruin probability where relevant;
- report cluster count and bootstrap seed.

**Credal-style audit**:
- list executable checks: causality, purge/embargo boundaries, label maturity, cost/funding inclusion, data provenance, parameter-selection provenance, leakage diagnostics;
- give verdict: PASS / FAIL / ABSTAIN with reasons;
- explicitly state residual overfitting risk, multiple-testing correction, and missing-data gaps (e.g., post-2026-11-01 funding, spread/queue);
- never claim statistical proof beyond the evidence; abstain if checks are incomplete.
