# Structured prompt 02 — Pre-registered hypotheses

**Task**: propose at most 5 candidate hypotheses for this cycle before reading OOS results.

**Rules**:
- One hypothesis = one causal change (feature, model, gate, cost assumption, purge setting).
- State expected direction, validation-only selection metric, and failure condition.
- Record a variant table with IDs and a multiple-testing budget (Bonferroni/FDR/deflated Sharpe).
- Do not create variants after inspecting OOS outcomes; rejected variants remain in the log.

**Output format**:
| ID | Change | Rationale | Selection metric | Pre-registered pass condition | Status |
|---|---|---|---|---|---|
