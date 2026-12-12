# ADR-002: Calibrated LightGBM router instead of an LLM router

Status: Accepted (PR #4)

## Context

Routing (small checkpoint vs frontier model) decides cost and quality on every
request. An LLM-based router would add per-request latency, cost, and another
non-deterministic decision surface to the serving path — the opposite of what
a routing layer should be. Classical ML on prompt features is ~1ms, free at
inference, and fully reproducible.

## Decision

- Route with a **calibrated gradient-boosted classifier** (LightGBM, with
  XGBoost/HistGBM fallback and a logistic-regression baseline) over leak-free
  features: structural signals (fences, math density, entropy, JSON/multi-hop
  flags) + TF-IDF→SVD semantics fitted strictly inside each CV train fold.
- Compare families under Stratified 5-fold CV; calibrate probabilities
  out-of-fold (isotonic preferred, Platt alternative) and report ECE/Brier
  before and after. Isotonic calibration drove ECE to 0.0 on the synthetic
  corpus while preserving (slightly improving) ROC-AUC.
- Explain decisions with exact SHAP `TreeExplainer` top-3 drivers, and set the
  escalation threshold by an offline cost/accuracy Pareto sweep (OPE), not by
  hand-tuning on intuition.

## Consequences

- Routing is deterministic, sub-ms, and auditable per prompt. The router is
  only as good as its labeled corpus; threshold changes are policy changes
  that belong in the OPE sweep + promotion gate, not in ad-hoc edits.
