# ADR-003: MLflow 3 registry aliases + statistical gates for promotion

Status: Accepted (PR #5)

## Context

MLflow 2.x "stages" (`Staging`/`Production`) are a single global pointer with
no audit semantics. We need a promotion process where a candidate model can
only become `@champion` by passing pre-registered statistical invariants,
with a one-command rollback and a written audit trail.

## Decision

- Use **MLflow 3 aliases** (`@challenger`, `@champion`, `@previous`) — never
  legacy stages. Registration writes audit tags (`pre_deploy_checks`,
  `mcnemar_p`, `bootstrap_ci_low`, `git_sha`) on the candidate version.
- Promotion requires ALL FOUR invariants, computed on paired per-example
  outcomes: (1) accuracy delta > 0 with paired-bootstrap 95% CI lower bound
  > 0 (10,000 resamples, fixed seed); (2) exact two-sided McNemar p < 0.05;
  (3) JSON-schema validity does not regress; (4) candidate P99 latency
  within SLO. Any failure tags the challenger `FAILED`, leaves `@champion`
  untouched, appends a REJECTED audit row, and exits non-zero.
- Rollback is a single alias swap (`@champion` ← `@previous`) with its own
  audit row and tags — no registry edits by hand.

## Consequences

- Noisy "wins" and latency regressions cannot reach production by accident;
  every decision (approve/reject/rollback) is reproducible from the audit CSV.
  The gate's Python entry point (`evaluate_promotion_gate`) is pure and
  unit-testable without a registry; registry effects are covered by tests on
  a local file-store registry.
