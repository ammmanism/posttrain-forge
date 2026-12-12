# ADR-001: DAPO / Dr. GRPO with verifiable rewards over PPO+critic RLHF

Status: Accepted (PR #3)

## Context

Classical RLHF needs a learned reward model and a value critic — two extra
models to train, stabilize, and serve, plus reward-model overoptimization risk.
For math/code tasks we instead have **deterministic verifiable rewards**
(exact answer checking, sandboxed unit tests), so group-relative advantages
from sampled rollouts are sufficient and unbiased.

## Decision

- Adopt the GRPO family with variants GRPO / Dr. GRPO / DAPO:
  - **Dr. GRPO debiasing**: advantages `r_i - mean(r_group)` without dividing
    by group std (removes difficulty/length bias from noisy std estimates).
  - **Token-level loss**: average over all completion tokens, not per-sequence
    means (removes length bias).
  - **Clip-higher** (DAPO): asymmetric PPO clipping `[1-0.20, 1+0.28]` so
    low-probability tokens can rise faster; counters entropy collapse.
  - **Dynamic sampling** (DAPO): filter zero-variance groups (all-0/all-1
    rewards carry no gradient signal).
  - **Schulman k3 KL** estimator `exp(r) - r - 1 >= 0` for a non-negative,
    low-variance KL penalty; and per-step rollout-vs-trainer logp drift
    telemetry to catch inference/trainer divergence early.
- Rewards are verifiable only: exact math (`Fraction`-normalized boxed
  answers) and unit tests executed in an isolated `-I` subprocess after AST
  import screening (never `eval`/`exec` in the host process).

## Consequences

- No critic or reward model to train/serve; training signal quality is bounded
  by verifier coverage. Rollouts are the dominant cost (mitigated by dynamic
  sampling). See `docs/math_foundations.md` §5 for derivations.
