# posttrain-forge

[![CI](https://github.com/ammmanism/posttrain-forge/actions/workflows/ci.yml/badge.svg)](https://github.com/ammmanism/posttrain-forge/actions/workflows/ci.yml)

Post-training, verifiable-RL (RLVR), and model-routing platform for open
language models: SFT / LoRA / QLoRA fine-tuning, sandboxed code-reward RL,
and a learned router, all tracked with MLflow and gated by reproducible
benchmarks.

> **No CSV, No Claim:** every metric and figure published here must be backed
> by a committed CSV/JSON manifest under `benchmarks/results/` and passes
> `scripts/check_claims.py` in CI. Until a benchmark run is committed, this
> README makes no performance claims.

## Architecture

```mermaid
flowchart LR
    subgraph data["Data"]
        D[Curated datasets<br/>synthetic + real]
    end
    subgraph train["Post-training"]
        SFT[SFT / LoRA / QLoRA]
        RL[RLVR<br/>sandboxed code rewards]
        RT[Router training<br/>LightGBM]
    end
    subgraph eval["Evaluation & gates"]
        EV[Eval harness]
        SB[Sandbox: isolated -I subprocess<br/>AST screening + timeout]
        GATE{Claim gate<br/>check_claims.py}
    end
    D --> SFT --> EV
    D --> RL --> SB --> EV
    EV --> RT --> GATE
    GATE -->|CSV/JSON manifests only| M[(benchmarks/results/)]
    M --> README[README claims]
```

Training and eval are device-explicit (`--device cpu|cuda`): CI runs tiny
synthetic workloads deterministically on CPU in under 60 seconds, while full
runs target GPU (`A100`/`T4`) via the `[cuda]` extra.

## Quickstart

```bash
python -m pip install -e ".[dev]"        # dev tools + package (no heavy deps)
python -m pip install -e ".[cuda,dev]"   # full GPU stack (peft, transformers, ...)
posttrain-forge --version
posttrain-forge train-sft --device cpu   # stub in the scaffold release
```

## Development

```bash
make setup lint typecheck test check-claims   # or the underlying commands:
ruff check .
ruff format --check .
mypy src/
pytest -v
python scripts/check_claims.py
```

See `AGENTS.md` for the binding engineering contracts (branch/PR protocol,
"No CSV, No Claim", CPU-safe CI invariant, sandbox safety law) and
`.github/PULL_REQUEST_TEMPLATE.md` for the PR checklist.

## LoRA vs. NF4 QLoRA ablation (tiny CPU smoke)

<!-- CLAIM: file=benchmarks/results/lora_vs_qlora.csv -->
<!-- CLAIM: file=assets/lora_vs_qlora_tradeoff.png -->

![LoRA vs NF4 QLoRA tradeoff](assets/lora_vs_qlora_tradeoff.png)

These numbers come from a seeded tiny-model CPU smoke run (12 steps,
`--tiny`) on random tokens — loss near `ln(vocab)` is expected; this verifies
parameter/memory accounting and training plumbing, **not** model quality.
Backing manifest: `benchmarks/results/lora_vs_qlora.csv`
(`git_sha` in the CSV is the code state the run was generated from).

| method | trainable_params | trainable_pct | peak_memory_mb | tokens_per_sec | final_eval_loss | eval_perplexity |
|---|---:|---:|---:|---:|---:|---:|
| full_sft | 115072 | 100.0 | 0.4702 | 314.73 | 5.584186 | 266.1835 |
| lora_r8 | 19424 | 14.4421 | 0.5443 | 3680.12 | 5.573275 | 263.2949 |
| lora_r16 | 38848 | 25.2391 | 0.6184 | 3438.85 | 5.578236 | 264.6045 |
| qlora_nf4_r16 | 38848 | 24.7856 | 0.3456 | 2554.44 | 5.581938 | 265.5858 |

Regenerate with `python -m posttrain_forge.training.lora_qlora --tiny` and
`python scripts/plot_lora_qlora.py`, then `python scripts/check_claims.py`.

## GRPO-family RLVR smoke (DAPO variant)

<!-- CLAIM: file=benchmarks/results/grpo_dpo_runs.csv -->
<!-- CLAIM: file=assets/grpo_dpo_dapo_curves.png -->

![GRPO DPO DAPO curves](assets/grpo_dpo_dapo_curves.png)

Seeded tiny-CPU smoke (15 steps, group size 8, digit-answer task, candidate
tokens restricted to digits + end marker). Drift is exactly 0 because rollout
and trainer share one engine in this harness; with a separate rollout engine
it measures their log-prob divergence. Backing manifest:
`benchmarks/results/grpo_dpo_runs.csv`.

| step | mean_reward | kl_divergence | policy_entropy | filtered_group_ratio | drift_max |
|---:|---:|---:|---:|---:|---:|
| 0 | 0.09375 | 0.0 | 5.55136 | 0.0 | 0.0 |
| 14 | 0.5625 | 2.835346 | 5.178935 | 0.0 | 0.0 |

Regenerate with `python -m posttrain_forge.rl.grpo --smoke` and
`python scripts/plot_rl_curves.py`, then `python scripts/check_claims.py`.

## Calibrated query-complexity router (LightGBM + SHAP + calibration + OPE)

<!-- CLAIM: file=benchmarks/results/router_cv_calibration.csv -->
<!-- CLAIM: file=benchmarks/results/router_calibration_methods.csv -->
<!-- CLAIM: file=benchmarks/results/router_ope_frontier.csv -->
<!-- CLAIM: file=assets/router_shap_calibration.png -->

![Router SHAP calibration](assets/router_shap_calibration.png)

Stratified 5-fold CV on the seeded 2,500-query synthetic corpus
(`benchmarks/data/build_router_dataset.py`); features (TF-IDF+SVD) fitted
strictly inside each training fold. Backing manifests:
`benchmarks/results/router_cv_calibration.csv`,
`router_calibration_methods.csv`, `router_ope_frontier.csv`.

| model_family | roc_auc | pr_auc | brier_raw | brier_calibrated | ece_raw | ece_calibrated | p99_latency_ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| logreg | 0.801393 | 0.877810 | 0.160516 | 0.159657 | 0.004578 | 0.0 | 0.0022 |
| lightgbm | 0.802185 | 0.881904 | 0.169527 | 0.160535 | 0.058138 | 0.0 | 0.0251 |
| histgbm_xgb | 0.804776 | 0.881848 | 0.163539 | 0.159452 | 0.034686 | 0.0 | 0.0164 |

OPE baselines (USD per 1,000 queries @ accuracy): `always_frontier`
1264.14 @ 93.72%, `always_small` 12.65 @ 36.76%, `length_heuristic`
12.65 @ 36.76%; the calibrated router sweeps the Pareto between them
(tau 0.10..0.95). Regenerate with
`python benchmarks/data/build_router_dataset.py`,
`python -m posttrain_forge.router.train_router`,
`python -m posttrain_forge.router.ope`,
`python scripts/plot_router.py`, then `python scripts/check_claims.py`.

## Statistical promotion gate (MLflow 3 @champion)

<!-- CLAIM: file=benchmarks/results/promotion_gate.csv -->
<!-- CLAIM: file=assets/promotion_gate_report.png -->

![Promotion gate report](assets/promotion_gate_report.png)

Paired bootstrap (10,000 resamples) + exact McNemar gate on a seeded
synthetic genuine-win demo (n=200 paired outcomes). Backing manifest:
`benchmarks/results/promotion_gate.csv`. All four invariants must pass
(delta>0 with CI-low>0, McNemar p<0.05, JSON validity non-regressing,
candidate P99 <= SLO) or the challenger is tagged FAILED and `@champion`
is untouched; `python -m posttrain_forge.eval.promote rollback` restores
`@previous`.

| n | baseline Pass@1 % | candidate Pass@1 % | delta | 95% CI | McNemar p | candidate P99 ms | SLO ms | decision |
|---:|---:|---:|---:|---|---:|---:|---:|---|
| 200 | 55.0 | 70.0 | 0.15 | [0.07, 0.23] | 0.00044 | 180.0 | 500.0 | APPROVED |

Regenerate with `python -m posttrain_forge.eval.promote demo` and
`python scripts/plot_gate.py`, then `python scripts/check_claims.py`.

## License

MIT — see `LICENSE`.
