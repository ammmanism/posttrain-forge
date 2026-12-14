# posttrain-forge

[![CI](https://github.com/ammmanism/posttrain-forge/actions/workflows/ci.yml/badge.svg)](https://github.com/ammmanism/posttrain-forge/actions/workflows/ci.yml)
[![Coverage](https://img.shields.io/badge/tests-106%20passed-brightgreen)](https://github.com/ammmanism/posttrain-forge/actions/workflows/ci.yml)
[![Helm](https://img.shields.io/badge/Helm%20v3-kubeconform%20strict-blue)](infra/helm/posttrain-forge)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ammmanism/posttrain-forge/blob/main/notebooks/run_a100_posttrain_suite.ipynb)
[![GHCR](https://img.shields.io/badge/GHCR-ghcr.io%2Fammmanism%2Fposttrain--forge-blue)](https://github.com/ammmanism/posttrain-forge/pkgs/container/posttrain-forge)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow)](LICENSE)

**posttrain-forge trains small LLMs that earn their traffic: SFT + LoRA/QLoRA, verifiable-reward RL (DAPO), a calibrated router that escalates only what deserves a frontier model, and a statistical promotion gate — every claim backed by a committed CSV.**

> **No CSV, No Claim:** every metric and figure published here must be backed
> by a committed CSV/JSON manifest under `benchmarks/results/` and passes
> `scripts/check_claims.py` in CI.

## Portfolio ecosystem

```mermaid
flowchart LR
    subgraph PTF["posttrain-forge (this repo)"]
        direction LR
        T1[Training<br/>SFT · LoRA · QLoRA]
        T2[RLVR<br/>DAPO · GRPO]
        T3[Classical ML<br/>calibrated router]
        T4[Eval & gate<br/>bootstrap · McNemar]
        T5[K8s serving<br/>Helm · HPA · CR]
    end
    PTF --> KQ[kv-quant<br/>KV-cache quantization]
    PTF --> FGL[fast-gpt-lab<br/>inference kernels]
    KQ --> MS[miniserve<br/>high-throughput serving]
    FGL --> MS
    MS --> AS[agent-serve<br/>tool-using agents]
    AS --> LGW[llm-gateway<br/>unified model gateway]
```

## Architecture (6 stages)

```mermaid
flowchart LR
    subgraph s4["Stage 4 · Router"]
        R1[Leak-free features<br/>TF-IDF + SVD per fold]
        R2[LightGBM vs LogReg vs HistGBM<br/>5-fold stratified CV]
        R3[OOF isotonic / Platt calibration<br/>ECE + Brier · SHAP · OPE]
    end
    subgraph s5["Stage 5 · Eval & promotion gate"]
        E1[Pass@k · JSON validity<br/>P50/P95/P99 latency]
        E2[Position-swap judge<br/>Cohen kappa gate]
        E3{Bootstrap CI + McNemar<br/>MLflow @champion}
    end
    subgraph s6["Stage 6 · Serving"]
        A1[FastAPI /v1/route-and-infer<br/>/demo · /metrics]
        A2[Docker non-root<br/>UID 10001]
        A3[Helm v3 · HPA · InferencePool]
    end
    IN[Incoming prompt] --> R1 --> R2 --> R3
    R3 -->|sub-ms routing decision| E1 --> E2 --> E3
    E3 -->|promoted @champion only| A1 --> A2 --> A3
```

Training and eval are device-explicit (`--device cpu|cuda`): CI runs tiny
synthetic workloads deterministically on CPU, while full runs target GPU
(`A100`/`T4`) via the `[cuda]` extra or the
[Colab notebook](notebooks/run_a100_posttrain_suite.ipynb).

## Quickstart (3 lines)

```bash
make test && make eval-gate
docker compose up -d
helm lint infra/helm/posttrain-forge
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

## Auditable data curation & verified RFT

<!-- CLAIM: file=benchmarks/results/data_curation_funnel.csv -->
<!-- CLAIM: file=assets/data_curation_funnel.png -->

![Data curation funnel](assets/data_curation_funnel.png)

Zero-silent-drop curation (every rejection lands in
`benchmarks/data/curation_rejected.jsonl` with a reason code) on a seeded
demo corpus with deliberately injected adversarial rows — all caught:

| stage | input | output | rejected |
|---|---:|---:|---:|
| raw | 196 | 196 | 0 |
| hygiene | 196 | 192 | 4 |
| exact_dedup | 192 | 180 | 12 |
| minhash_dedup | 180 | 168 | 12 |
| decontamination | 168 | 160 | 8 |
| rft_verified_items | 34 | 25 | 9 |

Catch rates on injected rows: exact 1.0, near-duplicate 1.0, hygiene 1.0,
contamination 1.0 (contamination rate at the decontamination stage 0.0476).
RFT emitted 48 verified SFT samples + 25 preference pairs from 91 sampled
candidates. Backing manifest: `benchmarks/results/data_curation_funnel.csv`;
regenerate with `python scripts/plot_curation.py`.

## GSPO vs GRPO stability & multi-turn gym

<!-- CLAIM: file=benchmarks/results/gspo_vs_grpo_multiturn.csv -->
<!-- CLAIM: file=assets/gspo_multiturn_stability.png -->

![GSPO multiturn stability](assets/gspo_multiturn_stability.png)

Seeded precision-noise simulation (FP16-vs-FP32 log-ratio perturbation,
128-token sequences) + multi-turn gym training (math/lookup envs, 4 steps).
Backing manifest: `benchmarks/results/gspo_vs_grpo_multiturn.csv`.

| algorithm | importance_ratio_std | clipped_fraction | precision_noise_stability | multiturn_win_rate_pct | avg_turns_to_solve |
|---|---:|---:|---:|---:|---:|
| grpo | 0.387902 | 0.506348 | 0.720512 | 100.0 | 1.3333 |
| gspo | 0.031960 | 0.0 | 0.969030 | 100.0 | 1.3333 |

Sequence-level ratios concentrate (~1/√T variance), so GSPO's ratio std is
~12× lower and nothing clips under the same noise (see `docs/math_foundations.md`).
T4 (SM 7.5) runs use fp16 + GradScaler + SDPA per `resolve_precision`.
Regenerate with `python scripts/plot_gspo_multiturn.py`.

## Specialist integration: merging + on-policy distillation

<!-- CLAIM: file=benchmarks/results/specialist_integration.csv -->
<!-- CLAIM: file=assets/specialist_integration_frontier.png -->

![Specialist integration frontier](assets/specialist_integration_frontier.png)

Tiny specialists (Math r8, Code r16, JSON r4) LoRA-trained on a
syntax-pretrained base, evaluated cross-task by multiple-choice completion
scoring. Backing manifest: `benchmarks/results/specialist_integration.csv`.

| method | math % | code % | json % | mean % | see-saw gap % |
|---|---:|---:|---:|---:|---:|
| specialist_math_only | 100.0 | 25.0 | 0.0 | 41.6667 | 100.0 |
| specialist_code_only | 25.0 | 100.0 | 0.0 | 41.6667 | 100.0 |
| specialist_json_only | 50.0 | 25.0 | 100.0 | 58.3333 | 75.0 |
| linear_soup | 50.0 | 75.0 | 66.6667 | 63.8889 | 25.0 |
| ties | 50.0 | 75.0 | 0.0 | 41.6667 | 75.0 |
| dare_ties | 25.0 | 50.0 | 0.0 | 25.0 | 50.0 |
| heterogeneous_rank_svd_merge | 50.0 | 75.0 | 66.6667 | 63.8889 | 25.0 |
| on_policy_distillation | 75.0 | 50.0 | 66.6667 | 63.8889 | 25.0 |

Soup/SVD/OPD recover the see-saw (gap 100→25, mean 41.7→63.9); aggressive
TIES trimming (keep 20%) loses the JSON specialist here. Reverse-KL OPD is
T4-friendly (sampled-token + chunked top-64, no `[B,T,V]` blow-up).
Regenerate with `python benchmarks/bench_integration.py` and
`python scripts/plot_integration.py`.

## Test-time scaling & verifier headroom

<!-- CLAIM: file=benchmarks/results/test_time_scaling.csv -->
<!-- CLAIM: file=assets/test_time_scaling_frontier.png -->

![Test-time scaling frontier](assets/test_time_scaling_frontier.png)

Seeded candidate-pool simulation (240 prompts, nested pools to N=16;
Pass@1 = 46.25%). Backing manifest: `benchmarks/results/test_time_scaling.csv`.

| method | N | accuracy % | $/1k queries | headroom capture | verifier ρ |
|---|---:|---:|---:|---:|---:|
| oracle_upper_bound | 16 | 99.1667 | 6.4 | 1.0 | 1.0 |
| bon_verifiable | 16 | 99.1667 | 6.4 | 1.0 | 1.0 |
| bon_noisy_rm | 16 | 67.5 | 6.4 | 0.401575 | 0.234317 |
| majority_vote | 16 | 62.9167 | 6.4 | 0.314961 | 0.234317 |
| fusion | 16 | 66.25 | 6.6 | 0.377953 | 0.234317 |
| rlvr_single_pass | 1 | 68.3333 | 0.4 | 0.0 | 0.234317 |

Decision rule: at verifier ρ=1.0 BoN scales cleanly to the oracle ceiling;
at ρ≈0.23 noisy BoN/fusion plateau while single-pass RLVR wins per dollar.
Regenerate with `python benchmarks/bench_tts_scaling.py` and
`python scripts/plot_tts.py`.

## License

MIT — see `LICENSE`.
