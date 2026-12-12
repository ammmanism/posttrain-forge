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

## License

MIT — see `LICENSE`.
