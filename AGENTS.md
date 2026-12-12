# AGENTS.md — Engineering Contracts for `posttrain-forge`

These rules are binding on every human and AI contributor. Violations block merge.

## 1. Branch & merge protocol

- **Never commit directly to `main`.** Always:
  ```bash
  git checkout main && git pull --ff-only origin main
  git checkout -b <type>/<short-topic>
  ```
- Use **atomic Conventional Commits** (e.g. `chore(repo): add CI gate`,
  `feat(sft): add tiny-model trainer`, `fix(eval): ...`). One logical change
  per commit; keep commits reviewable.
- Open a PR with the template in `.github/PULL_REQUEST_TEMPLATE.md` filled in.
- Wait for green checks: `gh pr checks --watch` must show **100% green**.
- Squash-merge only:
  ```bash
  gh pr merge --squash --delete-branch
  git checkout main && git pull --ff-only origin main
  ```
- Local verification before pushing: `ruff check .`, `ruff format --check .`,
  `mypy src/`, `pytest -v`, `python scripts/check_claims.py` (all must pass).

## 2. "No CSV, No Claim" Law

- Every metric table and PNG figure in `README.md` **MUST** match committed
  CSV/JSON manifests under `benchmarks/results/`.
- A number or figure without a committed CSV/JSON backing it is a
  hallucination: delete it, do not publish it.
- CI enforces this with `scripts/check_claims.py` (exit 1 on any referenced
  `assets/*.png` or `benchmarks/results/*.csv` that is missing or empty).
  Claims may also be declared with `<!-- CLAIM: file=<path> -->` tags.
- Never hand-edit numbers into the README. Regenerate them from the committed
  manifest, then run `make check-claims` / `python scripts/check_claims.py`.

## 3. CPU-Safe CI Invariant

- All training, LoRA/QLoRA, RLVR, LightGBM, and eval tests **MUST** run
  deterministically on CPU `ubuntu-latest` CI in **under 60 seconds**, using
  tiny synthetic models/datasets (fixed seeds, no network downloads of large
  weights).
- Full GPU execution (`A100`/`T4`) is supported via `--device cuda`; device
  selection must be an explicit CLI/config argument, never a hardcoded default
  that breaks CPU CI.
- CI installs the package with `--no-deps` plus dev tools only, so the gate
  stays fast and deterministic; heavy extras (`torch`, `transformers`, ...)
  belong in the `[cuda]` extra and are exercised on GPU machines, not in the
  pull-request gate.

## 4. Sandbox Safety Law

- Verifiable Python code rewards **MUST NEVER** run `eval()`/`exec()` in the
  host process.
- Always run candidate code in an isolated subprocess:
  `sys.executable -I -c ...` (isolated mode), with:
  - AST import screening (reject disallowed imports before execution),
  - a strict timeout,
  - no inherited secrets/environment beyond an explicit allowlist.

## 5. Repository hygiene

- Zero hardcoded Windows/local paths (no `C:\Users\...` or similar) anywhere
  in code, config, docs, or CI. Use relative paths / env vars.
- Zero committed `.env` secrets. `.env` files are git-ignored; commit only
  `.env.example` with placeholder values.
- Zero committed `mlruns/` (or `mlartifacts/`) directories — MLflow tracking
  artifacts are local/CI-ephemeral, never versioned.
- Keep `ruff` (line-length 100) and `mypy` green; no `# noqa` / type-ignore
  without a comment explaining why.
