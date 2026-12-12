## Summary

<!-- What does this PR do, in 2-4 sentences? -->

## Linked Issues

<!-- e.g. Closes #12, Refs #34. Write "None" if not applicable. -->

## Architecture & Key Changes

<!-- Files touched and why. Note any new module boundaries, config, or APIs. -->

-

## Verification Evidence

<!-- Paste actual command output. Paraphrased results are not accepted. -->

- [ ] `ruff check .`
- [ ] `ruff format --check .`
- [ ] `mypy src/`
- [ ] `pytest -v`
- [ ] `python scripts/check_claims.py`

```text
<!-- paste output here -->
```

## Security & Rollback Checklist

- [ ] No `eval()`/`exec()` in host process; verifiable code runs in isolated `-I` subprocess with AST screening + timeout (Sandbox Safety Law).
- [ ] No hardcoded local/Windows paths, no `.env` secrets, no `mlruns/` committed.
- [ ] Every README metric/figure is backed by a committed CSV/JSON in `benchmarks/results/` (No CSV, No Claim).
- [ ] CPU-safe: tests run deterministically on `ubuntu-latest` in < 60s with tiny synthetic data.
- [ ] Rollback: this PR is a single squash commit; revert with
      `git revert <sha>` on `main` if needed. No data migrations / irreversible steps.
