"""MLflow 3 alias promotion, rejection, and rollback on a local registry."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("mlflow")

from posttrain_forge.eval.promote import (  # noqa: E402
    DEFAULT_MODEL_NAME,
    _alias_version,
    _client,
    promote_candidate,
    rollback_champion,
)


def genuine_win(n_both_correct: int = 90, b: int = 20, c: int = 50, both_wrong: int = 40):
    baseline = np.array([1] * n_both_correct + [1] * b + [0] * c + [0] * both_wrong)
    candidate = np.array([1] * n_both_correct + [0] * b + [1] * c + [0] * both_wrong)
    return baseline, candidate


@pytest.fixture()
def registry(tmp_path: Path) -> tuple[str, Path]:
    return (tmp_path / "mlruns").resolve().as_uri(), tmp_path / "audit.csv"


def _promote(uri: str, audit: Path, baseline, candidate, **overrides: object):
    kwargs: dict[str, object] = {
        "baseline_json_validity_pct": 96.0,
        "candidate_json_validity_pct": 97.5,
        "candidate_p99_latency_ms": 180.0,
        "slo_p99_ms": 500.0,
        "tracking_uri": uri,
        "audit_csv": audit,
        "n_resamples": 2000,
        "seed": 0,
    }
    kwargs.update(overrides)
    return promote_candidate(DEFAULT_MODEL_NAME, ".", baseline, candidate, **kwargs)  # type: ignore[arg-type]


def test_promotion_moves_champion_and_previous(registry: tuple[str, Path]) -> None:
    uri, audit = registry
    baseline, candidate = genuine_win()
    first = _promote(uri, audit, baseline, candidate)
    assert first.decision.approved
    assert first.champion_after == first.challenger_version
    second = _promote(uri, audit, baseline, candidate)
    assert second.decision.approved
    assert second.champion_before == first.challenger_version
    assert second.previous_after == first.challenger_version
    assert second.champion_after == second.challenger_version

    client = _client(uri)
    assert _alias_version(client, DEFAULT_MODEL_NAME, "champion") == second.challenger_version
    assert _alias_version(client, DEFAULT_MODEL_NAME, "previous") == first.challenger_version
    tags = client.get_model_version_by_alias(DEFAULT_MODEL_NAME, "champion").tags
    assert tags["pre_deploy_checks"] == "PASSED"
    assert "mcnemar_p" in tags and "bootstrap_ci_low" in tags and "git_sha" in tags
    assert audit.is_file() and "APPROVED" in audit.read_text(encoding="utf-8")


def test_rejection_keeps_champion_and_tags_failed(registry: tuple[str, Path]) -> None:
    uri, audit = registry
    baseline, candidate = genuine_win()
    first = _promote(uri, audit, baseline, candidate)
    assert first.decision.approved

    noisy_base = np.array([1] * 50 + [1] * 48 + [0] * 52 + [0] * 50)
    noisy_cand = np.array([1] * 50 + [0] * 48 + [1] * 52 + [0] * 50)
    rejected = _promote(uri, audit, noisy_base, noisy_cand)
    assert not rejected.decision.approved
    client = _client(uri)
    assert _alias_version(client, DEFAULT_MODEL_NAME, "champion") == first.challenger_version
    challenger = client.get_model_version_by_alias(DEFAULT_MODEL_NAME, "challenger")
    assert challenger.tags["pre_deploy_checks"] == "FAILED"
    assert "REJECTED" in audit.read_text(encoding="utf-8")


def test_rollback_restores_previous(registry: tuple[str, Path]) -> None:
    uri, audit = registry
    baseline, candidate = genuine_win()
    first = _promote(uri, audit, baseline, candidate)
    second = _promote(uri, audit, baseline, candidate)
    assert second.decision.approved
    restored = rollback_champion(DEFAULT_MODEL_NAME, tracking_uri=uri, audit_csv=audit)
    assert restored == first.challenger_version
    client = _client(uri)
    assert _alias_version(client, DEFAULT_MODEL_NAME, "champion") == first.challenger_version
    assert _alias_version(client, DEFAULT_MODEL_NAME, "previous") == second.challenger_version
    assert "ROLLBACK" in audit.read_text(encoding="utf-8")


def test_rollback_without_previous_raises(registry: tuple[str, Path]) -> None:
    uri, _ = registry
    baseline, candidate = genuine_win()
    _promote(uri, registry[1], baseline, candidate)  # only one version: no @previous
    with pytest.raises(RuntimeError, match="no @previous"):
        rollback_champion(DEFAULT_MODEL_NAME, tracking_uri=uri)
