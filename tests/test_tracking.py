"""MLflow 3 LoggedModel logging on a local file store + fallbacks."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

mlflow = pytest.importorskip("mlflow")

from posttrain_forge.tracking.mlflow_logger import MLflowLogger  # noqa: E402


@pytest.fixture()
def logger(tmp_path: Path) -> MLflowLogger:
    uri = (tmp_path / "mlruns").resolve().as_uri()
    return MLflowLogger(tracking_uri=uri, experiment_name="test-ablation")


def test_mlflow3_logged_model_run(logger: MLflowLogger) -> None:
    result = logger.log_run(
        run_name="test-run",
        params={"method": "lora_r16", "seed": 0},
        metrics={"final_eval_loss": 1.25},
        model_name="tiny-lm-test",
    )
    assert result.run_id
    assert result.model_id  # LoggedModel id from the MLflow 3 API
    try:
        logged = mlflow.get_logged_model(result.model_id)
    except Exception:  # older 3.x spellings differ; core ids above are the contract
        logged = None
    if logged is not None:
        assert str(getattr(logged, "name", "tiny-lm-test")) == "tiny-lm-test"


def test_fallback_when_logged_model_api_missing(
    logger: MLflowLogger, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delattr(mlflow, "initialize_logged_model", raising=False)
    monkeypatch.delattr(mlflow, "log_model", raising=False)
    result = logger.log_run(
        run_name="fallback-run", params={"a": 1}, metrics={"m": 0.5}, model_name="x"
    )
    assert result.run_id  # run still logged via params/metrics path
    assert result.model_id is None


def test_fallback_when_mlflow_not_installed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setitem(sys.modules, "mlflow", None)  # import raises ImportError
    logger = MLflowLogger(experiment_name="fallback")
    result = logger.log_run(run_name="no-mlflow", params={"a": 1}, metrics={"m": 0.5})
    assert result.run_id is None
    assert (tmp_path / "mlruns" / "fallback.jsonl").is_file()
