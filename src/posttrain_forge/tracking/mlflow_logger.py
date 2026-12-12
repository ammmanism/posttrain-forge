"""MLflow 3 LoggedModel tracking on a local file store (no server needed).

Uses the model-centric LoggedModel API when available
(``initialize_logged_model`` / ``log_model_params`` / ``finalize_logged_model``)
and falls back to ``mlflow.log_model`` on older MLflow, or to a JSONL file
when MLflow is not installed at all (e.g. minimal CI images).
"""

from __future__ import annotations

import csv
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

DEFAULT_EXPERIMENT = "posttrain-forge-ablation"


@dataclass(frozen=True)
class LogResult:
    """Identifiers returned by a logged run."""

    run_id: str | None
    model_id: str | None
    tracking_uri: str


def _local_file_uri(path: Path) -> str:
    return path.resolve().as_uri()


class MLflowLogger:
    """Log params/metrics/artifacts, optionally as an MLflow 3 LoggedModel."""

    def __init__(
        self,
        tracking_uri: str | None = None,
        experiment_name: str = DEFAULT_EXPERIMENT,
    ) -> None:
        self.tracking_dir = Path("mlruns")
        self.tracking_uri = tracking_uri or _local_file_uri(self.tracking_dir)
        self.experiment_name = experiment_name

    def _fallback_log(
        self,
        run_name: str,
        params: dict[str, Any],
        metrics: dict[str, float],
        artifacts: list[Path],
    ) -> LogResult:
        self.tracking_dir.mkdir(parents=True, exist_ok=True)
        record = {
            "run_name": run_name,
            "params": {k: str(v) for k, v in params.items()},
            "metrics": metrics,
            "artifacts": [str(p) for p in artifacts],
        }
        log_path = self.tracking_dir / "fallback.jsonl"
        with log_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps({**record, "fallback_log": str(log_path)}) + "\n")
        return LogResult(run_id=None, model_id=None, tracking_uri=self.tracking_uri)

    def log_run(
        self,
        *,
        run_name: str,
        params: dict[str, Any] | None = None,
        metrics: dict[str, float] | None = None,
        artifacts: list[Path] | None = None,
        model_name: str | None = None,
        model: Any = None,
    ) -> LogResult:
        """Log one run; if *model_name* is set, register a LoggedModel."""
        params = params or {}
        metrics = metrics or {}
        artifact_paths = [Path(p) for p in (artifacts or [])]
        if self.tracking_uri.startswith("file:"):
            # MLflow 3.x file store is maintenance-mode: opt out explicitly so
            # the local file tracking URI required by the spec keeps working.
            os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "true")
        try:
            import mlflow
        except ImportError:
            return self._fallback_log(run_name, params, metrics, artifact_paths)
        mlflow.set_tracking_uri(self.tracking_uri)
        mlflow.set_experiment(self.experiment_name)
        str_params = {k: str(v) for k, v in params.items()}
        model_id: str | None = None
        with mlflow.start_run(run_name=run_name) as run:
            if str_params:
                mlflow.log_params(str_params)
            if metrics:
                mlflow.log_metrics({k: float(v) for k, v in metrics.items()})
            for artifact in artifact_paths:
                if artifact.is_file():
                    mlflow.log_artifact(str(artifact))
            if model_name:
                model_id = self._log_model(mlflow, run.info.run_id, model_name, str_params, model)
        return LogResult(run_id=run.info.run_id, model_id=model_id, tracking_uri=self.tracking_uri)

    @staticmethod
    def _log_model(
        mlflow: Any,
        source_run_id: str,
        model_name: str,
        str_params: dict[str, str],
        model: Any,
    ) -> str | None:
        initialize = getattr(mlflow, "initialize_logged_model", None)
        if initialize is not None:  # MLflow >= 3 LoggedModel API
            logged = initialize(
                name=model_name, source_run_id=source_run_id, params=str_params or None
            )
            logged_id = str(getattr(logged, "model_id", "") or logged)
            log_model_params = getattr(mlflow, "log_model_params", None)
            if log_model_params is not None and str_params:
                log_model_params(str_params, model_id=logged_id)
            finalize = getattr(mlflow, "finalize_logged_model", None)
            if finalize is not None:
                finalize(logged_id, status="READY")
            return logged_id
        log_model = getattr(mlflow, "log_model", None)  # older MLflow fallback
        if log_model is not None and model is not None:
            log_model(model, artifact_path=model_name)
            return model_name
        return None

    def log_ablation_csv(
        self, csv_path: Path, *, seed: int = 0, steps: int = 12
    ) -> list[LogResult]:
        """Log one run per row of the LoRA/QLoRA ablation CSV."""
        results: list[LogResult] = []
        with Path(csv_path).open(newline="", encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                metrics = {
                    "trainable_pct": float(row["trainable_pct"]),
                    "peak_memory_mb": float(row["peak_memory_mb"]),
                    "tokens_per_sec": float(row["tokens_per_sec"]),
                    "final_eval_loss": float(row["final_eval_loss"]),
                    "eval_perplexity": float(row["eval_perplexity"]),
                }
                results.append(
                    self.log_run(
                        run_name=f"ablation-{row['method']}",
                        params={
                            "method": row["method"],
                            "seed": seed,
                            "steps": steps,
                            "hardware": row["hardware"],
                            "git_sha": row["git_sha"],
                        },
                        metrics=metrics,
                        artifacts=[Path(csv_path)],
                        model_name=f"tiny-lm-{row['method']}",
                    )
                )
        return results
