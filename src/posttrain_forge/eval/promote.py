"""MLflow 3 alias promotion/rollback gate with full audit trail.

Registry aliases (NOT deprecated legacy stages): candidate registers as
``@challenger`` with audit tags; on approval the previous ``@champion``
moves to ``@previous`` and the challenger becomes ``@champion``; on any
gate failure the challenger is tagged ``pre_deploy_checks=FAILED``, the
champion stays untouched, and the CLI exits non-zero. ``rollback_champion``
swaps ``@champion`` back to ``@previous``. Every decision is appended to
``benchmarks/results/promotion_gate.csv``.
"""

from __future__ import annotations

import argparse
import csv
import os
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from posttrain_forge.eval.stats_gate import GateDecision, evaluate_promotion_gate

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_MODEL_NAME = "posttrain-forge-tiny-lm"
DEFAULT_AUDIT_CSV = REPO_ROOT / "benchmarks" / "results" / "promotion_gate.csv"
AUDIT_COLUMNS = [
    "model_name",
    "challenger_version",
    "champion_before",
    "champion_after",
    "previous_after",
    "decision",
    "delta",
    "ci_low",
    "ci_high",
    "mcnemar_p",
    "baseline_pass1_pct",
    "candidate_pass1_pct",
    "baseline_json_pct",
    "candidate_json_pct",
    "candidate_p99_ms",
    "slo_p99_ms",
    "reasons",
    "git_sha",
]


def _git_sha() -> str:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        return out.stdout.strip() or "unknown"
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def _client(tracking_uri: str | None = None) -> Any:
    """MlflowClient on a local file store (env opt-out for MLflow 3)."""
    uri = (REPO_ROOT / "mlruns").resolve().as_uri() if tracking_uri is None else tracking_uri
    if uri.startswith("file:"):
        os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "true")
    from mlflow.tracking import MlflowClient

    return MlflowClient(uri)


def _ensure_registered(client: Any, model_name: str) -> None:
    try:
        client.get_registered_model(model_name)
    except Exception:
        client.create_registered_model(model_name)


def _alias_version(client: Any, model_name: str, alias: str) -> str | None:
    try:
        found = client.get_model_version_by_alias(model_name, alias)
    except Exception:
        return None
    return str(found.version) if found is not None else None


def _tag(client: Any, model_name: str, version: str, key: str, value: str) -> None:
    client.set_model_version_tag(model_name, version, key, value)


def register_candidate(
    model_name: str,
    source: str,
    *,
    tracking_uri: str | None = None,
    tags: dict[str, str] | None = None,
) -> str:
    """Create a model version, tag it, and assign the @challenger alias."""
    client = _client(tracking_uri)
    _ensure_registered(client, model_name)
    created = client.create_model_version(name=model_name, source=source, run_id=None)
    version = str(created.version)
    for key, value in (tags or {}).items():
        _tag(client, model_name, version, key, value)
    client.set_registered_model_alias(model_name, "challenger", version)
    return version


@dataclass
class PromotionOutcome:
    """Full result of one promotion attempt (for audit + tests)."""

    decision: GateDecision
    challenger_version: str
    champion_before: str | None
    champion_after: str | None
    previous_after: str | None


def _write_audit_row(row: dict[str, object], audit_csv: Path) -> None:
    audit_csv.parent.mkdir(parents=True, exist_ok=True)
    write_header = not audit_csv.is_file()
    with audit_csv.open("a", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=AUDIT_COLUMNS)
        if write_header:
            writer.writeheader()
        writer.writerow({col: row.get(col, "") for col in AUDIT_COLUMNS})


def promote_candidate(
    model_name: str,
    source: str,
    baseline_outcomes: object,
    candidate_outcomes: object,
    *,
    baseline_json_validity_pct: float,
    candidate_json_validity_pct: float,
    candidate_p99_latency_ms: float,
    slo_p99_ms: float,
    tracking_uri: str | None = None,
    audit_csv: Path | None = None,
    n_resamples: int = 10_000,
    seed: int = 0,
    git_sha: str | None = None,
) -> PromotionOutcome:
    """Register @challenger, run the 4-invariant gate, promote or reject."""
    client = _client(tracking_uri)
    _ensure_registered(client, model_name)
    champion_before = _alias_version(client, model_name, "champion")
    sha = git_sha or _git_sha()
    decision = evaluate_promotion_gate(
        baseline_outcomes,
        candidate_outcomes,
        baseline_json_validity_pct=baseline_json_validity_pct,
        candidate_json_validity_pct=candidate_json_validity_pct,
        candidate_p99_latency_ms=candidate_p99_latency_ms,
        slo_p99_ms=slo_p99_ms,
        n_resamples=n_resamples,
        seed=seed,
    )
    audit_tags = {
        "mcnemar_p": f"{decision.mcnemar_p:.6g}",
        "bootstrap_ci_low": f"{decision.ci_low:.6g}",
        "git_sha": sha,
    }
    challenger_version = register_candidate(
        model_name, source, tracking_uri=tracking_uri, tags=audit_tags
    )
    if decision.approved:
        if champion_before is not None:
            client.set_registered_model_alias(model_name, "previous", champion_before)
        client.set_registered_model_alias(model_name, "champion", challenger_version)
        _tag(client, model_name, challenger_version, "pre_deploy_checks", "PASSED")
        decision_word = "APPROVED"
    else:
        _tag(client, model_name, challenger_version, "pre_deploy_checks", "FAILED")
        decision_word = "REJECTED"
    champion_after = _alias_version(client, model_name, "champion")
    previous_after = _alias_version(client, model_name, "previous")
    if audit_csv is not None:
        _write_audit_row(
            {
                "model_name": model_name,
                "challenger_version": challenger_version,
                "champion_before": champion_before or "",
                "champion_after": champion_after or "",
                "previous_after": previous_after or "",
                "decision": decision_word,
                "delta": round(decision.delta, 6),
                "ci_low": round(decision.ci_low, 6),
                "ci_high": round(decision.ci_high, 6),
                "mcnemar_p": round(decision.mcnemar_p, 6),
                "baseline_pass1_pct": round(decision.baseline_accuracy * 100, 4),
                "candidate_pass1_pct": round(decision.candidate_accuracy * 100, 4),
                "baseline_json_pct": baseline_json_validity_pct,
                "candidate_json_pct": candidate_json_validity_pct,
                "candidate_p99_ms": candidate_p99_latency_ms,
                "slo_p99_ms": slo_p99_ms,
                "reasons": ";".join(decision.reasons),
                "git_sha": sha,
            },
            Path(audit_csv),
        )
    return PromotionOutcome(
        decision=decision,
        challenger_version=challenger_version,
        champion_before=champion_before,
        champion_after=champion_after,
        previous_after=previous_after,
    )


def rollback_champion(
    model_name: str,
    *,
    tracking_uri: str | None = None,
    audit_csv: Path | None = None,
) -> str:
    """Swap @champion back to @previous (one-command rollback with audit)."""
    client = _client(tracking_uri)
    previous = _alias_version(client, model_name, "previous")
    if previous is None:
        raise RuntimeError(f"no @previous alias for {model_name}; nothing to roll back to")
    current = _alias_version(client, model_name, "champion")
    client.set_registered_model_alias(model_name, "champion", previous)
    if current is not None:
        client.set_registered_model_alias(model_name, "previous", current)
        _tag(client, model_name, current, "rolled_back_from_champion", _git_sha())
    _tag(client, model_name, previous, "restored_by_rollback", _git_sha())
    if audit_csv is not None:
        _write_audit_row(
            {
                "model_name": model_name,
                "challenger_version": "",
                "champion_before": current or "",
                "champion_after": previous,
                "previous_after": current or "",
                "decision": "ROLLBACK",
                "reasons": "manual rollback to @previous",
                "git_sha": _git_sha(),
            },
            Path(audit_csv),
        )
    return previous


def _demo_outcomes() -> tuple[np.ndarray, np.ndarray]:
    """Genuine significant win: 90 both-correct, b=20, c=50, 40 both-wrong."""
    baseline = np.array([1] * 90 + [1] * 20 + [0] * 50 + [0] * 40)
    candidate = np.array([1] * 90 + [0] * 20 + [1] * 50 + [0] * 40)
    return baseline, candidate


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    demo = sub.add_parser("demo", help="Seed champion v1, then promote a winning challenger")
    demo.add_argument("--model-name", default=DEFAULT_MODEL_NAME)
    demo.add_argument("--tracking-uri", default=None)
    demo.add_argument("--audit-csv", default=str(DEFAULT_AUDIT_CSV))
    demo.add_argument("--source", default=str(REPO_ROOT))
    back = sub.add_parser("rollback", help="Roll @champion back to @previous")
    back.add_argument("--model-name", default=DEFAULT_MODEL_NAME)
    back.add_argument("--tracking-uri", default=None)
    back.add_argument("--audit-csv", default=str(DEFAULT_AUDIT_CSV))
    args = parser.parse_args(argv)
    if args.command == "rollback":
        version = rollback_champion(
            args.model_name, tracking_uri=args.tracking_uri, audit_csv=Path(args.audit_csv)
        )
        print(f"rollback: @champion restored to version {version}")
        return 0
    # Seed an initial champion if none exists, then run the gate.
    client = _client(args.tracking_uri)
    _ensure_registered(client, args.model_name)
    if _alias_version(client, args.model_name, "champion") is None:
        seed_version = register_candidate(
            args.model_name,
            args.source,
            tracking_uri=args.tracking_uri,
            tags={"pre_deploy_checks": "PASSED", "seed": "demo-baseline"},
        )
        client.set_registered_model_alias(args.model_name, "champion", seed_version)
        print(f"seeded initial @champion version {seed_version}")
    baseline, candidate = _demo_outcomes()
    outcome = promote_candidate(
        args.model_name,
        args.source,
        baseline,
        candidate,
        baseline_json_validity_pct=96.0,
        candidate_json_validity_pct=97.5,
        candidate_p99_latency_ms=180.0,
        slo_p99_ms=500.0,
        tracking_uri=args.tracking_uri,
        audit_csv=Path(args.audit_csv),
    )
    status = "APPROVED" if outcome.decision.approved else "REJECTED"
    print(
        f"gate: {status} delta={outcome.decision.delta:.4f} "
        f"ci=[{outcome.decision.ci_low:.4f}, {outcome.decision.ci_high:.4f}] "
        f"mcnemar_p={outcome.decision.mcnemar_p:.4g} "
        f"champion {outcome.champion_before} -> {outcome.champion_after} "
        f"(previous={outcome.previous_after}) reasons={outcome.decision.reasons}"
    )
    return 0 if outcome.decision.approved else 1


if __name__ == "__main__":
    raise SystemExit(main())
