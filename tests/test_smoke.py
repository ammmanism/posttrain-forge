"""Smoke tests: package import, CLI entrypoint, claim gate (CPU-safe)."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_package_import() -> None:
    import posttrain_forge

    assert posttrain_forge.__version__


def test_cli_version(capsys: pytest.CaptureFixture[str]) -> None:
    from posttrain_forge.cli import main

    with pytest.raises(SystemExit) as excinfo:
        main(["--version"])
    assert excinfo.value.code == 0
    assert capsys.readouterr().out.strip()


def test_cli_stub_subcommand(capsys: pytest.CaptureFixture[str]) -> None:
    from posttrain_forge.cli import main

    assert main(["train-sft", "--tiny", "--device", "cpu", "--epochs", "2"]) == 0
    assert "sft:" in capsys.readouterr().out


def test_check_claims_passes() -> None:
    result = subprocess.run(
        [sys.executable, "scripts/check_claims.py"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert "OK" in result.stdout
