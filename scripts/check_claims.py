"""Claim-verification gate: every README artifact reference must exist.

Scans README.md for referenced ``assets/*.png`` and
``benchmarks/results/*.csv`` (and ``*.json`` manifests), plus optional
``<!-- CLAIM: file=<path> -->`` tags. Fails with exit code 1 if any
referenced artifact is missing or empty. See AGENTS.md "No CSV, No Claim".
"""

from __future__ import annotations

import re
import sys
from collections.abc import Iterable
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]

_ASSET_RE = re.compile(r"assets/[\w./-]+\.png")
_CSV_RE = re.compile(r"benchmarks/results/[\w./-]+\.csv")
_JSON_RE = re.compile(r"benchmarks/results/[\w./-]+\.json")
_CLAIM_RE = re.compile(r"<!--\s*CLAIM:\s*file=([^\s>]+)[^\>]*-->")


def find_referenced_artifacts(text: str) -> set[str]:
    """Return every artifact path referenced in *text*."""
    refs: set[str] = set()
    refs.update(_ASSET_RE.findall(text))
    refs.update(_CSV_RE.findall(text))
    refs.update(_JSON_RE.findall(text))
    refs.update(_CLAIM_RE.findall(text))
    return refs


def find_broken(references: Iterable[str], root: Path = REPO_ROOT) -> list[str]:
    """Return references whose file is missing or empty under *root*."""
    broken: list[str] = []
    for ref in sorted(references):
        path = root / ref
        if not path.is_file() or path.stat().st_size == 0:
            broken.append(ref)
    return broken


def main(argv: list[str] | None = None) -> int:
    """Check README.md claims. Optional arg: README path (default repo root)."""
    args = sys.argv[1:] if argv is None else argv
    readme = Path(args[0]) if args else REPO_ROOT / "README.md"
    if not readme.is_file():
        print(f"check_claims: README not found: {readme}", file=sys.stderr)
        return 1
    root = readme.resolve().parent
    references = find_referenced_artifacts(readme.read_text(encoding="utf-8"))
    broken = find_broken(references, root=root)
    if broken:
        for ref in broken:
            print(f"check_claims: missing or empty artifact: {ref}", file=sys.stderr)
        print(
            "check_claims: FAILED - every README claim needs a committed "
            "CSV/JSON/PNG artifact (No CSV, No Claim).",
            file=sys.stderr,
        )
        return 1
    print(f"check_claims: OK ({len(references)} referenced artifact(s) present).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
