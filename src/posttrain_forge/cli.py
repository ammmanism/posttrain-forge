"""Console entrypoint for posttrain-forge (stubs until trainers land)."""

from __future__ import annotations

import argparse
from collections.abc import Sequence

from posttrain_forge import __version__

_STUB_COMMANDS = ("train-sft", "train-rl", "train-router", "eval-gate")


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="posttrain-forge",
        description="PostTrain Forge: post-training, RL, and routing for open LLMs.",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    subparsers = parser.add_subparsers(dest="command", metavar="COMMAND")
    for name in _STUB_COMMANDS:
        sub = subparsers.add_parser(name, help=f"Stub: {name} (not yet implemented)")
        sub.add_argument("--device", default="cpu", help="cpu or cuda (default: cpu)")
        sub.add_argument("--output-dir", default=None, help="Output directory")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run the CLI. Subcommands are stubs in this scaffold PR."""
    parser = _build_parser()
    args = parser.parse_args(argv)
    if args.command is None:
        parser.print_help()
        return 0
    print(f"[stub] '{args.command}' is not implemented yet (device={args.device}).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
