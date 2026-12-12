"""Console entrypoint for posttrain-forge: wires all subcommands."""

from __future__ import annotations

import argparse
from collections.abc import Sequence

from posttrain_forge import __version__

# command -> (module path, attribute, extra fixed argv prefix)
_DELEGATES: dict[str, tuple[str, tuple[str, ...]]] = {
    "train-sft": ("posttrain_forge.training.sft", ()),
    "train-rl": ("posttrain_forge.rl.grpo", ()),
    "train-router": ("posttrain_forge.router.train_router", ()),
    "eval-gate": ("posttrain_forge.training.sft", ("__eval_gate__",)),
}


def _delegate(command: str, rest: list[str]) -> int:
    if command == "eval-gate":
        from posttrain_forge.eval.promote import main as promote_main

        return int(promote_main(["demo", *rest]))
    if command == "rollback":
        from posttrain_forge.eval.promote import main as promote_main

        return int(promote_main(["rollback", *rest]))
    if command == "train-rl" and "--smoke" not in rest:
        rest = ["--smoke", *rest]
    module_path, _prefix = _DELEGATES[command]
    import importlib

    module = importlib.import_module(module_path)
    return int(module.main(rest))


def _serve(rest: list[str]) -> int:
    parser = argparse.ArgumentParser(prog="posttrain-forge serve")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8080)
    args = parser.parse_args(rest)
    try:
        import uvicorn
    except ImportError as exc:  # pragma: no cover - [dev]/serving extra
        raise SystemExit("uvicorn required for serve: pip install uvicorn fastapi") from exc
    from posttrain_forge.api.app import create_app

    uvicorn.run(create_app(), host=args.host, port=args.port)
    return 0


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="posttrain-forge",
        description="PostTrain Forge: post-training, RLVR, routing, eval gates, serving.",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    subparsers = parser.add_subparsers(dest="command", metavar="COMMAND")
    helps = {
        "train-sft": "Assistant-masked SFT (--tiny or --model-name; see module help)",
        "train-rl": "GRPO/Dr. GRPO/DAPO RLVR smoke (--smoke --variant ...)",
        "train-router": "Calibrated LightGBM router CV training",
        "eval-gate": "Run the MLflow 3 promotion gate demo",
        "rollback": "Roll @champion back to @previous",
        "serve": "Serve FastAPI routing API (--host --port)",
    }
    for name, help_text in helps.items():
        sub = subparsers.add_parser(name, help=help_text)
        sub.add_argument("args", nargs=argparse.REMAINDER, help="Arguments for the subcommand")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run the CLI, dispatching to the wired subcommand implementations."""
    args_list = list(argv) if argv is not None else None
    import sys

    raw = sys.argv[1:] if args_list is None else args_list
    if raw:
        command = raw[0]
        if command == "serve":
            return _serve(raw[1:])
        if command in _DELEGATES or command == "rollback":
            return _delegate(command, raw[1:])
    parser = _build_parser()
    args = parser.parse_args(args_list)
    if args.command is None:
        parser.print_help()
        return 0
    return 0  # pragma: no cover - handled by dispatch above


if __name__ == "__main__":
    raise SystemExit(main())
