from __future__ import annotations

import argparse
import sys

from segtest.config import load_config
from segtest.runner import run_experiment


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="segtest",
        description="Config-driven CV inference, model comparison, and contact-sheet review.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)
    run = subparsers.add_parser("run", help="Run inference and benchmark all configured models.")
    run.add_argument("--config", default="configs/example.yaml", help="YAML experiment config.")
    validate = subparsers.add_parser(
        "validate-config", help="Validate a YAML config without loading models."
    )
    validate.add_argument(
        "--config", default="configs/example.yaml", help="YAML experiment config."
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    try:
        config = load_config(args.config)
        if args.command == "validate-config":
            print("Config is valid.")
            return
        output = run_experiment(config)
        print(f"\nResults written to: {output}")
    except Exception as exc:
        print(f"ERROR: {type(exc).__name__}: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc


if __name__ == "__main__":
    main()
