from __future__ import annotations

import argparse
import sys

from segtest.config import apply_visual_style, load_config
from segtest.runner import run_experiment


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="segtest",
        description="Config-driven CV inference, model comparison, and contact-sheet review.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)
    run = subparsers.add_parser("run", help="Run inference and benchmark all configured models.")
    run.add_argument("--config", default="configs/example.yaml", help="YAML experiment config.")
    run.add_argument(
        "--style-config", help="JSON exported by the HTML annotation style configurator."
    )
    validate = subparsers.add_parser(
        "validate-config", help="Validate a YAML config without loading models."
    )
    validate.add_argument(
        "--config", default="configs/example.yaml", help="YAML experiment config."
    )
    validate.add_argument(
        "--style-config", help="JSON exported by the HTML annotation style configurator."
    )
    compare = subparsers.add_parser(
        "compare", help="Run all configured models on the same data and create an HTML report."
    )
    compare.add_argument("--config", default="configs/compare.yaml", help="YAML comparison config.")
    compare.add_argument(
        "--style-config", help="JSON exported by the HTML annotation style configurator."
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    try:
        config = load_config(args.config)
        config = apply_visual_style(config, getattr(args, "style_config", None))
        if args.command == "validate-config":
            print("Config is valid.")
            return
        comparison = args.command == "compare"
        if comparison and len(config["models"]) < 2:
            raise ValueError("Compare mode requires at least two configured models.")
        output = run_experiment(config, comparison=comparison)
        print(f"\nResults written to: {output}")
        if comparison:
            print(f"HTML report: {output / 'comparison_report.html'}")
    except Exception as exc:
        print(f"ERROR: {type(exc).__name__}: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc


if __name__ == "__main__":
    main()
