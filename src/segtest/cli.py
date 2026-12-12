from __future__ import annotations

import argparse
import sys

from segtest.config import apply_visual_style, load_config
from segtest.runner import run_experiment
from segtest.visualizer import serve_visualizer


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="segtest",
        description="Config-driven CV inference, model comparison, and contact-sheet review.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)
    run = subparsers.add_parser("run", help="Run inference and benchmark all configured models.")
    run.add_argument("--config", default="configs/example.yaml", help="YAML experiment config.")
    run.add_argument("--style-config", help="JSON exported by the built-in SegTest visualizer.")
    validate = subparsers.add_parser(
        "validate-config", help="Validate a YAML config without loading models."
    )
    validate.add_argument(
        "--config", default="configs/example.yaml", help="YAML experiment config."
    )
    validate.add_argument(
        "--style-config", help="JSON exported by the built-in SegTest visualizer."
    )
    compare = subparsers.add_parser(
        "compare", help="Run all configured models on the same data and create an HTML report."
    )
    compare.add_argument("--config", default="configs/compare.yaml", help="YAML comparison config.")
    compare.add_argument(
        "--style-config", help="JSON exported by the built-in annotation visualizer."
    )
    visualize = subparsers.add_parser(
        "visualize", help="Open the built-in browser visualizer for a run or sample baseline."
    )
    visualize.add_argument(
        "--run-dir",
        help="Run output directory. Omit to open the committed sample baseline; use 'latest' for newest run.",
    )
    visualize.add_argument(
        "--model", help="Model output folder name when a run contains multiple models."
    )
    visualize.add_argument("--images", help="Source RGB image directory (needed for older runs).")
    visualize.add_argument("--host", default="127.0.0.1", help="Local server bind address.")
    visualize.add_argument("--port", type=int, default=8765, help="Local server port.")
    visualize.add_argument(
        "--no-browser", action="store_true", help="Do not open a browser automatically."
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    try:
        if args.command == "visualize":
            serve_visualizer(
                run_dir=args.run_dir,
                model=args.model,
                images=args.images,
                host=args.host,
                port=args.port,
                open_browser=not args.no_browser,
            )
            return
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
