from __future__ import annotations

import argparse
from pathlib import Path

from .config import load_config, load_env_dir, load_personas, load_sequence
from .pipeline import ExperimentRunner


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="echoes")
    subparsers = parser.add_subparsers(dest="command")
    run_parser = subparsers.add_parser("run", help="Run an experiment")
    run_parser.add_argument("--config", type=Path, default=Path("config.yaml"))
    run_parser.add_argument("--personas", type=Path, default=Path("personas.yaml"))
    run_parser.add_argument("--sequence", type=Path, default=Path("sequence.yaml"))
    run_parser.add_argument("--input", type=Path, required=True)
    run_parser.add_argument("--name", type=str, default=None)
    return parser


def cli() -> None:
    args = _build_parser().parse_args()
    if args.command != "run":
        _build_parser().print_help()
        return
    load_env_dir(Path(".env"))
    config = load_config(args.config)
    personas = load_personas(args.personas)
    sequence = load_sequence(args.sequence)
    runner = ExperimentRunner(config=config, personas=personas, sequence=sequence)
    artifacts = runner.run(input_image=args.input, experiment_name=args.name)
    print(str(artifacts.root))


if __name__ == "__main__":
    cli()
