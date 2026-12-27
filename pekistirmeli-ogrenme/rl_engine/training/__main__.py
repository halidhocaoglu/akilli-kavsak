"""Minimal bounded synthetic CLI: python -m rl_engine.training."""

import argparse
from dataclasses import replace
import json
from pathlib import Path
import sys

from ..errors import AIError
from .config import load_training_config
from .runner import Trainer
from .synthetic import synthetic_factory


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="AI-P4 bounded synthetic training/resume; no production traffic training")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--device", choices=("cpu", "mps"))
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--episode-budget", type=int, help="Stop after this many completed episodes in this invocation")
    args = parser.parse_args(argv)
    try:
        setup = load_training_config(args.config)
        changes = {}
        if args.output_dir is not None:
            changes["output_directory"] = args.output_dir.resolve()
        if args.resume is not None:
            changes["resume_checkpoint"] = args.resume.resolve()
        if args.device is not None:
            changes.update(device=args.device, dqn=replace(setup.training.dqn, device=args.device))
        setup = replace(setup, training=replace(setup.training, **changes))
        result = Trainer(setup, synthetic_factory(setup)).run(episode_budget=args.episode_budget)
        print(json.dumps(result, ensure_ascii=False, allow_nan=False))
        return 0
    except KeyboardInterrupt:
        print("Training interrupted; use the last completed episode checkpoint in a new output directory.", file=sys.stderr)
        return 130
    except Exception as exc:
        print(f"AI-P4 error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
