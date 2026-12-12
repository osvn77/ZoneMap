import argparse
import json
import logging
from pathlib import Path

from .crossfit import experiment
from .fitting import settings, train
from .intake import inspect_dataset
from .validation import evaluate


def main() -> None:
    parser = argparse.ArgumentParser(prog="moving_zone")
    parser.add_argument("task", choices=("train", "inspect", "crossfit", "evaluate"))
    parser.add_argument("data", type=Path)
    parser.add_argument("state", type=Path, nargs="?")
    parser.add_argument("--config", type=Path, default=Path("visit.yaml"))
    parser.add_argument(
        "--cohort", choices=("development", "external", "silent"), default="development"
    )
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--override", nargs="*", default=[])
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    if args.task == "inspect":
        if args.state or args.resume:
            parser.error("inspection needs only the data folder")
        summary = inspect_dataset(
            args.data, settings(args.config, args.override).seed, args.cohort != "development"
        )
        logging.info("%s", json.dumps(summary, allow_nan=False, indent=2))
        return
    if args.state is None:
        parser.error("state destination required")
    if args.task == "crossfit":
        if args.resume or args.cohort != "development":
            parser.error("crossfit requires a new development run")
        report = experiment(args.data, args.state, settings(args.config, args.override))
        logging.info("%s", json.dumps(report, allow_nan=False, indent=2))
    elif args.task == "train":
        if args.state.exists() and not args.resume:
            parser.error("state already exists")
        losses = train(args.data, args.state, settings(args.config, args.override), args.resume)
        logging.info("Completed %d updates", len(losses))
    else:
        if args.override or args.resume:
            parser.error("evaluation uses stored configuration")
        logging.info(
            "%s",
            json.dumps(evaluate(args.data, args.state, args.cohort), allow_nan=False, indent=2),
        )


if __name__ == "__main__":
    main()
