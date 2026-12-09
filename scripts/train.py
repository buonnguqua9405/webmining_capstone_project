"""Train a MovieLens recommender and save its best validation checkpoint."""

import argparse
import signal
from pathlib import Path

import yaml

from movie_recommender.training.baselines import train_model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, help="Configuration for a new run or a run to resume")
    parser.add_argument("--resume", nargs="?", const="", metavar="RUN_DIR",
                        help="Continue from RUN_DIR/last_checkpoint.pt, or from the configured output directory")
    parser.add_argument("--epochs", type=int, help="Override training.epochs for a BPR run")
    parser.add_argument("--output-dir", type=Path, help="Override the run directory with a fresh path")
    args = parser.parse_args()
    resume = args.resume is not None
    if args.resume and args.output_dir:
        parser.error("Use --resume RUN_DIR without --output-dir")
    output = Path(args.resume) if args.resume else args.output_dir
    if resume and output and output.is_file():
        if output.name != "last_checkpoint.pt":
            parser.error("--resume needs the run directory or last_checkpoint.pt containing the optimizer state")
        output = output.parent
    config_path = args.config or (output / "config.yaml" if resume and output else None)
    if config_path is None:
        parser.error("Specify --config for a new run or --resume RUN_DIR for an existing one")
    stop_requested = False

    def request_stop(signum, frame):
        nonlocal stop_requested
        if not stop_requested:
            stop_requested = True
            print("\nStop requested. Finishing this epoch and saving the checkpoint...", flush=True)

    previous_handler = signal.signal(signal.SIGINT, request_stop)
    try:
        config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
        if args.epochs is not None:
            if "training" not in config:
                raise ValueError("--epochs applies to models trained with BPR")
            config["training"]["epochs"] = args.epochs
        output = output or Path(config["output_dir"])
        config["output_dir"] = output.as_posix()
        result = train_model(config, output, resume=resume, should_stop=lambda: stop_requested)
    except FileExistsError as exc:
        parser.exit(1, f"Run directory already exists. Choose a new --output-dir: {exc.filename}\n")
    except (OSError, ValueError, TypeError, KeyError, RuntimeError, yaml.YAMLError) as exc:
        parser.exit(1, f"Training failed: {exc}\n")
    finally:
        signal.signal(signal.SIGINT, previous_handler)
    if "paused_epoch" in result:
        print(f"Paused after epoch {result['paused_epoch']}. Saved: {output / 'last_checkpoint.pt'}")
        return
    print(f"Best epoch: {result['best_epoch']} | artifacts: {output.resolve()}")


if __name__ == "__main__":
    main()
