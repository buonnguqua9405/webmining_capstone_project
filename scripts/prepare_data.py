"""Command line entry point for MovieLens preprocessing."""

import argparse
from pathlib import Path

import yaml

from movie_recommender.data.preprocess import prepare_data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/lightgcn.yaml"))
    args = parser.parse_args()
    try:
        config = yaml.safe_load(args.config.read_text(encoding="utf-8"))["data"]
        if config["split_method"] != "global_time":
            raise ValueError("Supported split_method: global_time")
        info = prepare_data(Path(config["raw_dir"]), Path(config["processed_dir"]),
                            threshold=config["positive_threshold"], ratios=config["split_ratios"])
    except (OSError, ValueError, TypeError, KeyError, yaml.YAMLError) as exc:
        parser.exit(1, f"Preprocessing failed: {exc}\n")
    print(f"Output: {Path(config['processed_dir']).resolve()}")
    for name, stats in info["splits"].items():
        print(f"{name:5} {stats['ratings']:>9,} ratings | {stats['positive_ratings']:>8,} positive | "
              f"{stats['warm_positive_ratings']:>8,} warm positive")
    print(f"Train graph: {info['n_users']:,} users, {info['n_items']:,} movies")


if __name__ == "__main__":
    main()
