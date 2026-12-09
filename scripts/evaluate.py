"""Evaluate a saved recommender or fit Most Popular directly from train."""

import argparse
import json
from pathlib import Path

import pandas as pd
import torch
import yaml

from movie_recommender.evaluation.evaluator import load_evaluation_data
from movie_recommender.models.popularity import MostPopular
from movie_recommender.training.baselines import build_model, evaluate_model, load_dataset


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--config", type=Path, help="Configuration for direct Most Popular evaluation")
    mode.add_argument("--run-dir", type=Path, help="Evaluate a saved training run")
    parser.add_argument("--split", choices=("val", "test"), default="val")
    parser.add_argument("--output", type=Path, help="Optional path for the JSON report")
    args = parser.parse_args()
    try:
        config_path = args.run_dir / "config.yaml" if args.run_dir else args.config or Path("configs/popularity.yaml")
        config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
        if not args.run_dir and config["model"]["name"] != "most_popular":
            raise ValueError("For a trained model, pass --run-dir pointing to its checkpoint directory")
        processed_dir, manifest, dataset_id = load_dataset(config, args.split)
        data = load_evaluation_data(processed_dir, args.split)
        model_info = {"model": "most_popular"}
        if args.run_dir:
            checkpoint = torch.load(args.run_dir / "best_model.pt", map_location="cpu", weights_only=True)
            if checkpoint["dataset_id"] != dataset_id or checkpoint["model"] != config["model"]:
                raise ValueError("Checkpoint does not match the dataset or saved model configuration")
            model = build_model(config["model"], manifest, processed_dir)
            model.load_state_dict(checkpoint["state_dict"])
            model_info = {"model": config["model"]["name"], "best_epoch": checkpoint["epoch"]}
        else:
            train = pd.read_csv(processed_dir / "train.csv", usecols=["movie_id", "rating"])
            item_index = {movie: index for index, movie in enumerate(data.movie_ids)}
            positive = train.loc[train["rating"].ge(manifest["positive_threshold"]), "movie_id"]
            model = MostPopular(len(data.movie_ids))
            model.fit(torch.tensor(positive.map(item_index).to_numpy(), dtype=torch.long))

        report = evaluate_model(model, data, config["evaluation"])
        result = json.dumps({**model_info, "positive_threshold": manifest["positive_threshold"],
                             "cutoffs_unix_seconds": manifest["cutoffs_unix_seconds"], **report}, indent=2)
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(result + "\n", encoding="utf-8")
    except (OSError, ValueError, TypeError, KeyError, RuntimeError, yaml.YAMLError) as exc:
        parser.exit(1, f"Evaluation failed: {exc}\n")
    print(result)


if __name__ == "__main__":
    main()
