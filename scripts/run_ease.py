"""Fit or reload a standalone MovieLens EASE run."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import yaml
from scipy.sparse import csr_matrix

from movie_recommender.models.ease import EASE
from movie_recommender.evaluation.evaluator import evaluate, load_evaluation_data
from movie_recommender.training.baselines import load_dataset


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["fit", "evaluate"])
    parser.add_argument("--run-dir", type=Path, default=Path("outputs/ease_run_001"))
    parser.add_argument("--config", type=Path, help="Configuration for fit")
    parser.add_argument("--split", choices=["val", "test"], default="val")
    args = parser.parse_args()
    run = args.run_dir
    fitting = args.action == "fit"
    if fitting and (run.exists() or args.split != "val"):
        parser.error("Fit requires a fresh run directory and validation split")
    if not fitting and args.config:
        parser.error("Evaluate uses the configuration saved in --run-dir")
    config_path = (args.config or Path("configs/ease.yaml")) if fitting else run / "config.yaml"
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if config["model"]["name"] != "ease":
        parser.error("Expected an EASE configuration")
    processed, manifest, dataset_id = load_dataset(config, args.split)
    data = load_evaluation_data(processed, args.split)
    train = pd.read_csv(processed / "train.csv", usecols=["user_id", "movie_id", "rating"])
    likes = train.loc[train.rating >= manifest["positive_threshold"]]
    user_map = json.loads((processed / "user_mapping.json").read_text(encoding="utf-8"))
    users = likes.user_id.map({int(key): value for key, value in user_map.items()})
    items = likes.movie_id.map({item: idx for idx, item in enumerate(data.movie_ids)})
    history = csr_matrix((np.ones(len(likes), dtype=np.float32), (users, items)),
                         shape=(manifest["n_users"], manifest["n_items"]))
    ridge = config["model"]["regularization"]
    if fitting:
        model = EASE(history, ridge)
        scorer = model.score_candidates
    else:
        with np.load(run / "model.npz", allow_pickle=False) as saved:
            if saved["dataset_id"].item() != dataset_id or saved["ridge"].item() != ridge:
                parser.error("Saved weights do not match the dataset or configuration")
            weights = saved["weights"]
        if weights.shape != (history.shape[1], history.shape[1]):
            parser.error("Invalid EASE weights shape")

        def scorer(user_ids, item_ids):
            return (history[user_ids] @ weights)[:, item_ids]

    settings = config["evaluation"]
    report = evaluate(scorer, data, top_k=settings["top_k"], user_batch_size=settings["user_batch_size"])
    result = json.dumps({"model": "ease", "regularization": ridge, **report}, indent=2)
    if fitting:
        run.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=run.parent) as temp:
            staged = Path(temp) / "run"
            staged.mkdir()
            np.savez(staged / "model.npz", weights=model.weights, dataset_id=dataset_id, ridge=ridge)
            (staged / "config.yaml").write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
            (staged / "validation_metrics.json").write_text(result + "\n", encoding="utf-8")
            staged.rename(run)
    print(result)


if __name__ == "__main__":
    main()
