"""Compare a LightGCN checkpoint, train-only EASE and their equal-weight blend on validation."""

import argparse
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from scipy.sparse import csr_matrix

from movie_recommender.evaluation.evaluator import evaluate, load_evaluation_data
from movie_recommender.models.ease import EASE, standardized
from movie_recommender.training.baselines import build_model, load_dataset


@torch.inference_mode()
def compare(run, regularization):
    config = yaml.safe_load((run / "config.yaml").read_text(encoding="utf-8"))
    processed, manifest, dataset_id = load_dataset(config, "val")
    checkpoint = torch.load(run / "best_model.pt", map_location="cpu", weights_only=True)
    if (checkpoint["dataset_id"] != dataset_id or checkpoint["model"] != config["model"]
            or config["model"]["name"] != "lightgcn"):
        raise ValueError("Expected a matching LightGCN run and processed dataset")
    data = load_evaluation_data(processed, "val")
    model = build_model(config["model"], manifest, processed)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    embeddings = model.compute_embeddings()

    train = pd.read_csv(processed / "train.csv", usecols=["user_id", "movie_id", "rating"])
    likes = train.loc[train.rating >= manifest["positive_threshold"]]
    user_map = json.loads((processed / "user_mapping.json").read_text(encoding="utf-8"))
    users = likes.user_id.map({int(k): v for k, v in user_map.items()}).to_numpy()
    items = likes.movie_id.map({item: i for i, item in enumerate(data.movie_ids)}).to_numpy()
    history = csr_matrix((np.ones(len(likes), dtype=np.float32), (users, items)),
                         shape=(manifest["n_users"], manifest["n_items"]))
    ease = EASE(history, regularization)

    def graph_score(users, items):
        return model.score_candidates(torch.from_numpy(users), torch.from_numpy(items), embeddings=embeddings).numpy()

    def blend(users, items):
        return 0.5 * standardized(graph_score(users, items)) + 0.5 * standardized(ease.score_candidates(users, items))

    report = {"run": str(run), "epoch": checkpoint["epoch"], "split": "val", "ridge": regularization,
              "ease_weight": 0.5, "counts": data.counts, "groups": {}}
    degree = np.diff(history.indptr)
    def history_blend(users, items):
        scores = graph_score(users, items).astype(np.float64)
        active = degree[users] >= 100
        if active.any():
            scores[active] = (0.5 * standardized(scores[active]) +
                              0.5 * standardized(ease.score_candidates(users[active], items)))
        return scores

    # Exploratory rule suggested by the validation subgroup analysis.
    report["history_blend_min_train_positives"] = 100
    for group, lower, upper in [("all", 0, np.inf), ("1-19", 1, 20), ("20-99", 20, 100), ("100+", 100, np.inf)]:
        truth = {u: liked for u, liked in data.relevant.items() if lower <= degree[u] < upper}
        if not truth:
            continue
        subset = replace(data, relevant=truth)
        result = {"evaluated_users": len(truth)}
        for name, scorer in [("lightgcn", graph_score), ("ease", ease.score_candidates), ("blend", blend),
                             ("history_blend", history_blend)]:
            result[name] = evaluate(scorer, subset, top_k=config["evaluation"]["top_k"],
                                    user_batch_size=config["evaluation"]["user_batch_size"])["metrics"]
        report["groups"][group] = result
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--regularization", type=float, default=500.0)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = json.dumps(compare(args.run_dir, args.regularization), indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(result + "\n", encoding="utf-8")
    print(result)
