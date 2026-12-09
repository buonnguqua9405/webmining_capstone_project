"""Full-catalog, warm-start evaluation for the MovieLens chronological split."""

import json
from dataclasses import dataclass
from itertools import islice
from pathlib import Path

import numpy as np
import pandas as pd

from movie_recommender.evaluation.metrics import ranking_metrics


@dataclass
class EvaluationData:
    split: str
    movie_ids: np.ndarray  # Original MovieID at each internal item index.
    history: dict[int, set[int]]
    relevant: dict[int, set[int]]
    counts: dict[str, int]


def _mapped_pairs(frame, user_mapping, movie_mapping):
    return pd.DataFrame({"user": frame["user_id"].map(user_mapping),
                         "item": frame["movie_id"].map(movie_mapping)})


def load_evaluation_data(processed_dir: Path, split: str) -> EvaluationData:
    if split not in {"val", "test"}:
        raise ValueError("Evaluation split must be val or test")

    def read_json(name):
        return json.loads((processed_dir / f"{name}.json").read_text(encoding="utf-8"))

    columns = ["user_id", "movie_id", "rating"]
    manifest = read_json("split_info")
    user_mapping = {int(key): value for key, value in read_json("user_mapping").items()}
    movie_mapping = {int(key): value for key, value in read_json("movie_mapping").items()}
    movie_ids = np.asarray(sorted(movie_mapping, key=movie_mapping.__getitem__), dtype=np.int64)
    if not np.array_equal([movie_mapping[key] for key in movie_ids], np.arange(len(movie_ids))):
        raise ValueError("Movie mapping must contain contiguous item indices")

    target = pd.read_csv(processed_dir / f"{split}.csv", usecols=columns)
    positive = target.loc[target["rating"].ge(manifest["positive_threshold"])]
    pairs = _mapped_pairs(positive, user_mapping, movie_mapping)
    warm = pairs.dropna().astype(np.int64)
    # History includes every past rating. Validation contributes to test masking only.
    history_splits = ("train",) if split == "val" else ("train", "val")
    eligible_users = set(warm["user"])
    history = {}
    for name in history_splits:
        frame = pd.read_csv(processed_dir / f"{name}.csv", usecols=["user_id", "movie_id"])
        previous = _mapped_pairs(frame, user_mapping, movie_mapping).dropna().astype(np.int64)
        for user, items in previous.loc[previous["user"].isin(eligible_users)].groupby("user")["item"]:
            history.setdefault(int(user), set()).update(items)

    relevant = {}
    masked_positives = 0
    for user, items in warm.groupby("user")["item"]:
        ground_truth = set(items) - history.get(user, set())
        masked_positives += len(items) - len(ground_truth)
        if ground_truth:
            relevant[int(user)] = ground_truth

    return EvaluationData(split, movie_ids, history, relevant, {
        "target_users": int(target["user_id"].nunique()),
        "target_users_with_positives": int(positive["user_id"].nunique()),
        "evaluated_users": len(relevant),
        "skipped_users": int(target["user_id"].nunique()) - len(relevant),
        "target_positive_ratings": len(positive),
        "cold_positive_ratings": len(positive) - len(warm),
        "masked_positive_ratings": masked_positives,
        "evaluated_positive_ratings": sum(map(len, relevant.values())),
        "catalog_size": len(movie_ids),
    })


def evaluate(score_candidates, data: EvaluationData, *, top_k=(10, 20), user_batch_size=256):
    """Score batches with a callable taking two arrays of internal IDs.

    The scorer returns a NumPy-compatible matrix of shape [users, items].
    A PyTorch adapter should return detached scores on the CPU.
    """
    top_k = tuple(top_k)
    if not top_k or any(type(k) is not int or k < 1 for k in top_k) or len(set(top_k)) != len(top_k):
        raise ValueError("top_k must contain distinct positive integers")
    if type(user_batch_size) is not int or user_batch_size < 1:
        raise ValueError("user_batch_size must be a positive integer")
    if not data.relevant:
        raise ValueError(f"No eligible users with relevant items in {data.split}")

    users = np.asarray(sorted(data.relevant), dtype=np.int64)
    # Stable sorting preserves ascending original MovieID when scores tie.
    candidates = np.argsort(data.movie_ids, kind="stable")
    metrics = {f"{name}@{k}": 0.0 for k in top_k for name in ("recall", "ndcg")}
    recommended = {k: set() for k in top_k}
    max_k = max(top_k)
    for start in range(0, len(users), user_batch_size):
        batch = users[start:start + user_batch_size]
        scores = np.asarray(score_candidates(batch, candidates), dtype=np.float64)
        if scores.shape != (len(batch), len(candidates)) or not np.isfinite(scores).all():
            raise ValueError("Expected a finite score matrix with shape [batch_users, catalog_size]")

        for user, row in zip(batch, scores):
            ordered = candidates[np.argsort(-row, kind="stable")]
            seen = data.history.get(user, set())
            ranked = list(islice((item for item in ordered if item not in seen), max_k))
            for name, value in ranking_metrics(ranked, data.relevant[user], top_k).items():
                metrics[name] += value
            for k, items in recommended.items():
                items.update(ranked[:k])

    return {
        "split": data.split,
        "candidate_policy": "train_positive_items",
        "counts": data.counts,
        "metrics": {**{name: value / len(users) for name, value in metrics.items()},
                    **{f"coverage@{k}": len(items) / len(candidates) for k, items in recommended.items()}},
    }
