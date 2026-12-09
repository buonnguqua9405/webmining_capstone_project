"""Validate MovieLens 1M and prepare a chronological Top-K benchmark."""

import hashlib
import json
import math
from itertools import accumulate
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd


RATING_COLUMNS = ["user_id", "movie_id", "rating", "timestamp"]
SPLIT_NAMES = ("train", "val", "test")


def read_dat(path, columns, integer_columns):
    """Parse exact :: delimiters and report the line of malformed records."""
    rows = []
    with path.open(encoding="latin-1") as source:
        for line_number, line in enumerate(source, start=1):
            fields = line.rstrip("\r\n").split("::")
            if len(fields) != len(columns) or any(not field.strip() for field in fields):
                raise ValueError(f"{path.name}:{line_number}: invalid record layout")
            try:
                rows.append(tuple(int(value) if name in integer_columns else value
                                  for name, value in zip(columns, fields)))
            except ValueError as exc:
                raise ValueError(f"{path.name}:{line_number}: expected integer") from exc
    if not rows:
        raise ValueError(f"{path.name}: empty file")
    return pd.DataFrame.from_records(rows, columns=columns)


def validate_ratings(ratings, movies, users):
    for table, key in [(movies, "movie_id"), (users, "user_id")]:
        if not table[key].is_unique or not table[key].gt(0).all():
            raise ValueError(f"Invalid or duplicate metadata ID: {key}")
        unknown = ratings.loc[~ratings[key].isin(table[key]), key]
        if not unknown.empty:
            raise ValueError(f"Ratings reference an unknown {key}: {unknown.iloc[0]}")
    if not ratings["rating"].between(1, 5).all() or not ratings["timestamp"].ge(0).all():
        raise ValueError("Expected ratings in [1, 5] and nonnegative timestamps")
    if ratings.duplicated(["user_id", "movie_id"]).any():
        raise ValueError("Duplicate user-movie ratings")


def split_by_time(ratings, ratios):
    """Move an entire timestamp group to the later split at each boundary."""
    if (len(ratios) != 3 or any(type(r) not in (int, float) or not 0 < r < 1 for r in ratios)
            or not math.isclose(sum(ratios), 1.0)):
        raise ValueError("split_ratios must contain three positive ratios summing to 1")
    ordered = ratings.sort_values(["timestamp", "user_id", "movie_id"])
    times = ordered["timestamp"].to_numpy()
    if len(times) < 3:
        raise ValueError("At least three ratings are required for a three-way split")
    first_ratio, second_ratio, _ = accumulate(ratios)
    first = int(times[int(len(times) * first_ratio)])
    second = int(times[int(len(times) * second_ratio)])
    left, right = times.searchsorted([first, second], side="left")
    if not 0 < left < right < len(times):
        raise ValueError("Timestamp groups leave an empty split. Adjust split_ratios.")
    return (first, second), dict(zip(SPLIT_NAMES, (ordered.iloc[:left], ordered.iloc[left:right], ordered.iloc[right:])))


def build_genre_features(movies, movie_mapping):
    genres = sorted({genre for value in movies["genres"] for genre in value.split("|")})
    genre_index = {genre: idx for idx, genre in enumerate(genres)}
    features = np.zeros((len(movie_mapping), len(genres)), dtype=np.float32)
    for movie_id, value in movies[["movie_id", "genres"]].itertuples(index=False, name=None):
        if movie_id in movie_mapping:
            features[movie_mapping[movie_id], [genre_index[genre] for genre in value.split("|")]] = 1
    return features, {"feature_type": "genre_multi_hot", "genres": genres, "row_index": "item_idx"}


def summarize_split(rows, threshold, user_mapping, movie_mapping):
    positive = rows.loc[rows["rating"].ge(threshold)]
    known_users = positive["user_id"].isin(user_mapping.keys())
    known_movies = positive["movie_id"].isin(movie_mapping.keys())
    warm = known_users & known_movies
    return {
        "ratings": len(rows),
        "positive_ratings": len(positive),
        "warm_positive_ratings": int(warm.sum()),
        "warm_users_with_positives": int(positive.loc[warm, "user_id"].nunique()),
        "excluded_positive_ratings": int((~warm).sum()),
        "excluded_users_with_positives": int(positive.loc[~known_users, "user_id"].nunique()),
        "excluded_movies_with_positives": int(positive.loc[~known_movies, "movie_id"].nunique()),
    }


def sha256(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def prepare_data(raw_dir: Path, output_dir: Path, *, threshold: int, ratios):
    """Write split CSVs, train mappings, aligned genre features and a manifest."""
    if type(threshold) is not int or not 1 <= threshold <= 5:
        raise ValueError("positive_threshold must be an integer in [1, 5]")
    raw_files = {name: raw_dir / f"{name}.dat" for name in ("ratings", "movies", "users")}
    ratings = read_dat(raw_files["ratings"], RATING_COLUMNS, set(RATING_COLUMNS))
    movies = read_dat(raw_files["movies"], ["movie_id", "title", "genres"], {"movie_id"})
    users = read_dat(raw_files["users"], ["user_id", "gender", "age", "occupation", "zip_code"],
                     {"user_id", "age", "occupation"})
    validate_ratings(ratings, movies, users)
    (t1, t2), splits = split_by_time(ratings, ratios)
    train_positive = splits["train"].loc[splits["train"]["rating"].ge(threshold)]
    if train_positive.empty:
        raise ValueError("Train has no positive ratings at the configured threshold")
    user_mapping = {int(value): idx for idx, value in enumerate(sorted(train_positive["user_id"].unique()))}
    movie_mapping = {int(value): idx for idx, value in enumerate(sorted(train_positive["movie_id"].unique()))}
    features, schema = build_genre_features(movies, movie_mapping)

    info = {
        "preprocessing_version": 1,
        "split_method": "global_time",
        "split_ratios": list(ratios),
        "cutoffs_unix_seconds": {"validation_start": t1, "test_start": t2},
        "positive_threshold": threshold,
        "n_users": len(user_mapping),
        "n_items": len(movie_mapping),
        "raw_sha256": {path.name: sha256(path) for path in raw_files.values()},
        "splits": {name: summarize_split(rows, threshold, user_mapping, movie_mapping)
                   for name, rows in splits.items()},
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    # Stage generation first, then publish individual files with the manifest last.
    with TemporaryDirectory(prefix=".prepare-", dir=output_dir) as temporary:
        staged = Path(temporary)
        for name, rows in splits.items():
            rows.to_csv(staged / f"{name}.csv", index=False)
        np.save(staged / "movie_features.npy", features, allow_pickle=False)
        for name, payload in [("user_mapping", user_mapping), ("movie_mapping", movie_mapping),
                              ("feature_schema", schema)]:
            (staged / f"{name}.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        info["artifact_sha256"] = {file.name: sha256(file) for file in sorted(staged.iterdir())}
        manifest = staged / "split_info.json"
        manifest.write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
        for name in info["artifact_sha256"]:
            (staged / name).replace(output_dir / name)
        manifest.replace(output_dir / manifest.name)
    return info
