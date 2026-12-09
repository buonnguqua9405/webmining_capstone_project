"""Build the normalized bipartite adjacency used by LightGCN."""

import json
from pathlib import Path

import pandas as pd
import torch

from movie_recommender.data.preprocess import sha256


def build_normalized_adjacency(
    user_indices: torch.Tensor,
    item_indices: torch.Tensor,
    *,
    n_users: int,
    n_items: int,
) -> torch.Tensor:
    """Return coalesced sparse COO D^(-1/2) A D^(-1/2) on the input device.

    Users occupy [0, n_users) and items occupy [n_users, n_users + n_items).
    Repeated interactions count as one edge. Isolated nodes remain zero rows.
    """
    if n_users <= 0 or n_items <= 0:
        raise ValueError("Expected positive user and movie counts")
    if user_indices.ndim != 1 or user_indices.shape != item_indices.shape:
        raise ValueError("Expected matching one-dimensional user and item index tensors")
    if user_indices.dtype != torch.long or item_indices.dtype != torch.long:
        raise ValueError("Graph indices must have dtype torch.long")
    if user_indices.device != item_indices.device:
        raise ValueError("Graph index tensors must be on the same device")
    if ((user_indices < 0) | (user_indices >= n_users)).any() or (
        (item_indices < 0) | (item_indices >= n_items)
    ).any():
        raise ValueError("Graph indices are outside the user or movie mapping")

    n_nodes = n_users + n_items
    # Encode pairs before duplicating edges so each interaction counts once in the degrees.
    pairs = (user_indices * n_items + item_indices).unique()
    users = pairs // n_items
    items = n_users + pairs % n_items
    source = torch.cat((users, items))
    destination = torch.cat((items, users))
    degrees = torch.bincount(source, minlength=n_nodes).float()
    # Clamping zeros avoids division by zero. No edge references an isolated node.
    inverse_sqrt = degrees.clamp_min(1).rsqrt()
    weights = inverse_sqrt[source] * inverse_sqrt[destination]
    return torch.sparse_coo_tensor(
        torch.stack((source, destination)), weights, (n_nodes, n_nodes), check_invariants=True
    ).coalesce()


def load_train_graph(processed_dir: str | Path) -> torch.Tensor:
    """Build the graph from the verified train split and its persistent ID maps."""
    directory = Path(processed_dir)
    manifest = json.loads((directory / "split_info.json").read_text(encoding="utf-8"))
    for name in ("train.csv", "user_mapping.json", "movie_mapping.json"):
        if sha256(directory / name) != manifest["artifact_sha256"][name]:
            raise ValueError(f"Processed artifact does not match split_info.json: {name}")

    def load_mapping(name, count):
        mapping = {int(key): value for key, value in json.loads(
            (directory / name).read_text(encoding="utf-8")
        ).items()}
        if sorted(mapping.values()) != list(range(count)):
            raise ValueError(f"Expected contiguous indices in {name}")
        return mapping

    n_users, n_items = manifest["n_users"], manifest["n_items"]
    users = load_mapping("user_mapping.json", n_users)
    movies = load_mapping("movie_mapping.json", n_items)
    train = pd.read_csv(directory / "train.csv", usecols=["user_id", "movie_id", "rating"])
    positive = train.loc[train["rating"].ge(manifest["positive_threshold"])]
    user_indices = positive["user_id"].map(users)
    item_indices = positive["movie_id"].map(movies)
    if user_indices.isna().any() or item_indices.isna().any():
        raise ValueError("A positive train rating references an ID outside the saved mappings")

    return build_normalized_adjacency(
        torch.tensor(user_indices.to_numpy(), dtype=torch.long),
        torch.tensor(item_indices.to_numpy(), dtype=torch.long),
        n_users=n_users,
        n_items=n_items,
    )
