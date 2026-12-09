"""LightGCN for collaborative filtering on a user–movie graph."""

import torch
from torch import nn


class LightGCN(nn.Module):
    """Learn ID embeddings and average their representations across graph layers.

    The normalized graph uses user nodes first and movie nodes second. Movie
    IDs passed to scoring methods are local item indices, without the offset.
    """

    def __init__(
        self,
        adjacency: torch.Tensor,
        *,
        n_users: int,
        n_items: int,
        embedding_dim: int = 64,
        num_layers: int = 2,
    ) -> None:
        super().__init__()
        if any(type(value) is not int or value < 1 for value in (n_users, n_items, embedding_dim)):
            raise ValueError("User count, item count, and embedding dimension must be positive integers")
        if type(num_layers) is not int or num_layers < 0:
            raise ValueError("num_layers must be a nonnegative integer")
        n_nodes = n_users + n_items
        if adjacency.layout != torch.sparse_coo or adjacency.shape != (n_nodes, n_nodes):
            raise ValueError("Expected a sparse COO adjacency of shape [n_users + n_items, n_users + n_items]")
        if adjacency.sparse_dim() != 2 or not adjacency.is_floating_point():
            raise ValueError("Expected a floating-point adjacency with two sparse dimensions")

        self.n_users = n_users
        self.n_items = n_items
        self.num_layers = num_layers
        # Rebuild the graph from the matching train split when loading weights.
        self.register_buffer("adjacency", adjacency.detach().coalesce(), persistent=False)
        self.users = nn.Embedding(n_users, embedding_dim, device=adjacency.device, dtype=adjacency.dtype)
        self.items = nn.Embedding(n_items, embedding_dim, device=adjacency.device, dtype=adjacency.dtype)
        nn.init.normal_(self.users.weight, std=0.1)
        nn.init.normal_(self.items.weight, std=0.1)

    def compute_embeddings(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Return user and movie embeddings after averaging layers 0 through L."""
        layer = torch.cat((self.users.weight, self.items.weight), dim=0)
        combined = layer
        for _ in range(self.num_layers):
            layer = torch.sparse.mm(self.adjacency, layer)
            combined = combined + layer
        return (combined / (self.num_layers + 1)).split((self.n_users, self.n_items), dim=0)

    def forward(self) -> tuple[torch.Tensor, torch.Tensor]:
        return self.compute_embeddings()

    def score(
        self,
        user_ids: torch.Tensor,
        item_ids: torch.Tensor,
        *,
        embeddings: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        """Return the dot product for each aligned user–movie pair."""
        users, items = self.compute_embeddings() if embeddings is None else embeddings
        return (users[user_ids] * items[item_ids]).sum(dim=-1)

    def score_candidates(
        self,
        user_ids: torch.Tensor,
        item_ids: torch.Tensor,
        *,
        embeddings: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        """Return a [batch_users, candidate_items] matrix of scores.

        Pass embeddings computed once per evaluation run to reuse them across
        batches. During training, recompute them after each optimizer update.
        """
        users, items = self.compute_embeddings() if embeddings is None else embeddings
        return users[user_ids] @ items[item_ids].T
