"""Collaborative filtering with user and movie embeddings."""

from torch import nn


class MatrixFactorization(nn.Module):
    def __init__(self, n_users, n_items, embedding_dim):
        super().__init__()
        self.users = nn.Embedding(n_users, embedding_dim)
        self.items = nn.Embedding(n_items, embedding_dim)
        nn.init.normal_(self.users.weight, std=0.1)
        nn.init.normal_(self.items.weight, std=0.1)

    def score(self, user_ids, item_ids):
        return (self.users(user_ids) * self.items(item_ids)).sum(dim=-1)

    def score_candidates(self, user_ids, item_ids):
        return self.users(user_ids) @ self.items(item_ids).T
