"""Rank movies by the number of positive ratings in train."""

import torch
from torch import nn


class MostPopular(nn.Module):
    def __init__(self, n_items):
        super().__init__()
        self.register_buffer("counts", torch.zeros(n_items, dtype=torch.long))

    def fit(self, positive_items):
        counts = torch.bincount(positive_items.to(self.counts.device), minlength=len(self.counts))
        self.counts.copy_(counts)

    def score_candidates(self, user_ids, item_ids):
        return self.counts[item_ids].expand(len(user_ids), -1)
