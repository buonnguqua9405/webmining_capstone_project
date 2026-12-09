"""Sample negatives from catalog movies absent from the user's train history."""

import numpy as np


class BPRSampler:
    def __init__(self, positives, history, n_users, n_items, *, popularity_mix=0.0):
        self.n_items = n_items
        if not 0 <= popularity_mix < 1:
            raise ValueError("popularity_mix must be in [0, 1)")
        self.probabilities = None
        seen = np.unique(history[:, 0] * n_items + history[:, 1])
        self.seen = np.append(seen, n_users * n_items)
        history_sizes = np.bincount(seen // n_items, minlength=n_users)
        eligible = history_sizes[positives[:, 0]] < n_items
        self.positives = positives[eligible]
        self.skipped_positives = int((~eligible).sum())
        if not len(self.positives):
            raise ValueError("No train positives have an eligible negative movie")
        if popularity_mix:
            # Smooth train popularity so blockbusters don't dominate the draws.
            weights = np.sqrt(np.bincount(positives[:, 1], minlength=n_items))
            self.probabilities = (1 - popularity_mix) / n_items + popularity_mix * weights / weights.sum()

    def batches(self, batch_size, rng, negatives_per_positive=1):
        # Each positive occurs exactly this many times, with a fresh negative draw.
        order = rng.permutation(len(self.positives) * negatives_per_positive) % len(self.positives)
        for start in range(0, len(order), batch_size):
            users, positives = self.positives[order[start:start + batch_size]].T
            negatives = self._draw(rng, len(users))
            # Redraw from the same distribution until every item is unseen in train.
            rejected = self._seen_pairs(users, negatives)
            while rejected.any():
                negatives[rejected] = self._draw(rng, int(rejected.sum()))
                rejected = self._seen_pairs(users, negatives)
            yield users, positives, negatives

    def _draw(self, rng, size):
        if self.probabilities is None:
            return rng.integers(self.n_items, size=size)
        return rng.choice(self.n_items, size=size, p=self.probabilities)

    def _seen_pairs(self, users, items):
        keys = users * self.n_items + items
        return self.seen[self.seen.searchsorted(keys)] == keys
