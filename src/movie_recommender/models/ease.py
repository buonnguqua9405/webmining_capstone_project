"""EASE item-item recommendation from a binary train interaction matrix."""

import numpy as np
from scipy.linalg import cho_factor, cho_solve


class EASE:
    def __init__(self, positives, regularization=500.0):
        if not np.isfinite(regularization) or regularization <= 0:
            raise ValueError("regularization must be positive and finite")
        self.history = positives.tocsr().astype(np.float32)
        gram = (self.history.T @ self.history).toarray().astype(np.float64)
        gram.flat[::gram.shape[0] + 1] += regularization
        inverse = cho_solve(cho_factor(gram), np.eye(gram.shape[0]))
        weights = -inverse / inverse.diagonal()[None, :]
        np.fill_diagonal(weights, 0.0)
        self.weights = weights.astype(np.float32)

    def score_candidates(self, users, items):
        return (self.history[users] @ self.weights)[:, items]


def standardized(scores):
    """Normalize per user across the full catalog before combining scorers."""
    return (scores - scores.mean(axis=1, keepdims=True)) / scores.std(axis=1, keepdims=True).clip(min=1e-8)
