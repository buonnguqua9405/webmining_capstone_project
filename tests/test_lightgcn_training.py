import numpy as np
import torch

from movie_recommender.data.graph import build_normalized_adjacency
from movie_recommender.data.sampler import BPRSampler
from movie_recommender.models.lightgcn import LightGCN
from movie_recommender.training.baselines import train_bpr_epoch


def test_bpr_updates_neighbor_outside_sampled_triple():
    # User 1 connects to the positive item, but only user 0 supplies a training triple.
    graph = build_normalized_adjacency(torch.tensor([0, 1]), torch.tensor([0, 0]), n_users=2, n_items=2)
    model = LightGCN(graph, n_users=2, n_items=2, embedding_dim=2, num_layers=1)
    with torch.no_grad():
        model.users.weight.fill_(0.5)
        model.items.weight.fill_(0.2)
    sampler = BPRSampler(np.array([[0, 0]]), np.array([[0, 0], [1, 0]]), 2, 2)
    before = model.users.weight[1].detach().clone()
    settings = {"batch_size": 1, "l2_reg": 0.0}
    train_bpr_epoch(model, torch.optim.SGD(model.parameters(), lr=0.1), sampler,
                    np.random.default_rng(42), settings, "cpu")
    assert not torch.equal(model.users.weight[1], before)


def test_negative_count_preserves_train_history_mask():
    pairs = np.array([[0, 0], [1, 1]])
    sampler = BPRSampler(pairs, pairs, 2, 2)
    batches = sampler.batches(2, np.random.default_rng(42), negatives_per_positive=3)
    triples = sorted(triple for batch in batches for triple in zip(*batch))
    assert triples == [(0, 0, 1)] * 3 + [(1, 1, 0)] * 3


def test_popularity_mix_prefers_frequent_unseen_items_and_masks_low_ratings():
    # User 0 rated item 3 low. Item 1 has many more train positives than item 2.
    positives = np.array([[0, 0], [1, 2]] + [[u, 1] for u in range(2, 102)])
    history = np.vstack((positives, [0, 3]))
    sampler = BPRSampler(positives, history, 102, 4, popularity_mix=0.5)
    draws = []
    for users, _, negatives in sampler.batches(2048, np.random.default_rng(42), 1000):
        draws.extend(negatives[users == 0])
    assert set(draws) == {1, 2}
    assert draws.count(1) > 2 * draws.count(2)
