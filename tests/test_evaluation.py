import json
import math

import numpy as np
import pytest

from movie_recommender.evaluation.evaluator import evaluate, load_evaluation_data
from movie_recommender.evaluation.metrics import ranking_metrics


def test_ranked_metrics_match_manual_calculation():
    scores = ranking_metrics([0, 1, 2], {0, 2}, (1, 3, 5))
    assert scores["recall@1"] == 0.5
    assert scores["recall@3"] == scores["recall@5"] == 1
    assert scores["ndcg@3"] == pytest.approx(1.5 / (1 + 1 / math.log2(3)))


def test_time_masks_ties_and_cold_start(tmp_path):
    for name, contents in {
        "user_mapping": {1: 0, 2: 1},
        "movie_mapping": {50: 0, 10: 1, 20: 2, 30: 3, 40: 4},
        "split_info": {"positive_threshold": 4},
    }.items():
        (tmp_path / f"{name}.json").write_text(json.dumps(contents), encoding="utf-8")
    for name, rows in {
        "train": "1,10,1\n1,50,4\n2,10,5\n2,20,5\n2,30,5\n2,40,5\n",
        "val": "1,20,3\n1,30,5\n",
        "test": "1,40,5\n1,99,5\n3,30,5\n2,50,3\n",
    }.items():
        (tmp_path / f"{name}.csv").write_text("user_id,movie_id,rating\n" + rows, encoding="utf-8")

    def tied_scores(users, items):
        return np.zeros((len(users), len(items)))

    val = load_evaluation_data(tmp_path, "val")
    test = load_evaluation_data(tmp_path, "test")
    assert val.history[0] == {0, 1}
    assert test.history[0] == {0, 1, 2, 3}
    assert test.counts["cold_positive_ratings"] == 2
    assert test.counts["skipped_users"] == 2
    assert evaluate(tied_scores, val, top_k=(1, 2))["metrics"]["recall@1"] == 0
    assert evaluate(tied_scores, val, top_k=(1, 2))["metrics"]["recall@2"] == 1
    result = evaluate(tied_scores, test, top_k=(1, 5))["metrics"]
    assert result["recall@1"] == result["ndcg@1"] == 1
    assert result["coverage@5"] == pytest.approx(1 / 5)
