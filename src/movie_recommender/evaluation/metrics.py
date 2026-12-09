"""Binary relevance metrics for one user's ranked list of unique items."""

from math import log2


def ranking_metrics(ranked_items, relevant_items, top_k):
    """Compute Recall and NDCG at each cutoff for a nonempty ground truth."""
    if not relevant_items:
        raise ValueError("Ranking metrics require at least one relevant item")

    gains = [0.0]
    hits = [0]
    for rank, item in enumerate(ranked_items, start=1):
        relevant = item in relevant_items
        hits.append(hits[-1] + relevant)
        gains.append(gains[-1] + relevant / log2(rank + 1))

    result = {}
    for k in top_k:
        length = min(k, len(ranked_items))
        ideal_gain = sum(1 / log2(rank + 1) for rank in range(1, min(k, len(relevant_items)) + 1))
        result[f"recall@{k}"] = hits[length] / len(relevant_items)
        result[f"ndcg@{k}"] = gains[length] / ideal_gain
    return result
