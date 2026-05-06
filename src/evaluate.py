def mrr_at_k(results, qrels, k=5):
    """
    Mean Reciprocal Rank at k.

    results: dict query_id -> list of predicted pubkeys
    qrels: dict query_id -> correct pubkey
    """
    total_score = 0.0
    total_queries = 0

    for query_id, correct_pubkey in qrels.items():
        predictions = results.get(query_id, [])[:k]
        total_queries += 1

        score = 0.0
        for rank, predicted_pubkey in enumerate(predictions, start=1):
            if predicted_pubkey == correct_pubkey:
                score = 1.0 / rank
                break

        total_score += score

    if total_queries == 0:
        return 0.0

    return total_score / total_queries


def recall_at_k(results, qrels, k=100):
    """
    Recall at k.

    Checks whether the correct paper appears anywhere in the top-k retrieved papers.
    """
    hits = 0
    total = 0

    for query_id, correct_pubkey in qrels.items():
        predictions = results.get(query_id, [])[:k]
        total += 1

        if correct_pubkey in predictions:
            hits += 1

    if total == 0:
        return 0.0

    return hits / total


def save_trec_run(results, scores, output_path, system_name):
    """
    Save rankings in TREC format:

    query_id Q0 pubkey rank score system_name
    """
    with open(output_path, "w", encoding="utf-8") as f:
        for query_id, pubkeys in results.items():
            query_scores = scores.get(query_id, [])

            for rank, pubkey in enumerate(pubkeys, start=1):
                score = query_scores[rank - 1] if rank - 1 < len(query_scores) else 0.0
                f.write(f"{query_id} Q0 {pubkey} {rank} {score:.6f} {system_name}\n")
