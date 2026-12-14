"""Evidence-retention policy, independent from benchmark reference answers.

Qwen is a noisy relevance estimator, so its negative judgements do not remove
high-ranking passages from the cross-encoder. This is an *evidence selection*
policy, not a truth or sufficiency decision.
"""

def select_evidence_indices(documents, qwen_indices, *, max_keep=5, protect_top=2):
    """Return (one-based selected indices, rescued) ordered by original rerank.

    The two selectors are complementary: the high-ranked reranker protects
    recall and Qwen selects less-obvious partial facts. There is no access to
    benchmark gold labels, expected sources, or answers.
    """
    n = len(documents)
    if not n:
        return [], False
    max_keep = max(1, min(n, int(max_keep)))
    protect_top = max(0, min(n, int(protect_top), max_keep))
    accepted = {i for i in qwen_indices if type(i) is int and 1 <= i <= n}
    rankings = sorted(range(n), key=lambda i: (documents[i].metadata.get('retrieval_rank', i), i))
    protected = {i + 1 for i in rankings[:protect_top]}
    wanted = accepted | protected
    # For corrupted/no Qwen selection, preserve at least one best candidate.
    if not wanted:
        wanted = {rankings[0] + 1}
    # If the budget is exceeded, preserve the strongest ranked candidates first.
    chosen = [i + 1 for i in rankings if i + 1 in wanted][:max_keep]
    return chosen, bool(protected - accepted or not accepted)
