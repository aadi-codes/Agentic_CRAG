"""Pure-Python BM25 and reciprocal rank fusion; independently testable."""
import math
import re
from collections import Counter


def tokens(text):
    return re.findall(r'[a-z0-9]+', text.casefold())


def bm25_rank(query, texts, k=12):
    docs = [Counter(tokens(t)) for t in texts]
    if not docs:
        return []
    sizes = [sum(d.values()) for d in docs]
    avg = max(sum(sizes)/len(docs), 1)
    terms = set(tokens(query))
    idf = {t: math.log(1 + (len(docs)-sum(t in d for d in docs)+.5)/(sum(t in d for d in docs)+.5)) for t in terms}
    scores = [sum(idf[t]*d[t]*2.5/(d[t]+1.5*(.25+.75*n/avg)) for t in terms if d[t]) for d,n in zip(docs,sizes)]
    return [i for i in sorted(range(len(docs)), key=lambda i: (-scores[i],i)) if scores[i]>0][:k]


def fuse_rankings(*rankings, limit=12):
    scores = {}
    for ranking in rankings:
        for rank, key in enumerate(dict.fromkeys(ranking), 1):
            scores[key] = scores.get(key, 0) + 1/(60+rank)
    return sorted(scores, key=lambda key: -scores[key])[:limit]
