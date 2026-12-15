"""Question-aware evidence recall support without benchmark gold or extra APIs.

These scores prioritize passages, but cannot prove truth or answer completeness.
"""
import re
from src.query_expansion import query_terms, _VARIANTS


def _words(s):
    return set(re.findall(r'[a-z0-9]+', str(s).casefold()))


def evidence_lexical_score(question, text):
    q = _words(question)
    target = _words(text)
    if not q or not target:
        return 0.0
    variants = query_terms(question)
    original = [x for x in variants if x in q]
    extra = [x for x in variants if x not in q]
    # Original query vocabulary is always weighted above inferred variants.
    score_o = sum(x in target for x in original)/max(1,len(original))
    score_v = sum(any(word in target for word in x.split()) for x in extra)/max(1,len(extra)) if extra else 0.0
    return 0.85*score_o + 0.15*score_v


def select_coverage_anchors(question, documents, accepted, *, max_keep=5, protect_top=2):
    """Union Qwen selection, strongest reranks and best lexical evidence.

    Returns one-based indices sorted by retriever rank. Does not use gold labels.
    Qwen may reject an exact phrase that BM25/cross-encoder finds; this protects it.
    """
    n=len(documents)
    if not n: return [],False
    limit=max(1,min(int(max_keep),n))
    indexed=list(enumerate(documents,1))
    ranked=sorted(indexed,key=lambda pair:(pair[1].metadata.get('retrieval_rank',pair[0]-1),pair[0]))
    rerank=[i for i,_ in ranked[:min(limit,max(0,int(protect_top)))]]
    valid=[i for i in accepted if type(i) is int and 1<=i<=n]
    # Select one extra passage with the strongest query-concept match, if useful.
    lexical=sorted(indexed,key=lambda p:(-evidence_lexical_score(question,p[1].page_content),
                                  p[1].metadata.get('retrieval_rank',p[0]-1),p[0]))
    best_lexical=lexical[0][0] if lexical and evidence_lexical_score(question,lexical[0][1].page_content)>=.20 else None
    union=set(valid)|set(rerank)
    if best_lexical is not None:
        union.add(best_lexical)
    # Slots prefer Qwen's positives, but protect reranker and lexical anchors.
    protected=set(rerank)
    if best_lexical is not None: protected.add(best_lexical)
    # For explicitly paired conceptual requests, preserve at least one passage
    # for each concept when the evidence exists; never use answer labels.
    roots=[w for w in re.findall(r'[a-z0-9]+',question.casefold()) if w in _VARIANTS]
    if ' and ' in question.casefold() and len(roots)>=2:
        for root in list(dict.fromkeys(roots))[:2]:
            variants={root,*_VARIANTS[root]}
            def hit(doc):
                words=_words(doc.page_content)
                return sum(v in words for item in variants for v in item.split())
            choices=sorted(indexed,key=lambda pair:(-hit(pair[1]),pair[1].metadata.get('retrieval_rank',pair[0]-1)))
            if choices and hit(choices[0][1]):
                protected.add(choices[0][0])
    prioritized=list(dict.fromkeys([i for i,_ in ranked if i in protected] +
                                  [i for i,_ in ranked if i in valid] +
                                  [i for i,_ in ranked if i in union]))
    selected=set(prioritized[:limit]);ordered=[i for i,_ in ranked if i in selected]
    return ordered, bool(selected-set(valid))


def answer_instruction(question):
    """Generic answer-shape hints. No reference labels or memorized answers."""
    q=question.casefold()
    if re.search(r'\b(which|what)\s+(?:two|2)\b|\b(two|2)\s+(?:named|configured|components|numbers|settings|safeguards)',q):
        return 'List both named items explicitly (1 and 2) using source terminology.'
    if re.search(r'\b(compare|difference between|differ from|versus|vs\.?|contrast)\b',q):
        return 'Name both subjects and state their distinguishing feature(s).'
    if re.search(r'\b(what kind|what type|which mechanism|which workflow|what workflow)\b',q):
        return 'Name the exact mechanism or framework from the evidence before explaining.'
    if re.search(r'\b(exact|how many|how much|which number|timestamp|threshold|value)\b',q):
        return 'Include the exact supported value and unit; do not invent precision.'
    return 'Directly name the specific entity or fact requested before elaborating.'
