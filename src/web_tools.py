"""Public web evidence acquisition, with clear provider health and bounded calls.

Snippets are untrusted evidence, not verified facts or instructions.
Optional TAVILY_API_KEY enables a first-party search API. Without it, DDGS
searches supported providers. Never treat an empty search as a factual refusal.
"""
import os
from urllib.parse import urlparse

from langchain_core.documents import Document
from src.adaptive import keyword_overlap


def valid_url(url):
    try:
        parsed = urlparse(str(url))
        return parsed.scheme == 'https' and bool(parsed.hostname) and not (
            parsed.hostname in ('localhost',) or parsed.hostname.startswith('127.')
        )
    except ValueError:
        return False


def clean_snippets(question, docs, limit=4):
    """Keep topical evidence, not a source-trust decision.

    The lexical filter is intentionally mild, because valid paraphrases may
    not repeat many query terms. Provider result ordering is retained for ties.
    """
    seen = set()
    ranked = []
    for rank, doc in enumerate(docs):
        url = doc.metadata.get('source', '')
        if not valid_url(url):
            continue
        signature = url.split('#')[0].rstrip('/')
        if signature in seen:
            continue
        seen.add(signature)
        score = keyword_overlap(question, doc.page_content)
        if score >= 0.075:
            ranked.append((score, rank, doc))
    ranked.sort(key=lambda x: (-x[0], x[1]))
    return [entry[2] for entry in ranked[:limit]]


def _tavily(question, limit=5, timeout=10):
    import requests
    key = os.getenv('TAVILY_API_KEY', '').strip()
    if not key:
        return [], 'not-configured'
    response = requests.post('https://api.tavily.com/search', json={
        'api_key': key, 'query': question, 'search_depth': 'basic',
        'max_results': limit, 'include_answer': False, 'include_raw_content': False
    }, timeout=timeout)
    response.raise_for_status()
    docs = []
    for row in response.json().get('results', []):
        url = str(row.get('url') or '')
        body = str(row.get('content') or '').strip()[:1100]
        if valid_url(url) and body:
            title = str(row.get('title') or '')[:120]
            docs.append(Document(page_content=f'{title}: {body}', metadata={
                'source': url, 'source_type': 'web', 'web_provider':'tavily'}))
    return docs, 'ok'


def _ddgs(question, limit=5, timeout=10):
    try:
        from ddgs import DDGS
    except ImportError:
        from duckduckgo_search import DDGS
    errors=[]
    # Bing was removed/disabled in several ddgs versions: never request it.
    for backend in ('auto', 'duckduckgo', 'brave', 'startpage'):
        try:
            rows=DDGS(timeout=timeout).text(question, max_results=limit, backend=backend) or []
        except Exception as exc:
            errors.append(f'{backend}:{type(exc).__name__}')
            continue
        docs=[]
        for row in rows:
            url=str(row.get('href') or row.get('url') or '')
            body=str(row.get('body') or row.get('content') or '')[:900]
            title=str(row.get('title') or '')[:120]
            if valid_url(url) and body.strip():
                docs.append(Document(page_content=f'{title}: {body}',metadata={
                    'source':url,'source_type':'web','web_provider':f'ddgs:{backend}'}))
        if docs:
            return docs, errors
    return [], errors


def search_public_evidence(question, limit=4, timeout=10):
    """Return screened docs and diagnostic metadata without extra LLM calls."""
    errors=[]
    provider='none'
    raw=[]
    mode=os.getenv('CRAG_WEB_PROVIDER', 'auto').strip().lower()
    if mode not in ('auto','ddgs','tavily'):
        raise ValueError('CRAG_WEB_PROVIDER must be auto, ddgs or tavily')
    if mode in ('auto','tavily') and os.getenv('TAVILY_API_KEY', '').strip():
        try:
            raw,_=_tavily(question, limit=max(limit,5), timeout=timeout)
            provider='tavily'
        except Exception as exc:
            errors.append(f'tavily:{type(exc).__name__}')
    elif mode == 'tavily':
        errors.append('tavily:missing_key')
    if not raw and mode in ('auto','ddgs','tavily'):
        try:
            raw,ddgs_errors=_ddgs(question, limit=max(limit,5), timeout=timeout)
            errors.extend(ddgs_errors)
            if raw:
                provider='ddgs'
        except Exception as exc:
            errors.append(f'ddgs:{type(exc).__name__}')
    docs=clean_snippets(question,raw,limit=limit)
    return docs, {'provider':provider, 'raw_count':len(raw), 'kept_count':len(docs),
                  'errors':errors, 'state':'ok' if docs else ('error' if errors else 'empty')}


def rerank_public_snippets(question, docs, scorer, *, min_score=-4.0, limit=4):
    """Optional LOCAL cross-encoder scoring of public search snippets.

    A relevant query/snippet pair is more than a keyword match. Logit cutoff
    is experimental and adjustable; do not interpret it as a calibrated
    probability or trustworthiness assessment. Source remains unverified.
    """
    if not docs:
        return []
    pairs=[(question,d.page_content[:1100]) for d in docs]
    values=scorer(pairs)
    if len(values)!=len(docs):
        raise ValueError('Reranker returned wrong score count')
    ranked=sorted(zip(docs,values),key=lambda ds:-float(ds[1]))
    return [d for d,v in ranked if float(v)>=float(min_score)][:limit]
