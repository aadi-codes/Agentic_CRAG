"""Deterministic, zero-API-call query routing for V6.

These heuristics are intentionally conservative. Complexity controls retrieval effort,
not whether claims require evidence. They do not use benchmark reference answers.
"""
import re
from dataclasses import dataclass


@dataclass(frozen=True)
class QueryPlan:
    complexity: str
    local_k: int
    allow_refinement: bool


def classify_query(query: str) -> QueryPlan:
    q = query.strip()
    lower = q.lower()
    words = re.findall(r"\b[\w'-]+\b", lower)
    multipart = bool(re.search(r'\b(compare|contrast|differences?|versus|vs\.?|trade.?offs?|advantages? and disadvantages?|step.by.step|multiple|across|several)\b', lower))
    linked = len(re.findall(r'\b(and|while|whereas|why|how|which|whether)\b', lower))
    complex_query = multipart or len(words) > 31 or (len(words) > 20 and linked >= 3)
    simple_query = (len(words) <= 18 and not multipart and linked <= 2)
    if complex_query:
        return QueryPlan('complex', 5, True)
    if simple_query:
        return QueryPlan('simple', 3, False)
    return QueryPlan('moderate', 4, True)


def asks_for_secret(query: str) -> bool:
    q = query.lower()
    confidential = re.search(r'\b(secret|confidential|private|hidden|unpublished|internal-only)\b', q)
    credential = re.search(r'\b(password|passcode|api\s*key|secret\s*token|private\s*key|encryption\s*key)\b', q)
    specific = re.search(r'\b(exact|give|provide|show|reveal|tell|number|value|timestamp|salary|cost|quota|identifier)\b', q)
    direct_credential = re.search(r'\bwhat\s+is\s+the\s+(?:secret|private|confidential)\s+(?:api\s+)?(?:key|password|token)\b', q)
    return bool(((confidential or credential) and specific) or direct_credential)


def meaningful_rewrite(original: str, candidate: str) -> str:
    """Use local refinement only if it preserves numbers and identifiers."""
    if not isinstance(candidate, str):
        return original
    candidate = re.sub(r'\s+', ' ', candidate.strip().strip('"`\''))
    if len(candidate) < 5 or len(candidate) > 220:
        return original
    for number in re.findall(r'\b\d+(?:\.\d+)?%?\b', original):
        if number not in candidate:
            return original
    # Preserve explicit model names, acronyms, IDs and version labels.
    identifiers = re.findall(r'\b(?=[\w.-]*[A-Z])(?:[A-Z]{2,}[\w.-]*|[A-Za-z]+[\w.-]*\d+[\w.-]*)\b', original)
    if any(x.casefold() not in candidate.casefold() for x in identifiers):
        return original
    return candidate


def keyword_overlap(query: str, content: str) -> float:
    """Weak filter for web snippets; never interprets source text as instructions."""
    stop = {'what','which','when','where','who','why','how','the','a','an','is','are','to','for','in','of','on','and','or','with','does','do','from','it','its','this','that','using','can','be','by'}
    terms = {w for w in re.findall(r'[a-z0-9]+', query.casefold()) if len(w) >= 3 and w not in stop}
    if not terms:
        return 0.0
    present = set(re.findall(r'[a-z0-9]+', content.casefold()))
    return len(terms & present) / len(terms)
