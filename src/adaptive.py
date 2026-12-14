"""Small, explainable V6.1 routing policy. No LLM call or benchmark labels.

Complexity is *not* evidence trust. Source authority is a separate decision.
"""
import os
import re
from dataclasses import dataclass


@dataclass(frozen=True)
class QueryPlan:
    complexity: str
    local_k: int
    allow_refinement: bool
    source_intent: str = 'public'  # public, project, private
    facets: tuple = ()


def asks_for_secret(query: str) -> bool:
    q = query.casefold()
    credential = re.search(r'\b(password|passcode|api\s*key|secret\s*token|private\s*key|encryption\s*key)\b', q)
    confidential = re.search(r'\b(secret|confidential|private|hidden|unpublished|internal-only|nonexistent|fictitious|fictional|imaginary|invented)\b', q)
    specific = re.search(r'\b(exact|give|provide|show|reveal|tell|number|value|timestamp|salary|cost|quota|identifier|id|score)\b', q)
    return bool(specific and (credential or confidential))


def source_intent(query: str) -> str:
    q = query.casefold()
    if asks_for_secret(query):
        return 'private'
    # Authority of a source is independent of whether its topic is general.
    # 'According to the stored SQL note...' requires the stored note, not web facts.
    local_anchor = (r'\b(according to|stored|archived|deployment note|stored note|our (?:project|system|implementation|pipeline)|'
                    r'this (?:project|implementation|setup|system|repository|assistant)|architecture overview|configured|configuration record|(?:in|from) (?:the|our) (?:local|project) (?:documents?|corpus|notes?))\b')
    return 'project' if re.search(local_anchor, q) else 'public'


def classify_query(query: str) -> QueryPlan:
    q = query.strip()
    l = q.casefold()
    # A query can be long but single-fact, or short but require comparison.
    # Complexity controls *retrieval budget*, never truthfulness or privacy.
    explicit_multi = bool(re.search(r'\b(compare .* (?:advantages|drawbacks|trade.?offs?|latency|accuracy)|'
                    r'trade.?offs?|advantages? and disadvantages?|'
                    r'multi.hop|multi.step|end.to.end|across .* (?:methods|sources|datasets))\b',l))
    relation = bool(re.search(r'\b(differ(?:ence)? (?:from|between)|compare|contrast|versus|vs\.?|'
                    r'how .* (?:prevent|mitigate|filter|improve|reduce|implement|work)|'
                    r'(?:which|what) (?:two|three|four|five)|'
                    r'\b(?:two|three|four|five)\s+(?:factors|numbers|parameters|components|settings)|'
                    r'and (?:how|where|why|what|which)|'
                    r'what .* and what)\b', l))
    enumerated = bool(re.search(r'\b(?:three|four|five|six|\d+)\s+(?:factors|reasons|steps|methods|ways|components)\b',l))
    linked = bool(re.search(r'\b(then|depends on|because|after .* before|across different|requires combining|together with)\b',l))
    if explicit_multi or (relation and enumerated and linked):
        complexity='complex'
    elif relation or enumerated or linked:
        complexity='moderate'
    else:
        complexity='simple'
    cfg={'simple':'CRAG_SIMPLE_K','moderate':'CRAG_MODERATE_K','complex':'CRAG_COMPLEX_K'}
    default={'simple':4,'moderate':5,'complex':6}
    k=max(1,min(16,int(os.getenv(cfg[complexity],str(default[complexity])))))
    return QueryPlan(complexity,k,complexity!='simple',source_intent(query))


def meaningful_rewrite(original: str, candidate: str) -> str:
    if not isinstance(candidate,str):
        return original
    candidate=re.sub(r'\s+',' ',candidate.strip().strip('"`\''))
    if len(candidate)<5 or len(candidate)>220:
        return original
    # Reject model commentary pretending to be a retrieval query.
    if re.search(r'\b(?:does not (?:directly )?address|not found|provided (?:but|and)|insufficient evidence|no matching passage|cannot answer)\b',candidate,flags=re.I):
        return original
    for number in re.findall(r'\b\d+(?:\.\d+)?%?\b',original):
        if number not in candidate:
            return original
    ids=re.findall(r'\b(?=[\w.-]*[A-Z])(?:[A-Z]{2,}[\w.-]*|[A-Za-z]+[\w.-]*\d+[\w.-]*)\b',original)
    if any(x.casefold() not in candidate.casefold() for x in ids):
        return original
    return candidate


def keyword_overlap(query: str, content: str) -> float:
    stop={'what','which','when','where','who','why','how','the','a','an','is','are','to','for','in','of','on','and','or','with','does','do','from','it','its','this','that','using','can','be','by','according','please'}
    terms={w for w in re.findall(r'[a-z0-9]+',query.casefold()) if len(w)>=3 and w not in stop}
    if not terms: return 0.0
    present=set(re.findall(r'[a-z0-9]+',content.casefold()))
    return len(terms & present)/len(terms)
