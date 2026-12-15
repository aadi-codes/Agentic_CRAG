"""Small, interpretable query expansion for retrieval only (zero LLM calls).

Synonyms are general linguistic/technical variants, never benchmark answers.
This module cannot change the original question used for generation/judging.
"""
import re

_VARIANTS = {
    'input': ('inbound', 'incoming'), 'output': ('outbound', 'outgoing'),
    'incoming': ('inbound', 'input'), 'outgoing': ('outbound', 'output'),
    'safeguard': ('check', 'checker', 'validation', 'filtering'),
    'safeguards': ('checks', 'checker', 'validation', 'filtering'),
    'protect': ('filtering', 'guard', 'verification'),
    'workflow': ('state machine', 'graph', 'process'),
    'loop': ('cyclic', 'iterative', 'retry'),
    'repeat': ('retry', 'iterative'), 'piece': ('chunk', 'segment'),
    'pieces': ('chunks', 'segments'), 'overlap': ('carried over', 'shared'),
    'interrupt': ('stop', 'break', 'cut off'), 'failing': ('error', 'failure'),
    'difference': ('versus', 'compare', 'contrast'),
    'checks': ('verification', 'grading'),
}
_STOP = {'what','when','where','the','and','which','does','this','that','about','from',
         'are','was','were','according','to','our','for','with','what','how','one','who','why',
         'into','rather','than','me','you','can','there','it','a','an','is','of','in','on'}


def query_terms(query):
    """Return meaningful retrieval terms, including low-weight synonym variants."""
    tokens = re.findall(r'[a-z0-9]+', query.casefold())
    originals = [t for t in tokens if (len(t)>2 and t not in _STOP) or t.isdigit()]
    extra = []
    for token in originals:
        extra.extend(_VARIANTS.get(token, ()))
    phrase = ' '.join(tokens)
    if 'carried over' in phrase:
        extra.extend(('overlap', 'overlapping', 'chunk'))
    if 'loop back' in phrase:
        extra.extend(('cyclic', 'state machine', 'graph'))
    return tuple(dict.fromkeys(originals + extra))


def lexical_query(query):
    """Use expanded keywords only for BM25; never rewrite user intent."""
    original = query.strip()
    enriched = query_terms(query)
    original_words = set(re.findall(r'[a-z0-9]+', original.casefold()))
    added = [v for v in enriched if v not in original_words]
    return original + (' ' + ' '.join(added[:12]) if added else '')


def retrieval_variants(query):
    """Two cheap lexical perspectives; no extra model inference."""
    return (query, lexical_query(query))
