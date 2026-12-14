"""Conservative, source-aware context packing and citation normalization.

No benchmark labels or gold answers are used to decide evidence relevance.
"""
import re
from langchain_core.documents import Document


def normalize_citations(text):
    """Canonicalize model variations such as [ S 1 ] without changing meaning."""
    if not isinstance(text, str):
        return text
    return re.sub(r'\[\s*[Ss]\s*(\d+)\s*\]', r'[S\1]', text)


def pack_evidence(docs, budget=2200, max_docs=6, same_source_cap=3):
    """Preserve ranked core evidence; prefer diverse passages once a source is well covered."""
    selected=[]
    seen=set()
    source_count={}
    total=0
    for d in docs:
        contents=d.page_content.strip()
        if not contents:
            continue
        source=d.metadata.get('source','unknown')
        key=(source,contents)
        if key in seen or source_count.get(source,0)>=same_source_cap:
            continue
        if total + len(contents)>budget:
            continue
        selected.append(d)
        seen.add(key)
        source_count[source]=source_count.get(source,0)+1
        total += len(contents)
        if len(selected)>=max_docs:
            break
    return selected


def combine_parent_passage(anchor, left=None, right=None, limit=550):
    """Create a single citeable passage from adjacent chunks of *one document*.

    The anchor is never dropped; adjacent fragments can only supplement it.
    """
    out=[anchor]
    for item in (left,right):
        if item is None:continue
        if item.metadata.get('source') != anchor.metadata.get('source'):
            continue
        if item.metadata.get('page',0) != anchor.metadata.get('page',0):
            continue
        out.append(item)
    out.sort(key=lambda d:int(d.metadata.get('part_index',0)))
    text='\n'.join(d.page_content.strip() for d in out)
    # Prefer keeping anchor if surrounding data would exceed budget.
    if len(text)>limit:
        text=anchor.page_content.strip()
    meta=dict(anchor.metadata)
    meta['parent_recovered']=len(out)>1 and text != anchor.page_content.strip()
    return Document(page_content=text, metadata=meta)
