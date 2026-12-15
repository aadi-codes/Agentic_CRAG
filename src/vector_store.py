import os
import hashlib
import json
import sys
import warnings
from pathlib import Path

FILE = Path(__file__).resolve()
ROOT = FILE.parents[1]
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))

warnings.filterwarnings("ignore", category=DeprecationWarning)

from langchain_community.document_loaders import TextLoader, PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma

from src.models import get_embeddings, CACHE_DIR
from src.retrieval_rank import bm25_rank, fuse_rankings
from src.query_expansion import lexical_query
from functools import lru_cache
from langchain_core.documents import Document

CORPUS_PROFILE = os.getenv('CRAG_CORPUS', 'quality')
if CORPUS_PROFILE not in ('quality', 'original'):
    raise ValueError('CRAG_CORPUS must be quality or original')
DATA_DIR = str(ROOT / ('data_v5' if CORPUS_PROFILE == 'quality' else 'data'))
CHUNK_SIZE = int(os.getenv('CRAG_CHUNK_SIZE','500'))
CHUNK_OVERLAP = int(os.getenv('CRAG_CHUNK_OVERLAP','50'))
if CHUNK_SIZE < 80 or not 0 <= CHUNK_OVERLAP < CHUNK_SIZE:
    raise ValueError('Require CRAG_CHUNK_SIZE>=80 and 0<=CRAG_CHUNK_OVERLAP<CRAG_CHUNK_SIZE')
CONTEXTUAL_INDEX = os.getenv('CRAG_CONTEXTUAL_INDEX','1') == '1'
VECTOR_DB_DIR = str(ROOT / f'vector_db_{CORPUS_PROFILE}_c{CHUNK_SIZE}_o{CHUNK_OVERLAP}_ctx{int(CONTEXTUAL_INDEX)}')
RERANK_MODEL = 'cross-encoder/ms-marco-MiniLM-L6-v2'
LOCAL_K = int(os.getenv("CRAG_BASELINE_K", "4"))
CANDIDATE_K = max(12, int(os.getenv("CRAG_CANDIDATE_K", "32")))

_retriever_instance = None
_hybrid_index = None


def ingest_documents():
    """
    Loads .txt and .pdf documents from ./data, chunks them, replaces old vectors safely,
    and updates ChromaDB.
    """
    global _retriever_instance, _hybrid_index
    from src.logging_utils import log
    log(f"Indexing {DATA_DIR}")

    if not os.path.exists(DATA_DIR) or not os.listdir(DATA_DIR):
        print(f"⚠️ No files found in {DATA_DIR}. For original corpus mode, copy the reviewed original data folder from your previous project; otherwise set CRAG_CORPUS=quality.")
        return None

    documents = []
    for file_path in sorted(Path(DATA_DIR).glob("**/*")):
        if not file_path.is_file():
            continue
        suffix = file_path.suffix.lower()
        try:
            if suffix == ".txt":
                loader = TextLoader(str(file_path), encoding="utf-8")
                loaded = loader.load()
            elif suffix == ".pdf":
                loader = PyPDFLoader(str(file_path))
                loaded = loader.load()
            else:
                continue

            for doc in loaded:
                doc.metadata["source"] = file_path.name
                doc.metadata["source_type"] = "local"
                # Cheap, source-aware contextual retrieval: title is factual text
                # from this document, not an LLM-generated pseudo-summary.
                heading = next((line.strip() for line in doc.page_content.splitlines() if line.strip()), file_path.stem)
                doc.metadata["source_title"] = heading[:130]
            documents.extend(loaded)
        except Exception as e:
            print(f"⚠️ Skipped {file_path.name}: {e}")

    if not documents:
        print("⚠️ No valid .txt or .pdf documents could be loaded.")
        return None

    log(f"Loaded {len(documents)} source pages")
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP)
    chunks = text_splitter.split_documents(documents)
    counters = {}
    for i, chunk in enumerate(chunks):
        key = (chunk.metadata.get('source',''), chunk.metadata.get('page',0))
        chunk.metadata['chunk_id'] = str(i)
        chunk.metadata['part_index'] = counters.get(key, 0)
        counters[key] = counters.get(key, 0) + 1
        chunk.metadata['chunk_size'] = CHUNK_SIZE
        if CONTEXTUAL_INDEX:
            title = chunk.metadata.get('source_title', '')
            # Prefix contextual title for dense/lexical indexing, without
            # generating claims or changing the actual source documents.
            prefix = f"Document section: {title}\n" if title else ''
            if prefix and not chunk.page_content.startswith(prefix):
                chunk.page_content = prefix + chunk.page_content

    embeddings = get_embeddings()
    vectorstore = Chroma(
        persist_directory=VECTOR_DB_DIR,
        embedding_function=embeddings,
    )

    existing = vectorstore.get()
    if existing and existing.get("ids"):
        vectorstore.delete(ids=existing["ids"])

    vectorstore.add_documents(documents=chunks)
    _retriever_instance = None
    _hybrid_index = None

    log(f"Indexed {len(chunks)} chunks")
    return vectorstore


def get_retriever():
    """Dense baseline (default top-4 at 500 characters). Report context size for fairness."""
    global _retriever_instance
    if _retriever_instance is None:
        embeddings = get_embeddings()
        vectorstore = Chroma(
            persist_directory=VECTOR_DB_DIR,
            embedding_function=embeddings,
        )
        _retriever_instance = vectorstore.as_retriever(search_kwargs={"k": LOCAL_K})
    return _retriever_instance


@lru_cache(maxsize=1)
def get_reranker():
    from sentence_transformers import CrossEncoder
    import torch
    device = os.getenv('CRAG_LOCAL_DEVICE', 'auto')
    if device == 'auto':
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    return CrossEncoder(RERANK_MODEL, device=device, cache_folder=CACHE_DIR, max_length=512)


def _get_hybrid_index():
    global _hybrid_index
    if _hybrid_index is None:
        store = Chroma(persist_directory=VECTOR_DB_DIR, embedding_function=get_embeddings())
        contents = store.get(include=['documents', 'metadatas'])
        docs = [Document(page_content=t, metadata=m or {}) for t,m in zip(contents['documents'], contents['metadatas'])]
        if not docs or any('chunk_id' not in d.metadata for d in docs):
            raise RuntimeError('Index missing V5 chunk IDs; ingest the selected corpus first.')
        docs.sort(key=lambda d: int(d.metadata['chunk_id']))
        _hybrid_index = (store, docs)
    return _hybrid_index


def retrieve_hybrid(question, k=LOCAL_K):
    """Context-aware dense + dual lexical retrieval, RRF and rank-blended rerank.

    No cloud/LLM calls. Do not use benchmark answers/sources for ranking.
    Reranking is blended with lexical+dense fusion, avoiding the failure mode
    where one mistaken cross-encoder score drops a rare exact identifier.
    """
    store, docs = _get_hybrid_index()
    by_id = {d.metadata['chunk_id']: i for i,d in enumerate(docs)}
    semantic = [by_id[d.metadata['chunk_id']] for d in
                store.similarity_search(question, k=min(CANDIDATE_K,len(docs)))]
    contents = [d.page_content for d in docs]
    lexical = bm25_rank(question, contents, CANDIDATE_K)
    expanded = bm25_rank(lexical_query(question), contents, CANDIDATE_K)
    pool = fuse_rankings(semantic, lexical, expanded, limit=CANDIDATE_K)
    if not pool:
        return []
    scores = get_reranker().predict(
        [(question, docs[i].page_content) for i in pool], show_progress_bar=False)
    reranked = sorted(zip(pool, scores), key=lambda pair: -float(pair[1]))
    rerank_pos = {idx:rank for rank,(idx,_) in enumerate(reranked)}
    fused_pos = {idx:rank for rank,idx in enumerate(pool)}
    weight = max(0.0, min(1.0,float(os.getenv('CRAG_RERANK_WEIGHT','0.75'))))
    blended = sorted(pool, key=lambda idx: (weight*rerank_pos[idx] +
                          (1-weight)*fused_pos[idx], rerank_pos[idx]))
    # Bounded source diversity: avoid allowing one document to monopolize
    # the entire evidence budget; retain up to three passages per source.
    result=[]
    source_count={}
    limit=max(1,min(int(k),CANDIDATE_K))
    for idx in blended:
        src=docs[idx].metadata.get('source','')
        if source_count.get(src,0)>=3:
            continue
        meta=dict(docs[idx].metadata)
        meta['rerank_score']=float(dict(reranked)[idx])
        meta['retrieval_rank']=len(result)
        meta['rrf_rank']=fused_pos[idx]
        result.append(Document(page_content=docs[idx].page_content,metadata=meta))
        source_count[src]=source_count.get(src,0)+1
        if len(result)>=limit:
            break
    return result


def warmup_local_models():
    from src.local_grader import get_local_grader
    get_reranker()
    get_local_grader()


if __name__ == "__main__":
    ingest_documents()

def neighbor_context(kept, max_chars=2200, window=1):
    """Rescue adjacent text fragments without EVER replacing accepted evidence.

    Only exact same source/page and adjacent `part_index` may expand the answer
    context. Selected chunks always remain; the budget constrains *added* text.
    """
    selected=[]
    seen=set()
    for d in kept:
        key=str(d.metadata.get('chunk_id',d.page_content))
        if key not in seen:
            selected.append(d);seen.add(key)
    if not selected or window <= 0:
        return selected
    _, docs=_get_hybrid_index()
    indices={str(d.metadata.get('chunk_id')): i for i,d in enumerate(docs)}
    extra=[]
    size=sum(len(d.page_content) for d in selected)
    for anchor in selected:
        text=anchor.page_content.strip()
        if text.endswith(('.', '!', '?', ':', ';')) and len(text)<CHUNK_SIZE-3:
            continue
        pos=indices.get(str(anchor.metadata.get('chunk_id')))
        if pos is None:continue
        for delta in range(1,window+1):
            for idx in (pos-delta,pos+delta):
                if not 0<=idx<len(docs):continue
                d=docs[idx]
                if d.metadata.get('source') != anchor.metadata.get('source'):continue
                if d.metadata.get('page',0) != anchor.metadata.get('page',0):continue
                if abs(int(d.metadata.get('part_index',-100))-int(anchor.metadata.get('part_index',0)))>window:continue
                key=str(d.metadata.get('chunk_id',d.page_content))
                if key in seen:continue
                if size+len(d.page_content)>max_chars:continue
                seen.add(key);extra.append(d);size+=len(d.page_content)
    return selected+extra



def _short_source_document(anchor, max_chars=1800):
    """Recover verbatim text of a small .txt source if it is an indexed source.

    Never compose across file boundaries; large sources remain chunk/window based.
    This uses ONLY the project corpus and has no access to benchmark answers.
    """
    filename = str(anchor.metadata.get('source',''))
    if not filename.endswith('.txt') or filename != Path(filename).name:
        return None
    path = Path(DATA_DIR) / filename
    if not path.is_file() or not 0 < path.stat().st_size <= max_chars*4:
        return None
    content=path.read_text(encoding='utf-8').strip()
    if not (100 < len(content) <= max_chars):
        return None
    md=dict(anchor.metadata)
    md['parent_recovered']=True
    md['full_short_document']=True
    return Document(page_content=content, metadata=md)


def parent_passages(anchors, max_chars=2200, window=1, max_passages=6):
    """Expand top-ranked chunk hits into bounded parent evidence.

    Source/page boundaries are mandatory. No unrelated document can be joined.
    Avoids duplicating already covered anchors; selected evidence remains intact.
    """
    from src.evidence import combine_parent_passage, pack_evidence
    if not anchors:
        return []
    if window <= 0:
        return pack_evidence(anchors,budget=max_chars,max_docs=max_passages)
    _, corpus = _get_hybrid_index()
    positions={str(d.metadata.get('chunk_id')):i for i,d in enumerate(corpus)}
    output=[]
    seen_anchors=set()
    remaining=max_chars
    expanded_sources=set()
    for anchor in anchors:
        source=anchor.metadata.get('source','')
        if source in expanded_sources:
            continue
        if os.getenv('CRAG_SHORT_PARENT','1')=='1' and len(expanded_sources)<2:
            complete=_short_source_document(anchor, max_chars=int(os.getenv('CRAG_SHORT_PARENT_MAX_CHARS','1800')))
            if complete is not None and len(complete.page_content)<=remaining:
                output.append(complete)
                remaining-=len(complete.page_content)
                expanded_sources.add(source)
                seen_anchors.add(str(anchor.metadata.get('chunk_id','')))
                if len(output)>=max_passages or remaining<80:
                    break
                continue
        cid=str(anchor.metadata.get('chunk_id', ''))
        if cid in seen_anchors:
            continue
        ix=positions.get(cid)
        left=right=None
        if ix is not None:
            for delta in range(1, min(int(window),2)+1):
                for side, position in (('left',ix-delta),('right',ix+delta)):
                    if not (0<=position<len(corpus)):
                        continue
                    other=corpus[position]
                    if other.metadata.get('source')!=anchor.metadata.get('source'):
                        continue
                    if other.metadata.get('page',0)!=anchor.metadata.get('page',0):
                        continue
                    if abs(int(other.metadata.get('part_index',-999))-int(anchor.metadata.get('part_index',0)))!=delta:
                        continue
                    if side=='left' and left is None: left=other
                    if side=='right' and right is None: right=other
        parent=combine_parent_passage(anchor,left,right,limit=min(630,max(350,max_chars//3)))
        if len(parent.page_content)>remaining:
            if len(anchor.page_content)>remaining:
                continue
            parent=anchor
        output.append(parent)
        remaining-=len(parent.page_content)
        seen_anchors.add(cid)
        if parent is not anchor and parent.metadata.get('parent_recovered'):
            for d in (left,right):
                if d is not None and d.page_content.strip() in parent.page_content:
                    seen_anchors.add(str(d.metadata.get('chunk_id','')))
        if len(output)>=max_passages or remaining<80:
            break
    return pack_evidence(output,budget=max_chars,max_docs=max_passages,same_source_cap=4)
