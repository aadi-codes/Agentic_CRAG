import os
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
from functools import lru_cache
from langchain_core.documents import Document

CORPUS_PROFILE = os.getenv('CRAG_CORPUS', 'quality')
if CORPUS_PROFILE not in ('quality', 'original'):
    raise ValueError('CRAG_CORPUS must be quality or original')
DATA_DIR = str(ROOT / ('data_v5' if CORPUS_PROFILE == 'quality' else 'data'))
VECTOR_DB_DIR = str(ROOT / ('vector_db_v5_quality' if CORPUS_PROFILE == 'quality' else 'vector_db_v5_original'))
RERANK_MODEL = 'cross-encoder/ms-marco-MiniLM-L6-v2'
LOCAL_K = 3
CANDIDATE_K = 12

_retriever_instance = None
_hybrid_index = None


def ingest_documents():
    """
    Loads .txt and .pdf documents from ./data, chunks them, replaces old vectors safely,
    and updates ChromaDB.
    """
    global _retriever_instance, _hybrid_index
    print(f"Loading documents from {DATA_DIR}...")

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
            documents.extend(loaded)
        except Exception as e:
            print(f"⚠️ Skipped {file_path.name}: {e}")

    if not documents:
        print("⚠️ No valid .txt or .pdf documents could be loaded.")
        return None

    print(f"Loaded {len(documents)} page(s)/file(s). Splitting into chunks...")
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    chunks = text_splitter.split_documents(documents)
    for i, chunk in enumerate(chunks):
        chunk.metadata['chunk_id'] = str(i)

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

    print(f"✅ Successfully ingested {len(chunks)} chunks into ChromaDB at {VECTOR_DB_DIR}")
    return vectorstore


def get_retriever():
    """
    Returns a cached Chroma retriever fetching top-3 candidate chunks.
    """
    global _retriever_instance
    if _retriever_instance is None:
        embeddings = get_embeddings()
        vectorstore = Chroma(
            persist_directory=VECTOR_DB_DIR,
            embedding_function=embeddings,
        )
        _retriever_instance = vectorstore.as_retriever(search_kwargs={"k": 3})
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


def retrieve_hybrid(question):
    """Pool up to 12 locally ranked candidates; return exactly top 3 when available."""
    store, docs = _get_hybrid_index()
    by_id = {d.metadata['chunk_id']: i for i,d in enumerate(docs)}
    semantic = [by_id[d.metadata['chunk_id']] for d in store.similarity_search(question, k=min(CANDIDATE_K,len(docs))) ]
    lexical = bm25_rank(question, [d.page_content for d in docs], CANDIDATE_K)
    pool = fuse_rankings(semantic, lexical, limit=CANDIDATE_K)
    if not pool:
        return []
    scores = get_reranker().predict([(question, docs[i].page_content) for i in pool], show_progress_bar=False)
    ordered = sorted(zip(pool, scores), key=lambda pair: -float(pair[1]))
    return [docs[i] for i,_ in ordered[:LOCAL_K]]


def warmup_local_models():
    from src.local_grader import get_local_grader
    get_reranker()
    get_local_grader()


if __name__ == "__main__":
    ingest_documents()