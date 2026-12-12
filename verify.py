"""Real local-model smoke test. No Groq calls, no benchmark answers, no cloud API key required."""
from src.local_grader import get_local_grader
from src.models import CACHE_DIR
from evaluate import runtime_info, load_cases
import time
from src.vector_store import get_reranker, ingest_documents, retrieve_hybrid
from src.nodes import grade_documents_node

def main():
    started = time.perf_counter()
    info = runtime_info()
    print('Runtime:', info, flush=True)
    print('Model cache:', CACHE_DIR, flush=True)
    print('Dataset:', len(load_cases()), 'queries', flush=True)
    if info.get('device') == 'cpu':
        print('CPU mode: Qwen 3B uses FP32. Use a machine with ample RAM (32 GB recommended).', flush=True)
    if ingest_documents() is None:
        raise RuntimeError('No corpus was indexed')
    get_reranker()
    get_local_grader()
    question = 'Why should stable passage identifiers be stored with text chunks?'
    docs = retrieve_hybrid(question)
    assert 0 < len(docs) <= 16, 'Unexpected retrieval count'
    result = grade_documents_node({'question': question, 'documents': docs})
    print('Selected chunks:', len(docs), '| Grading:', result['search_status'], '| Scope:', result.get('query_scope'))
    if result.get('grader_degraded'):
        raise RuntimeError('Grader returned malformed output; fallback worked, but verify.py requires healthy Qwen grading.')
    print(f'Local model inference and JSON parsing completed in {time.perf_counter()-started:.1f}s including setup. This is not an accuracy test.')

if __name__ == '__main__':
    main()
