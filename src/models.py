import os
# Quiet optional model initialization; benchmark keeps per-query concise progress.
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL','3')
os.environ.setdefault('TRANSFORMERS_VERBOSITY','error')
os.environ.setdefault('TOKENIZERS_PARALLELISM','false')
os.environ.setdefault('HF_HUB_DISABLE_PROGRESS_BARS','1')
import sys
import time
from pathlib import Path

# Resolve all paths relative to this project, not a specific drive or machine.
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))
from dotenv import load_dotenv
load_dotenv(ROOT / ".env")

cache = Path(os.getenv("HF_HOME") or ROOT / ".model_cache" / "huggingface").expanduser()
if not cache.is_absolute():
    cache = ROOT / cache
CACHE_DIR = str(cache.resolve())
os.environ["HF_HOME"] = CACHE_DIR
os.environ.setdefault("SENTENCE_TRANSFORMERS_HOME", CACHE_DIR)

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_groq import ChatGroq
from src.logging_utils import log

_embeddings_instance = None
_slm_instance = None
_json_slm_instance = None
_cloud_usage = {'calls': 0, 'input_tokens': 0, 'output_tokens': 0}


def usage_from_message(message):
    meta = getattr(message,'usage_metadata',None) or {}
    raw = getattr(message,'response_metadata',{}).get('token_usage',{}) or {}
    if not isinstance(meta, dict): meta = {}
    if not isinstance(raw, dict): raw = {}
    return {'calls': 1,
        'input_tokens': int(meta.get('input_tokens') or raw.get('prompt_tokens') or 0),
        'output_tokens': int(meta.get('output_tokens') or raw.get('completion_tokens') or 0)}


def usage_snapshot():
    return dict(_cloud_usage)


def usage_delta(before, after=None):
    after = after or usage_snapshot()
    return {k: after.get(k,0)-before.get(k,0) for k in _cloud_usage}


def get_embeddings():
    """
    Loads and caches the local embedding model once per process.
    """
    global _embeddings_instance
    if _embeddings_instance is None:
        log("Loading local embeddings")
        _embeddings_instance = HuggingFaceEmbeddings(
            model_name="sentence-transformers/all-MiniLM-L6-v2",
            model_kwargs={"device": "cpu"},
            encode_kwargs={"normalize_embeddings": True},
            cache_folder=CACHE_DIR,
        )
    return _embeddings_instance


class CheckedSLM:
    """Return only nonempty final content; never turn missing output into an answer."""
    def __init__(self, client, json_mode=False):
        self.client = client
        self.json_mode = json_mode

    def invoke(self, prompt):
        for attempt in range(1, 3):
            try:
                message = self.client.invoke(prompt)
            except Exception as exc:
                # Some Groq deployments reject valid-looking JSON-mode outputs
                # with json_validate_failed. Retry as plain text, still requiring
                # the caller to parse and validate the complete JSON object.
                if (self.json_mode and getattr(exc,'status_code',None)==400
                    and 'json_validate_failed' in str(exc)):
                    log('[Groq] JSON mode failed; using validated text JSON fallback')
                    return get_local_slm(json_mode=False).invoke(prompt + '\nOnly JSON; no markdown.')
                raise
            record = usage_from_message(message)
            for k,v in record.items():
                _cloud_usage[k] += v
            content = message.content
            reason = message.response_metadata.get("finish_reason", "unknown")
            if isinstance(content, str) and content.strip() and reason != "length":
                return content.strip()
            log(f"[Groq] incomplete output (finish={reason}, attempt {attempt}/2)")
            if attempt < 2:
                time.sleep(attempt)
        raise RuntimeError("SLM returned no complete final answer after 2 attempts")


def get_local_slm(json_mode=False):
    """Same Groq model for both pipelines; JSON mode for structured cloud verification."""
    global _slm_instance, _json_slm_instance
    cached = _json_slm_instance if json_mode else _slm_instance
    if cached is not None:
        return cached
    if not os.getenv("GROQ_API_KEY"):
        raise EnvironmentError("GROQ_API_KEY not found. Add it to the project .env file.")
    os.environ['GROQ_API_KEY'] = os.environ['GROQ_API_KEY'].strip()
    log(f"Initializing Groq LLM (JSON mode={json_mode})")
    llm = ChatGroq(model="openai/gpt-oss-20b", temperature=0.1,
                   max_tokens=int(os.getenv('CRAG_VERIFY_MAX_TOKENS','320')) if json_mode else int(os.getenv('CRAG_GENERATION_MAX_TOKENS','768')), max_retries=2,
                   reasoning_effort="low")
    if json_mode:
        llm = llm.bind(response_format={"type": "json_object"})
    cached = CheckedSLM(llm, json_mode=json_mode)
    if json_mode:
        _json_slm_instance = cached
    else:
        _slm_instance = cached
    return cached


if __name__ == "__main__":
    print(f"Target Cache Directory: {CACHE_DIR}")
    embedder = get_embeddings()
    print("✅ Local Embeddings ready!")

    slm = get_local_slm()
    response = slm.invoke("Reply with exactly: API connection verified.")
    print(f"✅ Groq SLM Response: {response.strip()}")