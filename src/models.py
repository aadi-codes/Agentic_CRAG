import os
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

_embeddings_instance = None
_slm_instance = None
_json_slm_instance = None


def get_embeddings():
    """
    Loads and caches the local embedding model once per process.
    """
    global _embeddings_instance
    if _embeddings_instance is None:
        print("Loading local embedding model (cached singleton)...")
        _embeddings_instance = HuggingFaceEmbeddings(
            model_name="sentence-transformers/all-MiniLM-L6-v2",
            model_kwargs={"device": "cpu"},
            encode_kwargs={"normalize_embeddings": True},
            cache_folder=CACHE_DIR,
        )
    return _embeddings_instance


class CheckedSLM:
    """Return only nonempty final content; never turn missing output into an answer."""
    def __init__(self, client):
        self.client = client

    def invoke(self, prompt):
        for attempt in range(1, 4):
            message = self.client.invoke(prompt)
            content = message.content
            reason = message.response_metadata.get("finish_reason", "unknown")
            if isinstance(content, str) and content.strip() and reason != "length":
                return content.strip()
            print(f"  [SLM] Empty or truncated final output (finish={reason}, attempt {attempt}/3).", flush=True)
            if attempt < 3:
                time.sleep(attempt)
        raise RuntimeError("SLM returned no complete final answer after 3 attempts")


def get_local_slm(json_mode=False):
    """Same Groq model for both pipelines; JSON mode for structured cloud verification."""
    global _slm_instance, _json_slm_instance
    cached = _json_slm_instance if json_mode else _slm_instance
    if cached is not None:
        return cached
    if not os.getenv("GROQ_API_KEY"):
        raise EnvironmentError("GROQ_API_KEY not found. Add it to the project .env file.")
    print(f"Initializing Groq SLM client (openai/gpt-oss-20b, JSON mode={json_mode})...")
    llm = ChatGroq(model="openai/gpt-oss-20b", temperature=0.1,
                   max_tokens=4096, max_retries=3,
                   reasoning_effort="low")
    if json_mode:
        llm = llm.bind(response_format={"type": "json_object"})
    cached = CheckedSLM(llm)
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