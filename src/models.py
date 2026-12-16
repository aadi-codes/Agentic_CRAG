"""Local embeddings and Gemini Developer API cloud reasoning (no Groq dependency).

Gemini is used by BOTH Linear RAG and Agentic CRAG for fair generation
comparison; Qwen relevance grading stays local. The independent automated
benchmark judge is also configurable and uses Gemini by default.
"""
import os
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '3')
os.environ.setdefault('TRANSFORMERS_VERBOSITY', 'error')
os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')
os.environ.setdefault('HF_HUB_DISABLE_PROGRESS_BARS', '1')
import sys
import time
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))
from dotenv import load_dotenv
load_dotenv(ROOT / '.env')

cache = Path(os.getenv('HF_HOME') or ROOT / '.model_cache' / 'huggingface').expanduser()
if not cache.is_absolute():
    cache = ROOT / cache
CACHE_DIR = str(cache.resolve())
os.environ['HF_HOME'] = CACHE_DIR
os.environ.setdefault('SENTENCE_TRANSFORMERS_HOME', CACHE_DIR)

from langchain_huggingface import HuggingFaceEmbeddings
from src.logging_utils import log

GENERATION_MODEL = 'gemini-3.8-flash'
_embeddings_instance = None
_slm_instance = None
_json_slm_instance = None
_cloud_usage = {'calls': 0, 'input_tokens': 0, 'output_tokens': 0,
                'thinking_tokens': 0, 'total_tokens': 0}


def gemini_key():
    # Do not log or store this value in output/artifacts.
    key = os.getenv('GEMINI_API_KEY', '').strip()
    if not key or key in ('your_key_here', 'your_gemini_key_here'):
        raise EnvironmentError('GEMINI_API_KEY missing. Add it to Colab Secrets and export it into os.environ.')
    return key


def usage_from_message(message):
    """Gemini SDK normalizes usage here. Thought tokens are separately included in total."""
    meta = getattr(message, 'usage_metadata', None) or {}
    if not isinstance(meta, dict):
        meta = {}
    inputs = int(meta.get('input_tokens') or 0)
    outputs = int(meta.get('output_tokens') or 0)
    thinking = int(meta.get('thinking_tokens') or 0)
    total = int(meta.get('total_tokens') or inputs + outputs + thinking)
    return {'calls': 1, 'input_tokens': inputs, 'output_tokens': outputs,
            'thinking_tokens': thinking, 'total_tokens': total}


def usage_snapshot():
    return dict(_cloud_usage)


def usage_delta(before, after=None):
    after = after or usage_snapshot()
    return {k: after.get(k, 0) - before.get(k, 0) for k in _cloud_usage}


def get_embeddings():
    global _embeddings_instance
    if _embeddings_instance is None:
        log('Loading local embeddings')
        _embeddings_instance = HuggingFaceEmbeddings(
            model_name='sentence-transformers/all-MiniLM-L6-v2',
            model_kwargs={'device': 'cpu'},
            encode_kwargs={'normalize_embeddings': True},
            cache_folder=CACHE_DIR,
        )
    return _embeddings_instance


class GeminiChat:
    """Small invoke-compatible adapter using the official google-genai SDK.

    Returning an object with content/response_metadata retains compatibility
    with the benchmark judge without LangChain vendor wrappers.
    """
    def __init__(self, model, max_output_tokens, json_mode=False,
                 thinking_level='low', count_usage=False, client=None):
        self.model = model
        self.max_output_tokens = int(max_output_tokens)
        self.json_mode = json_mode
        self.thinking_level = thinking_level
        self.count_usage = count_usage
        if client is None:
            from google import genai
            self.client = genai.Client(api_key=gemini_key())
        else:
            self.client = client

    @staticmethod
    def _output_text(response):
        try:
            value = response.text
            if isinstance(value, str) and value.strip():
                return value.strip()
        except (ValueError, AttributeError, TypeError):
            pass
        for candidate in (getattr(response, 'candidates', None) or []):
            content = getattr(candidate, 'content', None)
            for part in (getattr(content, 'parts', None) or []):
                if not getattr(part, 'thought', False) and isinstance(getattr(part, 'text', None), str):
                    return part.text.strip()
        return ''

    @staticmethod
    def _finish_reason(response):
        candidates = getattr(response, 'candidates', None) or []
        if not candidates:
            return 'empty'
        reason = getattr(candidates[0], 'finish_reason', None)
        name = getattr(reason, 'name', None) or str(reason).split('.')[-1]
        return 'length' if name in ('MAX_TOKENS', 'LENGTH') else name.lower()

    def invoke(self, prompt):
        from google.genai import types
        for attempt in (1, 2):
            config = {'max_output_tokens': self.max_output_tokens,
                      'temperature': 0.1 if not self.json_mode else 0}
            if self.json_mode:
                config['response_mime_type'] = 'application/json'
            if self.thinking_level and self.thinking_level != 'default':
                # On current Gemini 3.8/3.5 models thinking_level=low/medium/high.
                # Thinking is bounded by the model's output quota; the fallback
                # reduces thinking level when a response is truncated.
                level = self.thinking_level if attempt == 1 else 'low'
                config['thinking_config'] = types.ThinkingConfig(thinking_level=level)
            # Do not locally retry 429 errors: respect account quota and let the
            # checkpoint runner stop cleanly instead of burning extra calls.
            result = self.client.models.generate_content(
                model=self.model, contents=prompt,
                config=types.GenerateContentConfig(**config))
            meta = getattr(result, 'usage_metadata', None)
            usage = {
                'input_tokens': int(getattr(meta, 'prompt_token_count', 0) or 0),
                'output_tokens': int(getattr(meta, 'candidates_token_count', 0) or 0),
                'thinking_tokens': int(getattr(meta, 'thoughts_token_count', 0) or 0),
                'total_tokens': int(getattr(meta, 'total_token_count', 0) or 0),
            }
            if not usage['total_tokens']:
                usage['total_tokens'] = sum(usage[k] for k in ('input_tokens', 'output_tokens', 'thinking_tokens'))
            if self.count_usage:
                for k, v in usage_from_message(SimpleNamespace(usage_metadata=usage)).items():
                    _cloud_usage[k] += v
            output = self._output_text(result)
            finish = self._finish_reason(result)
            if output and finish not in ('length', 'empty'):
                return SimpleNamespace(content=output, response_metadata={'finish_reason': finish}, usage_metadata=usage)
            if attempt == 1:
                log(f'[Gemini] empty or incomplete response (reason={finish}); retrying with low thinking')
                time.sleep(0.5)
        raise RuntimeError(f'Gemini {self.model} returned no complete text after two attempts')


class CheckedSLM:
    """Preserve legacy node API: .invoke(prompt) -> string, metrics counted by GeminiChat."""
    def __init__(self, client):
        self.client = client

    def invoke(self, prompt):
        result = self.client.invoke(prompt)
        return result.content.strip()


def get_local_slm(json_mode=False):
    """Legacy function name preserved; CLOUD reasoning now uses Gemini."""
    global _slm_instance, _json_slm_instance
    cached = _json_slm_instance if json_mode else _slm_instance
    if cached is not None:
        return cached
    gemini_key()  # Fail early with actionable instructions.
    if json_mode:
        model = os.getenv('CRAG_VERIFY_MODEL', GENERATION_MODEL)
        limit = int(os.getenv('CRAG_VERIFY_MAX_TOKENS', '512'))
        thinking = os.getenv('CRAG_VERIFY_THINKING_LEVEL', 'low')
    else:
        model = os.getenv('CRAG_GENERATION_MODEL', GENERATION_MODEL)
        limit = int(os.getenv('CRAG_GENERATION_MAX_TOKENS', '1024'))
        thinking = os.getenv('CRAG_GENERATION_THINKING_LEVEL', 'medium')
    log(f'Initializing Gemini ({model}; JSON={json_mode}; thinking={thinking})')
    adapter = CheckedSLM(GeminiChat(model, limit, json_mode=json_mode,
                                   thinking_level=thinking, count_usage=True))
    if json_mode:
        _json_slm_instance = adapter
    else:
        _slm_instance = adapter
    return adapter


def get_gemini_judge():
    """Separate uncounted judge (benchmark scores use a distinct request stream)."""
    return GeminiChat(
        model=os.getenv('BENCHMARK_JUDGE_MODEL', GENERATION_MODEL),
        max_output_tokens=int(os.getenv('BENCHMARK_JUDGE_MAX_TOKENS', '384')),
        json_mode=False,
        thinking_level=os.getenv('BENCHMARK_JUDGE_THINKING_LEVEL', 'low'),
        count_usage=False)


if __name__ == '__main__':
    print(f'Model cache: {CACHE_DIR}')
    get_embeddings()
    print('Local embeddings ready')
    response = get_local_slm().invoke('Reply exactly: API connection verified.')
    print('Gemini response:', response)
