# agentic_crag — V6.2 Accuracy & Latency Edition

**Experimental** six-node Corrective RAG: dense+BM25 candidate search, local cross-encoder reranking, Qwen2.5-3B grading, limited correction, bounded public-web search, Groq generation and answer verification. **This version has passed offline tests, not an end-to-end benchmark.** Do not claim an accuracy improvement until the live 20/100-query comparisons confirm it.

## 1. Why V6.2?

V6.1 completed 20/20 queries with Linear RAG **17/20 (85%)** and CRAG **12/20 (60%)**. Five web-category questions were failed by CRAG. Individual cases showed good evidence sometimes rejected by Qwen, weak snippets from DDGS, and the verifier accepting wrong named components. Those are separate failure modes, so V6.2 addresses them without changing the **original 100 questions** or corpus.

### Changes in V6.2

- **Keep top-ranked evidence:** Alongside Qwen's accepted chunks, retain the cross-encoder's best hit even if Qwen rejects it. A rescued hit is marked *partial*, not proof of sufficiency. This can introduce extra noise, so it must be evaluated for accuracy as well as source-retention recall.
- **Child → parent reconstruction:** Index 250-character children (25 overlap); retrieve six by default; rebuild short contextual passages from neighbors in the same source/page before generation, with a **2200-character context budget**. The original retrieved evidence remains available. Compare against 500/3 and child-only modes.
- **Better web acquisition:** Removed the disabled `bing` backend; DDGS tries supported backends. Optional `TAVILY_API_KEY` uses an API search service first for greater stability. Search failures and empty results are distinguished and recorded. Web snippets remain **unverified**.
- **Project-source policy:** Public factual queries can use web when local evidence is insufficient; project-specific facts must come from local project documents. Web background can supplement project explanations only when explicitly requested (comparison, general background, best practices).
- **Shorter prompts and bounded output:** Qwen returns compact JSON (128 tokens by default), Groq generation is limited to 768 output tokens, verifier to 320. Prompt templates emphasize exact names, terms and numeric values, while retaining citations and full semantic verification.
- **Verification:** All answers still receive the full LLM verifier; lightweight citation/numeral checks remain **shadow-only** (not a basis to skip verification). Repairs are bounded to one, and malformed citations such as `[ S 1 ]` are normalized.
- **Privacy + reliability:** Never print API keys; stored benchmark tracebacks redact keys. Malformed grader replies use a clearly flagged fallback. Per-query errors stay **unscored** and can be resumed; 429 quota errors terminate cleanly.
- **Research hygiene:** Keep V6.1 as the baseline. Changing code, indexing configuration, optional Tavily availability, or the judge changes the run fingerprint. Optional hybrid-only baseline is available via `--hybrid-baseline` but increases API usage.

## 2. Google Colab — clean notebook, one cell per step

**1.** Runtime → Change runtime type → T4 GPU. Clone your own repository branch after uploading V6.2. For public repositories:

```python
!git clone --branch v6.2-accuracy https://github.com/YOUR_USERNAME/agentic_crag.git /content/agentic_crag
%cd /content/agentic_crag
```

For private repositories, use authenticated GitHub cloning through a read-only GitHub token kept in Colab Secrets (not embedded in notebook code).

**2.** Install in Colab's runtime, not in your laptop's global Python installation:

```python
%pip install -r /content/agentic_crag/requirements.txt
```

**3.** In Colab's Secrets sidebar, create `GROQ_API_KEY` and grant notebook access. **Optional:** `TAVILY_API_KEY` is recommended when benchmarking public web fallback. They are independent providers and each may have usage limits. Set them without printing their values:

```python
from google.colab import userdata
import os, torch
os.environ['GROQ_API_KEY'] = userdata.get('GROQ_API_KEY').strip()
try:
    os.environ['TAVILY_API_KEY'] = userdata.get('TAVILY_API_KEY').strip()
except Exception:
    pass  # DDGS works without a Tavily key, but web results may be unreliable.
os.environ['CRAG_LOCAL_DEVICE'] = 'cuda'
os.environ['CRAG_CORPUS'] = 'quality'
print('CUDA available:', torch.cuda.is_available())
```

**4.** Verify first:

```python
!python /content/agentic_crag/verify.py
```

**5.** Quick evaluation (20 queries):

```python
!python /content/agentic_crag/evaluate.py --limit 20
```

If Groq rate limits interrupt it, fix the quota/key without changing code/configuration, then:

```python
!python /content/agentic_crag/evaluate.py --limit 20 --resume
```

**6.** Full evaluation (100 queries), separate run:

```python
!python /content/agentic_crag/evaluate.py
```

Resume with `!python /content/agentic_crag/evaluate.py --resume` if interrupted. Do not run the 20- and 100-query benchmarks simultaneously.

**7.** Download results to your laptop:

```python
from google.colab import files
import shutil
z = shutil.make_archive('/content/agentic_crag_V62_Results', 'zip', '/content/agentic_crag/evaluation_result')
files.download(z)
```

The `evaluation_result` folder is inside `/content`, so it is **temporary** until you download it or save it to Google Drive.

## 3. Laptop / Windows

```cmd
cd /d D:\agentic_crag
python -m venv .venv
.venv\Scripts\activate
python -m pip install -r requirements.txt
copy .env.example .env
notepad .env
python verify.py
python evaluate.py --limit 20
python evaluate.py
```

Python 3.11 or 3.12 recommended locally; on NVIDIA hardware install appropriate CUDA-enabled PyTorch. New devices should recreate `.venv`. Hugging Face model weights are cached in project `.model_cache/huggingface/` by default. Groq GPT-OSS-20B is hosted remotely and does not download.

## 4. Controlled experiments

Change environment variables **before launching Python**; new settings create different index directories and fingerprints.

| Experiment | `CRAG_CHUNK_SIZE` | `CRAG_CHUNK_OVERLAP` | `CRAG_SIMPLE_K` / `CRAG_MODERATE_K` / `CRAG_COMPLEX_K` | `CRAG_NEIGHBOR_WINDOW` |
|---|---:|---:|---|---:|
| A — coarse | 500 | 50 | 3 / 3 / 3 | 0 |
| B — fine only | 250 | 25 | 6 / 6 / 6 | 0 |
| C — fine + parent | 250 | 25 | 6 / 6 / 6 | 1 |
| D — adaptive (default) | 250 | 25 | 6 / 6 / 8 | 1 |

For a valid comparison, hold query IDs, corpus, generator, judge, hardware and provider conditions fixed. The 20-query smoke set is small and not balanced; run 100 queries only after the infrastructure is healthy. Manually review disagreement cases since the same GPT-OSS-20B family supplies generation and automatic judgement.

## 5. Quick configuration

See `.env.example`. Notable optional variables: `CRAG_WEB_PROVIDER=auto|ddgs|tavily`, `CRAG_WEB_K=4`, `CRAG_WEB_TIMEOUT=10`, `CRAG_PROTECT_TOP_EVIDENCE=1`, `CRAG_GRADED_MAX_KEEP=6`, `CRAG_MAX_PARENT_PASSAGES=5`, `CRAG_MAX_CONTEXT_CHARS=2200`, `CRAG_GRADER_MAX_TOKENS=128`, `CRAG_GENERATION_MAX_TOKENS=768`, `CRAG_VERIFY_MAX_TOKENS=320`, `CRAG_VERBOSE=0`. CLI supports `--limit 20`, `--resume`, `--delay 5` and optional `--hybrid-baseline`.

## 6. Local offline tests

```bash
python -m unittest discover -s tests -v
```

These tests mock web, LLM and retrieval infrastructure. A green test run **does not prove** that live search, GPUs, Groq quota, model outputs, or benchmark accuracy will work in Colab.

## Security and reproducibility

- `.gitignore` excludes `.env`, caches, Chroma indexes, run data and model weights.
- Do **not** publish real API keys in code, screenshots or raw tracebacks. Rotate any previously exposed key.
- Never rewrite the benchmark's answer labels or add its gold answers to the corpus merely to increase accuracy.
- Distinguish *retrieval hit* from *evidence retained* and *answer correctness* from *source grounding*.
