# agentic_crag — V6.3 Recovery-First Research Build

An experimental **six-node Corrective Retrieval-Augmented Generation (CRAG)** system. It combines local dense+BM25 retrieval, cross-encoder reranking, Qwen2.5-3B relevance grading, optional selective Groq-based grading when uncertain, bounded corrective retrieval, public-web fallback, grounded answer generation, and verification. It compares against Linear RAG using the **unchanged 100-query test suite**.

> **Status:** Source-code and offline-test verified; **not yet validated with an end-to-end Colab benchmark**. Do not claim accuracy/latency gains without a live paired comparison. The previous 40-query V4 run and current 20-query subset use different evaluation sets and different corpora; headline percentages are not directly comparable.

## What changed from V6.2?

| Component | V6.2 | V6.3 default |
|---|---|---|
| Chunk size / overlap | 250 / 25 characters | **500 / 50 characters** |
| Hybrid retrieval | 6 / 6 / 8 by complexity | **4 / 5 / 6** by complexity |
| Dense-only baseline | 6 chunks | **4 chunks** (context size recorded) |
| Selected passages | Qwen selection + best reranked | **Qwen selection + top two reranked**; no source-label leakage |
| Context limit | 2,200 chars | **2,800 chars** |
| Adjacent-chunk reconstruction | On | Off by default for 500-char chunks; optional for fine chunks |
| Grading | Qwen 3B | Qwen 3B + **optional selective Groq grading of uncertain project evidence** |
| Web screening | Keyword overlap | Keyword overlap + **optional local cross-encoder** screening |
| Answer verification | Full cloud verifier | Full cloud verifier with a stronger completeness/refusal check |
| Cloud-token limits | Bounded | Still bounded; optional escalation costs extra tokens only on uncertain cases |

**Important:** The web semantic-relevance score is an uncalibrated cross-encoder logit, **not** a trustworthiness or factual-accuracy score. Web excerpts remain unverified. A fully grounded answer may still miss the expected reference answer; the benchmark reports this separately. No benchmark answers are used by the retrieval or grading code.

## Google Colab setup (new notebook, separate cells)

1. In Colab choose **Runtime → Change runtime type → T4 GPU**. Open a new notebook.
2. Upload this ZIP's `agentic_crag` folder to a **new Git branch**, for example `v6.3-recovery`. Preserve V4 and V6.2 as separate branches. Clone the repository into Colab (`YOUR_USERNAME` is a placeholder):

```python
!git clone --branch v6.3-recovery https://github.com/YOUR_USERNAME/agentic_crag.git /content/agentic_crag
%cd /content/agentic_crag
```

For a *private* repository, clone using the authenticated GitHub process in your existing notebook; do not write access tokens into a notebook or URL.

3. Install dependencies (Colab provides an isolated runtime; no Windows venv required):

```python
%pip install -r /content/agentic_crag/requirements.txt
```

4. Add `GROQ_API_KEY` in **Colab → Secrets** and allow notebook access. An optional `TAVILY_API_KEY` improves web availability when available; DDGS is used otherwise. Do not print or share keys:

```python
from google.colab import userdata
import os, torch
os.environ['GROQ_API_KEY'] = userdata.get('GROQ_API_KEY').strip()
os.environ['CRAG_LOCAL_DEVICE'] = 'cuda'
os.environ['CRAG_CORPUS'] = 'quality'
try:
    os.environ['TAVILY_API_KEY'] = userdata.get('TAVILY_API_KEY').strip()
except Exception:
    pass
print('GPU available:',torch.cuda.is_available())
```

5. The default 500/50 configuration is built in; no need to set any extra variables. If you want predictable experiments, use the `.env.example` values as your settings; **set environment variables before starting each Python command**. **Model weights** download to `./.model_cache/huggingface` by default. Generated ChromaDB files go into `./vector_db_quality_c500_o50`.

6. Verify model and indexing (initial model downloads may be large):

```python
!python /content/agentic_crag/verify.py
```

7. **First 20-query benchmark:**

```python
!python /content/agentic_crag/evaluate.py --limit 20 --delay 4
```

8. **Resume** an interrupted 20-query run without changing the source, dataset or any experiment setting (rotating only the API key is fine):

```python
!python /content/agentic_crag/evaluate.py --limit 20 --resume --delay 4
```

9. **After inspecting the 20-query outputs**, run the entire 100-query evaluation as a new benchmark:

```python
!python /content/agentic_crag/evaluate.py --delay 4
```

Resume full: `!python /content/agentic_crag/evaluate.py --resume --delay 4`.

If your existing folder in Colab is **`/content/Agentic_CRAG`**, simply replace the folder path in all commands; the actual repository folder and ZIP root remain `agentic_crag`.

### Save results directly to your laptop

```python
from google.colab import files
import shutil
archive = shutil.make_archive('/content/agentic_crag_V6_3_results', 'zip',
                              '/content/agentic_crag/evaluation_result')
files.download(archive)
```

Colab's `/content` is temporary. Download results before its runtime is reset, or link `evaluation_result` to Google Drive first.

## Accuracy/latency experimentation

**V6.3 default** prioritizes answer quality and selectively escalates to Groq only for uncertain **project-specific** evidence. It does not use the cloud grader on private questions. Since V4 performed all grading on Groq, this setting lets us compare local-only grading with limited larger-model assistance.

To disable **selective Groq grading**, in the Colab configuration cell BEFORE running `evaluate.py`:

```python
os.environ['CRAG_GRADER_ESCALATION'] = 'off'
```

To use Groq grading also for uncertain public queries (higher API usage): `os.environ['CRAG_GRADER_ESCALATION']='all'`.

To test **fine-grained 250/25** as an independent ablation, set these before running a new Python process, and do **not** resume results generated with different parameters:

```python
os.environ.update({
    'CRAG_CHUNK_SIZE':'250', 'CRAG_CHUNK_OVERLAP':'25',
    'CRAG_SIMPLE_K':'6', 'CRAG_MODERATE_K':'6', 'CRAG_COMPLEX_K':'8',
    'CRAG_BASELINE_K':'6', 'CRAG_NEIGHBOR_WINDOW':'1',
    'CRAG_MAX_CONTEXT_CHARS':'2200'
})
```

Run `!python /content/agentic_crag/evaluate.py --limit 20 --delay 4` for a separate result folder. Compare *the same 20 queries*, corpus, judge, model, runtime, and web-provider conditions. Record actual context characters, calls, cloud tokens, passage/source hits, mean and tail latency, correctness, and groundedness. Please consider an independent judge and manual review for disagreements. **Never put gold answer labels or test answers into runtime retrieval rules.**

For a cheaper accuracy diagnostic, use `CRAG_WEB_RERANK=0` to disable the local semantic web filter (no API cost either way), or configure `CRAG_WEB_MIN_SCORE` carefully (default `-4.0` is a hypothesis, not a calibrated value). If web search is unavailable, report the failure; do not replace it with fabricated web evidence.

## Reproducibility and technical notes

- The six LangGraph nodes remain `retrieve`, `grade_docs`, `rewrite_query`, `web_search`, `generate`, and `check_hallucination`.
- Qwen grading preserves partial evidence; it is not a ground-truth oracle. Two high-ranked candidates are retained as extra candidate context, not automatically treated as true.
- Optional cloud-grader escalation requires one additional Groq request on uncertain project-specific questions, capped to one attempt per query; its occurrence is recorded as `grader_escalated`.
- Full outbound semantic verification remains enabled for all generated answers; lightweight checks are recorded as **shadow diagnostics**, not trusted for skipping verification.
- Public web search is allowed for insufficient *public* facts. Web sources cannot establish missing project-specific configurations. Private exact-data requests must not be forwarded to web or model APIs.
- `evaluation_result` contains per-query rows, model traces, provider health, cloud usage metadata (benchmark judge tokens excluded), and a unique configuration fingerprint for resume safety.
- Old V4 benchmark: 33/40 (82.5%) CRAG vs 31/40 (77.5%) Linear, **40 different questions and original corpus**. Latest prior V6.2 repeated run: 14/20 (70%) CRAG vs 17/20 (85%) Linear, on the 20-query subset and `quality` corpus. **Not a causal paired comparison.**
- Verified offline with `python -m unittest discover -s tests -v`; do not claim that passing offline tests proves better answer quality.

For the detailed design, testing hypotheses and preexisting results see `research/V63_DIAGNOSIS_AND_EXPERIMENTS.md`.
