# Agentic CRAG V6.4 — Gemini Cloud Reasoning Edition

Research project: **Agentic Framework for Corrective RAG: Integrating Small Language Models for Dynamic Evaluation and Context Filtering**.

The extracted **project folder name remains `agentic_crag`**. Six LangGraph nodes, hybrid ChromaDB/BM25 retrieval, local Qwen2.5-3B grading, Gemini generation and verification, and a 100-query research benchmark are preserved.

> **Current status:** offline unit tests only. This Gemini migration has passed offline tests but has **not** been live-tested against the Gemini API or scored for accuracy. Earlier V6.4+Groq achieved 95% in one 20-query run; that does **not** establish Gemini accuracy. The research target is >94% on independent evaluation.

## What's different from V6.3

- 500-character chunks/50-character overlap by default; 250/25 remains configurable for ablation.
- Indexes source document titles with chunks for cheap context-aware retrieval (without an extra LLM call).
- Uses original + synonym-expanded BM25, dense retrieval, RRF, and cross-encoder ranking blended with fused scores.
- Retrieves up to 6/7/8 chunks for simple/moderate/complex queries; protects selected concept-bearing passages.
- Recovers verbatim complete short local `.txt` documents (<=1,800 characters) when a matching chunk is selected. Larger files use bounded adjacent passages.
- Prompts emphasize exact answer terminology and complete requested facts; same bounded verification method.
- Official Google Gen AI SDK handles text and JSON responses, including Gemini token accounting. Truncated outputs are retried with low thinking, and 429 quotas propagate to the checkpoint runner.
- `research work/new findings/` and `research work/research results/` are **excluded from Git**.

## Project layout

```text
agentic_crag/
├── .env.example               # Configuration template; never commit .env
├── .gitignore                 # Includes research work/, caches and run outputs
├── README.md
├── evaluate.py                # --limit 20, --resume, all 100
├── verify.py                  # --web to check web search without loading Qwen
├── app.py                     # Optional Streamlit RAG app
├── comparison.py              # Optional result viewer
├── requirements.txt
├── test_queries.json          # Same original 100-query benchmark
├── data_v5/                   # Same original 11 source documents
├── src/                       # Six-node LangGraph, retrieval, grading, coverage
├── tests/                     # Offline regression tests
├── evaluation_result/         # Canonical resumable output, Git-ignored
└── research work/             # Git-ignored; included in this release ZIP
    ├── new findings/          # Video analysis, papers, hypotheses, archived notes
    └── research results/      # Previous result snapshot + mirrored new results
```

## New Google Colab notebook — run each command in its own cell

**1. Runtime → Change runtime type → T4 GPU.**

```python
!nvidia-smi
```

**2. Clone your repository.** First upload the *code files* from this ZIP to your GitHub `agentic_crag` repository on a new `v6.4-gemini` branch. Do not stage `.env`, weights, databases, results, or `research work/`. Replace `YOUR_USERNAME`:

```python
!git clone -b v6.4-gemini https://github.com/YOUR_USERNAME/agentic_crag.git /content/agentic_crag
%cd /content/agentic_crag
```

For a **private** repository, use a read-only GitHub token stored in Colab Secrets and an authenticated clone; do not write tokens in a notebook cell or clone URL.

If you prefer your established Colab directory `/content/Agentic_CRAG`, clone into that directory and use `/content/Agentic_CRAG/evaluate.py` in the commands below. The ZIP and Git repository directory are still named `agentic_crag`.

**3. Install dependencies:**

```python
%pip install -r /content/agentic_crag/requirements.txt -q
```

**4. Configure Colab Secrets.** Set `GEMINI_API_KEY`, enable notebook access. Keep your working `TAVILY_API_KEY` for public web evidence. Run:

```python
import os, torch
from google.colab import userdata
os.environ['GEMINI_API_KEY'] = userdata.get('GEMINI_API_KEY').strip()
os.environ['CRAG_GENERATION_MODEL'] = 'gemini-3.8-flash'
os.environ['CRAG_VERIFY_MODEL'] = 'gemini-3.8-flash'
os.environ['BENCHMARK_JUDGE_MODEL'] = 'gemini-3.8-flash'
os.environ['CRAG_LOCAL_DEVICE'] = 'cuda'
os.environ['CRAG_CORPUS'] = 'quality'
os.environ['TAVILY_API_KEY'] = userdata.get('TAVILY_API_KEY').strip()
os.environ['CRAG_WEB_PROVIDER'] = 'tavily'
print('CUDA:', torch.cuda.is_available())
```

Never print API keys, save them in `.env`, or include them in Git commits.

**5. Check Gemini API and web search BEFORE benchmarking** (neither test downloads Qwen):

```python
!python /content/agentic_crag/verify.py --gemini
```

Then verify Tavily:

```python
!python /content/agentic_crag/verify.py --web
```

If no usable sources, fix DDGS or enable Tavily before testing public questions. Internet availability varies by Colab session and backend.

**6. Verify local models** (downloads model weights into the project cache on the first run):

```python
!python /content/agentic_crag/verify.py
```

**7. Run initial 20 queries:**

```python
!python /content/agentic_crag/evaluate.py --limit 20 --delay 4
```

**8. Resume exactly this run after rate limits/interruption** (same code, data and settings; checkpoints must still exist):

```python
!python /content/agentic_crag/evaluate.py --limit 20 --resume --delay 4
```

**9. Only after reviewing 20-query results, run all 100:**

```python
!python /content/agentic_crag/evaluate.py --delay 4
```

For full-run resumption: `!python /content/agentic_crag/evaluate.py --resume --delay 4`.

**10. Download results directly**, after benchmark completion:

```python
from google.colab import files
import shutil
zipfile = shutil.make_archive('/content/Agentic_CRAG_Results', 'zip',
                              '/content/agentic_crag/evaluation_result')
files.download(zipfile)
```

Colab `/content` is temporary. For durable research output, copy `evaluation_result/` to your Google Drive after each session or use your previous Google Drive symlink setup **before starting** the benchmark. New runs are also summarized in `research work/research results/`; that folder is not uploaded to Git.

## On another Windows/Linux device

1. Install Python 3.11/3.12 and Git. Install appropriate GPU-enabled PyTorch if available.
2. Extract the `agentic_crag` folder, then `python -m venv .venv`.
3. Activate: Windows `.venv\Scripts\activate` or Linux `source .venv/bin/activate`.
4. Install: `python -m pip install -r requirements.txt`.
5. Copy `.env.example` to `.env`, add your Gemini API key **only in this local file**.
6. Run `python verify.py --web`, `python verify.py`, then `python evaluate.py --limit 20`.

`.venv` keeps Python dependencies inside the project, but Python interpreter and GPU drivers still belong to the host system. `.model_cache` and generated ChromaDB are Git-ignored and device-local.

## Offline checks

```bash
python -m unittest discover -s tests -v
python -m compileall -q src evaluate.py verify.py
```

These tests use stubs and local text; **they do not establish model accuracy**.

## Repeatable research experiments

Change only the named variable(s) between separate benchmark runs (the checkpoint fingerprint incorporates these settings):

| Experiment | Configuration | Why |
|---|---|---|
| Default | chunk 500, overlap 50, contextual index on | Accuracy-oriented version |
| Chunk ablation | `CRAG_CHUNK_SIZE=250`, `CRAG_CHUNK_OVERLAP=25` | Test 250/25 fairly |
| Context ablation | `CRAG_CONTEXTUAL_INDEX=0` | Measure source-title effect |
| Parent ablation | `CRAG_SHORT_PARENT=0`, `CRAG_NEIGHBOR_WINDOW=0` | Measure larger evidence recovery |
| Rank fusion ablation | `CRAG_RERANK_WEIGHT=1.0` | Revert to cross-encoder-only ranking |
| Cloud grading ablation | `CRAG_GRADER_ESCALATION=off` | Remove optional larger-model grading |

Set variables in the Python notebook **before calling `!python`**, e.g. `os.environ['CRAG_CHUNK_SIZE']='250'`, or in `.env` for a fresh local process. A modified configuration needs a **fresh non-resume** run; previously recorded results are preserved. Ingest rebuilds the index for the chosen configuration.

### Research ethics and accuracy measurement

The benchmark should not be altered to reward this new method. Do not insert the query reference answers into the knowledge base or prompts. The familiar 20 queries have already influenced troubleshooting and are **a development regression set**. Report answer correctness, groundedness, answer completeness, source passage recall, and infrastructure errors separately. Use a held-out multi-hop/public QA set and independent review before claiming >94% or new research novelty.

See `research work/new findings/Video_methods_and_decisions.md` and `Research_questions_and_experiments.md` for the transcript-based method review, citations and proposed ablations.

## Gemini migration: cloud tasks and research comparability

- **Generation:** `CRAG_GENERATION_MODEL=gemini-3.8-flash` (default thinking `medium`). Both Linear RAG and Agentic CRAG use this same generator.
- **Verification and optional grading escalation:** `CRAG_VERIFY_MODEL=gemini-3.8-flash` (default thinking `low`), requested as JSON when needed.
- **Automated benchmark judging:** `BENCHMARK_JUDGE_MODEL=gemini-3.8-flash` (default thinking `low`), counted separately from pipeline usage.
- **Local components unchanged:** Qwen2.5-3B, MiniLM embeddings, BM25, cross-encoder, ChromaDB, six-node LangGraph.
- **Public evidence:** Tavily, with DDGS as optional fallback.
- **No Groq key or Groq Python package is required.** Use the official `google-genai` package, **not** the discontinued `google-generativeai` SDK.
- Thinking tokens are tracked separately in `comparison_cache.json` as `thinking_tokens` and included in `total_tokens` when Gemini returns those fields. The Markdown summary reports total cloud tokens (including thinking tokens when reported), plus the thinking-token component separately.
- **Existing Groq-run accuracy cannot be used as a matched cloud-model comparison.** Generation, verifier, and benchmark-judge models changed. Run a fresh 20-query test, and independently inspect judge disagreements.
- Each model ID is configurable. Run `verify.py --gemini` to test access to model IDs allowed by your Google AI Studio account before starting a benchmark.
- Gemini API rate and price tiers depend on the account and model. The benchmark stops and preserves checkpoints after a 429. Wait for quota recovery, then resume the same run with unchanged code/configuration.
