# Agentic CRAG V6 — Adaptive Corrective RAG (experimental)

A full standalone revision of **CRAG_V5_Portable**. The V5 baseline stays separate: **V6 results are new experiments, not validated improvements**. It keeps a six-node LangGraph graph and the original 100-query dataset and 11-document quality corpus. Original Linear RAG behavior remains available. For a better architecture-specific comparison, an **optional** hybrid-only baseline is included.

## What changed in V6

1. **Zero-API-call complexity routing:** simple/moderate/complex questions receive 3/4/5 local chunks, respectively. This is an initial transparent heuristic, **not a trained classifier**. Complexity influences retrieval effort, *never* factual truth thresholds.
2. **Unified Qwen grading + refinement:** one local response selects relevant chunks, judges whether evidence is sufficient, classifies question scope, and optionally supplies a refined query. The rewrite *node* is retained for the six-node graph but makes **no separate Groq call**. Refined queries must preserve numeric values and identifiable entities.
3. **Less over-rejection, without accepting fiction:** the new grader explicitly keeps partial factual support. The normal success path does not rewrite or search the web unnecessarily. Public simple questions with insufficient local evidence go directly to web search.
4. **Web fallback:** HTTPS snippets undergo lightweight topical screening; the response is still verified by the cloud verifier. Web excerpts are **not** independently authenticated and are labeled as such. Web material cannot be treated as instructions.
5. **Shorter prompts, capped completions:** the Qwen grader emits compact JSON; generator is asked for concise but complete technical answers; the verifier emits compact JSON. These changes have **not been proved** to reduce total token use or preserve accuracy yet.
6. **Quieter CLI:** one concise status line per scored query; set `CRAG_VERBOSE=1` for node-level messages. Complete execution traces are still recorded in `comparison_cache.json`.
7. **Better diagnostics:** per-stage milliseconds, complexity class, source-hit rate for applicable questions, optional hybrid-only control, benchmark fingerprinted checkpointing, and explicit infrastructure failure reporting.

## File overview

- `src/graph.py` — six-node graph and routing.
- `src/adaptive.py` — transparent complexity/sensitivity heuristics.
- `src/nodes.py` — retrieval, unified local grader, local refinement, web, generation, verification, and two baselines.
- `src/local_grader.py` — Qwen2.5-3B-Instruct on PyTorch (FP16 CUDA or FP32 CPU).
- `src/vector_store.py` — Chroma semantic + BM25 + cross-encoder fusion/reranking.
- `evaluate.py` — 20/100-query benchmark; optional hybrid control, resume.
- `app.py` / `comparison.py` — Streamlit demo and dashboard.
- `tests/` — tests that use no API or model downloads.
- `V5_78Q_Diagnostics.md` — honest analysis of the 78 completed V5 results. Do not treat this as V6 results.

## Recommended: separate V6 Git branch

If your existing repository is `agentic_crag`, **do not overwrite V5 on main without a backup**. On your laptop, open a terminal in its root and run:

```cmd
git status
git switch -c v6-adaptive
```

Copy the **contents** of this V6 `agentic_crag` folder into your repository root, replacing corresponding source files; do not copy a second nested folder. Exclude `.env`, `.venv`, model cache, vector DB and previous results. Check `git status` for leaked secrets before committing:

```cmd
git add .
git commit -m "V6 adaptive routing and unified grading"
git push -u origin v6-adaptive
```

> Important: A batchmate's review reported API keys in a WhatsApp-named `.env` file in **their copy**. That file is not included in this package. Check your actual GitHub repository; rotate any key that was committed, including keys only in history. `.gitignore` cannot undo past commits.

## Google Colab (new notebook, separate cells)

**1.** Runtime → Change runtime type → **T4 GPU**, then:

```python
!nvidia-smi
```

**2.** For a public GitHub repository, clone V6 branch (replace username):

```python
!git clone --branch v6-adaptive https://github.com/YOUR_USERNAME/agentic_crag.git /content/agentic_crag
%cd /content/agentic_crag
```

If your repository is **private**, use a Colab Secret `GITHUB_TOKEN` with read-only access and the authenticated clone method from the setup you previously used; avoid printing or putting the token in a URL or a notebook. From a cloned repo, `!git checkout v6-adaptive` selects the V6 branch.

**3.** Install requirements (no local virtual environment is needed in Colab):

```python
%pip install -r requirements.txt
```

Restart the runtime only if Colab requests it; if restarted, rerun the earlier setup cells.

**4.** Add `GROQ_API_KEY` in Colab's **Secrets** panel, enable notebook access, then:

```python
from google.colab import userdata
import os, torch
os.environ['GROQ_API_KEY'] = userdata.get('GROQ_API_KEY')
os.environ['CRAG_LOCAL_DEVICE'] = 'cuda'
os.environ['CRAG_CORPUS'] = 'quality'
print('CUDA available:', torch.cuda.is_available())
```

**5.** To **persist results**, mount Drive and replace the new project’s result directory with a symlink **before running benchmarks**:

```python
from google.colab import drive
from pathlib import Path
import shutil

drive.mount('/content/drive')
project = Path('/content/agentic_crag')
results = project/'evaluation_result'
backup = Path('/content/drive/MyDrive/Agentic_CRAG_V6_Results')
backup.mkdir(parents=True,exist_ok=True)
if results.exists() and not results.is_symlink():
    shutil.copytree(results, backup, dirs_exist_ok=True)
    shutil.rmtree(results)
if not results.is_symlink():
    results.symlink_to(backup, target_is_directory=True)
print('Saving to:', results.resolve())
```

**6.** Local verification, then short and full benchmarks **in distinct cells, sequentially**:

```python
!python verify.py
```

```python
!python -m unittest discover -s tests -q
!python evaluate.py --limit 20
```

```python
!python evaluate.py
```

Resume matching V6 runs after a quota reset or interruption (separate quick/full runs):

```python
!python evaluate.py --limit 20 --resume
# Or for the full run:
!python evaluate.py --resume
```

**Optional:** `!python evaluate.py --limit 20 --hybrid-baseline` adds a hybrid-only comparison with **extra generator and judge API calls**, so it is **off by default**. It creates a separate run fingerprint. To resume, include the same `--hybrid-baseline` option.

## Download results from Colab

View `MyDrive/Agentic_CRAG_V6_Results` in [Google Drive](https://drive.google.com) and download any run folder, or use:

```python
from google.colab import files
import shutil
archive = shutil.make_archive('/content/Agentic_CRAG_V6_Results', 'zip',
                              '/content/drive/MyDrive/Agentic_CRAG_V6_Results')
files.download(archive)
```

## Updating V6 on Colab

Push laptop edits to the `v6-adaptive` branch, then on a fresh session clone it again. Inside a live session (with no benchmark running):

```python
%cd /content/agentic_crag
!git pull --ff-only
```

For private repositories, use your authenticated update workflow. Reinstall dependencies if `requirements.txt` changes. Do not modify code/corpus/judge **during** a running or resumable benchmark; fingerprints deliberately prevent mixing incompatible runs.

## CLI on Windows or Linux

Python 3.11 or 3.12 is recommended; a CUDA-enabled PyTorch installation is needed for NVIDIA GPU inference. On Windows CMD:

```cmd
py -3.12 -m venv .venv
.venv\Scripts\activate
python -m pip install -r requirements.txt
copy .env.example .env
python verify.py
python evaluate.py --limit 20
python evaluate.py
```

On Linux, create with `python3 -m venv .venv` and activate with `source .venv/bin/activate`. Set `GROQ_API_KEY` via environment or `.env`. Models cache under `.model_cache/huggingface` by default; no GGUF/llama.cpp needed.

## Research and safety limitations

- **No measured V6 improvement yet.** The only available actual benchmark is the *partial* V5 78-query result. Run V6 with the same corpus, query order, hardware, judge version and reporting rules before claiming superiority. Ideally rerun V5 alongside V6 for a controlled ablation.
- The original 100-query benchmark has 25 queries per category, and some questions were used during development. It is not a fully unseen test suite. Query labels and gold answers are **never input to the live classifier**.
- Both baselines send retrieved evidence to the Groq endpoint. For sensitive real-world data, do not benchmark without permission and an approved privacy design. The V6 sensitive-query guard is a heuristic, not a certified data-loss-prevention system.
- The same default Groq model generates answers and judges them. Set `BENCHMARK_JUDGE_MODEL` for an available independent judge and keep it identical across V5/V6 comparisons. Manual validation matters.
- The hybrid-only control isolates some benefits of retrieval ranking from the corrective loop. It is optional because it adds daily cloud token usage.
- Web snippets are **not authoritative** merely because a verifier found an answer consistent with them. Source checking is intentionally lightweight to reduce cost, not a proof of factual accuracy.
- Automated source hit rate measures the presence of a named source in retrieved documents; it is not recall, precision, or evidence sufficiency.
- A trained query complexity classifier would require an independently labeled, out-of-sample dataset and a properly specified validation process. It is intentionally **not trained** on the current small, development-exposed 100-query benchmark.
- Node-level latency excludes indexing/warmup; benchmark pipeline latency excludes automated judge calls. Actual network cost, completion tokens, and API throughput remain hardware/provider-dependent.

## Offline verification

Run `python -m unittest discover -s tests -v`. These tests mock the inference backend and do not validate actual model quality. A real Colab `verify.py` and a new 20-query run are required before drawing conclusions.
