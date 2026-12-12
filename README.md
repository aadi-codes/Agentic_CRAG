# agentic_crag — V6.1 Research Edition

**Six-node, evidence-aware Corrective RAG** with local Qwen2.5-3B-Instruct grading, Chroma dense+BM25 retrieval, cross-encoder reranking, public web fallback, Groq answer generation, and a mandatory LLM grounding check. This is an **experimental research build**, not a validated accuracy improvement.

## 1. What's new

- **Fine-grained index**: 250-character chunks, 25-character overlap; adaptive selection starts at **six chunks** (complex cases can take eight). The former setting was 500/50/top-3. These are character counts, not token counts.
- **Keep partial evidence**. Even when Qwen declines a chunk, a strong lexical hit may be retained as *partial* evidence requiring verification; it is never marked fully sufficient by that rule.
- **Grader reliability**: compact JSON, two attempts, and a *flagged* deterministic fallback so malformed JSON does not silently become a successful judgement. `verify.py` still flags a degraded grading test as unhealthy.
- **Source-aware routing**: ordinary public questions with missing local evidence actually reach web search. Web text can supply general background but **cannot** establish facts about this project's implementation.
- **Neighboring-context recovery**: optional one-hop expansion within the same original page/file to reduce the loss of facts split by short chunks. Measured separately.
- **Verification shadow mode**: lightweight citation/numeric checks are recorded but do **not** bypass the full LLM verifier. We are not claiming a latency win from skipped verification.
- **Paired benchmark diagnostics**: original 100 test cases unchanged, per-stage timing, source hit before/after filtering, web use, grader degradation, and optional hybrid-only baseline.

## 2. Hardware / installs

- NVIDIA Colab T4 recommended. Qwen3B uses PyTorch FP16 on CUDA; on CPU the model uses much more RAM.
- Python 3.11/3.12 preferred on a local system; Colab's newer image may also work, but package versions must be checked.
- Dependencies are installed in the active Colab runtime or a project-local Python virtual environment, never automatically globally on your laptop.
- **Never push `.env`, API keys, model cache, vector databases or results into a public GitHub repository.**

### Colab: new notebook, separate cells

1. Runtime → Change runtime type → **T4 GPU**.
2. Clone the **same GitHub branch** as the code below. For a private repo, use the authorized token method already configured in Colab Secrets:

```python
!git clone --branch v6.1-research https://github.com/YOUR_USERNAME/agentic_crag.git /content/agentic_crag
%cd /content/agentic_crag
```

3. Install once per new runtime:

```python
%pip install -r /content/agentic_crag/requirements.txt
```

4. Add `GROQ_API_KEY` in Colab **Secrets** (enable notebook access), then:

```python
from google.colab import userdata
import os, torch
os.environ['GROQ_API_KEY'] = userdata.get('GROQ_API_KEY')
os.environ['CRAG_LOCAL_DEVICE'] = 'cuda'
os.environ['CRAG_CORPUS'] = 'quality'
print('CUDA:', torch.cuda.is_available())
```

5. Verify local models and grading:

```python
!python /content/agentic_crag/verify.py
```

6. Run a 20-query **smoke benchmark** (first 20 are not the full distribution):

```python
!python /content/agentic_crag/evaluate.py --limit 20
```

7. Then run all 100 in a **separate results folder**:

```python
!python /content/agentic_crag/evaluate.py
```

For quota interruptions use `--resume` with the *same* command and same environment settings. Errors are written to `evaluation_result/run_*/benchmark_errors.json`, and successes are checkpointed per query. The full run is distinct from the 20-query run.

8. Directly download all results after a benchmark:

```python
from google.colab import files
import shutil
archive=shutil.make_archive('/content/agentic_crag_results','zip','/content/agentic_crag/evaluation_result')
files.download(archive)
```

**Note:** Colab's `/content` filesystem is temporary. Download results before the runtime expires; optionally mount Google Drive. Model cache is `/content/agentic_crag/.model_cache/huggingface` by default.

### Local Windows laptop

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

Replace the path with your actual folder. `.venv` is per-machine; recreate it after moving the project.

## 3. Reproducible chunk-size experiments

**Do not compare old V6 percentages to new V6.1 percentages without matching query IDs, data, model, judge, and hardware.** Every configuration creates a separate result run and uses a configuration-specific Chroma index folder.

Set configuration **before importing `evaluate.py` or `src.vector_store`** in the Colab runtime (or restart the runtime). Run each profile as a distinct benchmark.

| Profile | CHUNK_SIZE | OVERLAP | SIMPLE_K | MODERATE_K | COMPLEX_K | Neighbor |
|---|---:|---:|---:|---:|---:|---:|
| A — coarse control | 500 | 50 | 3 | 3 | 3 | 0 |
| B — fine selection | 250 | 25 | 6 | 6 | 6 | 0 |
| C — fine + adjacent rescue | 250 | 25 | 6 | 6 | 6 | 1 |
| D — adaptive extension (default) | 250 | 25 | 6 | 6 | 8 | 1 |

For example, run profile B from a **fresh session before the first model/code import**:

```python
import os
os.environ.update(CRAG_CHUNK_SIZE='250', CRAG_CHUNK_OVERLAP='25',
                  CRAG_SIMPLE_K='6', CRAG_MODERATE_K='6', CRAG_COMPLEX_K='6',
                  CRAG_NEIGHBOR_WINDOW='0')
```

Results fingerprint includes the effective configuration. **500×3 = 1500 and 250×6 = 1500 nominal characters**, *not exactly equal information*: overlap, duplication, chunk boundaries and tokenization matter. Grading six passages can also cost more than grading three; measure it.

`CRAG_VERBOSE=1` enables detailed messages. Default terminal output stays compact.

## 4. Research controls

```cmd
python -m unittest discover -s tests -v
python evaluate.py --limit 20 --hybrid-baseline
python research/compare_runs.py path/to/baseline_run path/to/candidate_run
```

The hybrid-only control adds inference calls. `research/compare_runs.py` compares **shared completed query IDs only**, so partial runs cannot distort the denominator. Full benchmark judging uses the same model as generation by default and needs independent/manual verification for publication.

See `RESEARCH_NOTES.md` for hypotheses, limitations of both reference papers, relevant related work, and a pre-registered ablation plan. No claim of a novel method or better accuracy is made without additional experiments.
