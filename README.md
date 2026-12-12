# Agentic CRAG V5 Portable

One standalone project for a fresh Windows or Linux machine. No previous CRAG version or patch is needed. This edition uses the original V5 PyTorch/Transformers Qwen2.5-3B-Instruct local grader, not the V5.1 GGUF/llama.cpp backend that failed on the previous laptop. It automatically selects CUDA when available, otherwise CPU. The six-node architecture, hybrid retrieval, quality corpus, 100-query dataset and PASS/FAIL evaluation are preserved.

## 1. Requirements

- Python 3.11 or 3.12 (64-bit), internet access, and a Groq API key (https://console.groq.com/keys).
- Recommended for CPU inference: 32 GB RAM. CPU grading uses FP32 (about 12.4 GB for weights alone), so 8 GB RAM is unsuitable.
- Recommended for GPU inference: NVIDIA GPU with at least 8 GB VRAM (12 GB or more preferable) and 16 GB system RAM or more. The grader uses FP16 on CUDA; the reranker also uses the selected device. Actual memory requirements vary with context and software.
- At least 20 GB free storage recommended for Python packages, model cache and results. A CUDA installation may require more.
- No Ollama, llama-cpp-python, Visual Studio C++ Build Tools or GGUF model is required.

## 2. Extract and create a fresh environment (Windows CMD)

Extract `CRAG_V5_Portable.zip` to any folder. Open Command Prompt in the extracted `CRAG_V5_Portable` folder (type `cmd` in File Explorer's address bar). Run these commands one at a time:

```cmd
py -3.12 -m venv .venv
.venv\Scripts\activate.bat
python -m pip install --upgrade pip
```

If using Python 3.11, use `py -3.11 -m venv .venv` instead. If `py` is not available but `python --version` shows a supported Python, use `python -m venv .venv`. You should see `(.venv)` in CMD. Do not copy a virtual environment from the old laptop.

## 3. Install dependencies

If the new machine has an NVIDIA GPU and you want GPU inference, install a CUDA-enabled PyTorch build first. Use the official selector at https://pytorch.org/get-started/locally/ (Windows, Pip, Python, appropriate CUDA version) and run its pip command inside the activated environment. Ensure the NVIDIA driver is compatible. This is the only hardware-dependent installation step.

Then install the project dependencies (CPU-only machines can run this directly):

```cmd
python -m pip install -r requirements.txt
python -m pip check
python -c "import torch; print('PyTorch:', torch.__version__); print('CUDA available:', torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU mode')"
```

If you expected GPU acceleration but CUDA is False, fix the PyTorch/driver installation before continuing. Otherwise the project will use CPU. Dependency versions are constrained in requirements.txt; the installed versions and device are recorded in run metadata. No full dependency installation was performed on the destination machine during packaging.

## 4. Configure the API key

```cmd
copy .env.example .env
notepad .env
```

Replace `your_key_here` with your own Groq API key, save and close Notepad. Leave `CRAG_LOCAL_DEVICE=auto` and `CRAG_CORPUS=quality` unchanged. Never share the `.env` file. A real key is not included in the ZIP. You can skip this step temporarily if only running the local verification script, but it is required for the benchmark and application.

## 5. Verify and download models (first run only)

```cmd
python verify.py
```

This downloads the three local models, builds the ChromaDB index, and performs a real local retrieval and grading smoke test without Groq calls. Wait for the final message `Local model inference and JSON parsing completed`. The first run includes model downloads and initialization; do not use it as steady-state latency. The default cache is `.model_cache/huggingface/` inside this project, created automatically. No D-drive path is hardcoded. You can override `HF_HOME` in `.env` if you prefer a different disk.

Local models: `sentence-transformers/all-MiniLM-L6-v2` (embeddings), `cross-encoder/ms-marco-MiniLM-L6-v2` (reranking), and `Qwen/Qwen2.5-3B-Instruct` (grader). Groq `openai/gpt-oss-20b` is used remotely, not downloaded. The Qwen download alone is approximately 6 GB, with greater runtime memory on CPU.

## 6. Run the first 20 queries

```cmd
python evaluate.py --limit 20
```

Runs both Linear RAG and CRAG on the first 20 entries in the existing mixed order (not Q1 through Q20 by ID). The first 20 contain 3 direct, 7 ambiguous, 5 web and 5 adversarial queries. This is a smoke benchmark, not a balanced estimate. Confirm that 20/20 are scored before starting the full test.

If interrupted or limited by Groq quota, wait for quota to become available and run:

```cmd
python evaluate.py --limit 20 --resume
```

## 7. Run the complete 100-query benchmark

```cmd
python evaluate.py
```

Runs all 100 queries (25 per category), including the first 20 again, as a new independent benchmark. Both systems run for every query. The quick and full results are not mixed. Free API quota may require multiple sessions.

To resume the full run:

```cmd
python evaluate.py --resume
```

The runner checkpoints each completed query, logs infrastructure errors separately, and stops on rate-limit errors. A malformed response or failed web request is unscored, not an automatic FAIL. Resume only with the same code, dataset, corpus, device and dependency configuration. Do not run two evaluators simultaneously. Use Ctrl+C to stop a run if necessary; completed queries are retained.

## 8. View results or use the application

```cmd
python -m streamlit run comparison.py
```

Select a saved run in the sidebar to inspect accuracy, latency, traces and individual answers. For interactive single-question testing, use a separate session after stopping the benchmark:

```cmd
python -m streamlit run app.py
```

If the index is missing, click Re-index ChromaDB in the sidebar. Do not upload new data while benchmarking; that changes the corpus and may invalidate comparisons.

## 9. Results and portability

Each run creates a timestamped folder inside `evaluation_result/` containing `benchmark_results.csv`, `benchmark_summary.md`, `benchmark_chart.png`, `comparison_cache.json`, `benchmark_errors.json`, `run_metadata.json`, and a query snapshot. The CSV/summary/chart appear once at least one query is scored and the run exits or is stopped cleanly. The JSON checkpoint is updated after each scored query. Old runs are not overwritten.

To move the project again, copy the source folder (and results if needed), excluding `.venv`, `__pycache__`, generated vector databases and optionally `.model_cache`. Create a new environment and repeat steps 2–4. Model weights can be downloaded again or copied if the cache is intact. Use a fresh run when changing hardware to avoid mixing latency measurements. Keep your API key private.

## 10. Research notes

The included `data_v5/` is the unchanged improved 11-document V5 corpus, including synthetic noise. The original `data/` folder is deliberately not bundled because it contains sensitive records and is unnecessary for the default run. If you need an architecture-only comparison, copy the reviewed original `data/` folder from your old project, set `CRAG_CORPUS=original` in `.env`, and start a new run. The baseline and CRAG use the same selected corpus within each run. Both can send retrieved evidence to Groq; local grading is not an end-to-end privacy guarantee. Do not upload confidential data.

The V5 six nodes remain retrieval, binary relevance/sufficiency grading, rewrite, web search, generation, and verification. Hybrid retrieval returns top 3 new local passages per attempt; retained evidence may accumulate. A single structured cloud verification call checks each draft. The judge remains reference-aware PASS/FAIL, with the same default model as generation. Automated judging and web snippets require manual validation. Context removal is not measured precision. The original 40 queries were used during development, so this 100-query benchmark is not fully unseen. Compare V4.a and V5 using the same corpus if isolating architecture effects.

## 11. Linux (optional)

Use Python 3.11/3.12 and `python3 -m venv .venv`, then `source .venv/bin/activate` instead of the Windows activation command. Use `cp .env.example .env` and a text editor. All other Python commands are the same. For NVIDIA, use the Linux PyTorch selector. Linux and Windows live inference have not been tested during packaging.

## Package verification

The original V5 offline tests (20 tests) passed on the packaging environment with mocked model/API calls, including dataset validation, grading, routing, quota recovery, quick/full separation and resume. Python syntax was checked. The ZIP contains no test scripts from previous versions, credentials, weights, environments or benchmark results. Live Groq calls, dependency installation on the destination machine and actual local inference are still pending. Use steps 3–6 to verify them before the full benchmark.
