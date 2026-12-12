import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))


def _launch_streamlit_if_needed():
    """Allows launching the UI directly via `python comparison.py`."""
    try:
        from streamlit.runtime.scriptrunner import get_script_run_ctx
        if get_script_run_ctx() is None:
            cmd = [
                sys.executable,
                "-m",
                "streamlit",
                "run",
                str(Path(__file__).resolve()),
                "--server.fileWatcherType",
                "none",
            ]
            raise SystemExit(subprocess.call(cmd))
    except ImportError:
        pass


_launch_streamlit_if_needed()

import pandas as pd
import streamlit as st
from evaluate import run_benchmark, load_cases, load_results, summarize, pct, latest_run, RESULT_ROOT
from src.vector_store import ingest_documents

test_cases = load_cases()
N = len(test_cases)
st.set_page_config(
    page_title=f"{N}-Query CRAG vs Linear RAG Benchmark",
    page_icon="📊",
    layout="wide",
)

st.title(f"📊 Full {N}-Query Benchmark & Trace Comparator")
st.caption(
    "Standard Linear RAG vs. Agentic Corrective RAG | Aditya Mishra (2025PAI7331) | "
    "Supervised by Dr. Manoj Kumar (NSUT)"
)

# --- SIDEBAR CONTROLS ---
with st.sidebar:
    st.header("Benchmark Controls")
    st.caption(f"Run or resume the {N}-query benchmark. Completed rows are checkpointed.")
    mode = st.radio("Benchmark mode", [f"Full ({N} queries)", "Quick (first 20 queries)"], index=0)
    limit = 20 if mode.startswith("Quick") else None
    target = limit or N
    resume = st.checkbox("Resume matching saved run", value=False)
    if st.button(f"Run {target} Queries Live", type="primary", use_container_width=True):
        bar = st.progress(0, text="Preparing benchmark...")
        try:
            rows = run_benchmark(resume=resume, delay=2, limit=limit, progress=lambda done,total,tc: bar.progress(done/total,text=f"Running {tc['id']} ({done+1}/{total})"))
            bar.progress(len(rows)/target,text=f"Completed {len(rows)}/{target} queries")
        except Exception as exc:
            st.error(f"Benchmark stopped: {exc}. Completed queries are saved; resume to retry.")
    runs = sorted((p for p in RESULT_ROOT.glob('run_*') if (p / 'comparison_cache.json').is_file()), reverse=True)
    current = latest_run()
    if current in runs:
        runs.remove(current)
        runs.insert(0, current)
    selected_run = st.selectbox('Saved evaluation run', runs, format_func=lambda p: p.name) if runs else None
    results = load_results(selected_run, require_current=False) if selected_run else []
    saved_target = N
    if selected_run:
        st.caption(str(selected_run))
        snapshot = selected_run / "test_queries.json"
        if snapshot.is_file():
            saved_target = len(json.loads(snapshot.read_text(encoding="utf-8")))
        meta_file = selected_run / 'run_metadata.json'
        if meta_file.is_file():
            meta = json.loads(meta_file.read_text(encoding='utf-8'))
            saved_target = meta.get("target_count", saved_target)
            st.caption(f"Version: {meta.get('version','unknown')} | Corpus: {meta.get('corpus_profile','legacy')}")
    category_options = ["All Categories"] + sorted({r["category"] for r in results})
    selected_cat = st.selectbox("Filter by Scenario Category", category_options)
    expand_all = st.checkbox("Expand All Query Trace Cards", value=False)
    if results:
        st.download_button("Download Full Trace JSON",json.dumps(results,indent=2),file_name=f"CRAG_{len(results)}of{saved_target}_Comparison.json",mime="application/json")


# --- MAIN DASHBOARD ---

if not results:
    st.warning(f"No current benchmark results. Run all {N} queries or use python evaluate.py.")
    st.stop()

stats = summarize(results)
if len(results) < saved_target:
    st.warning(f"Partial benchmark: {len(results)}/{saved_target} completed. Metrics below cover completed queries only.")
st.markdown(f"### Aggregate Performance Summary ({len(results)}/{saved_target} Queries)")
k1,k2,k3,k4,k5=st.columns(5)
k1.metric("Grounded Accuracy (CRAG)",pct(stats['crag_accuracy']))
k2.metric("Grounded Accuracy (Linear)",pct(stats['naive_accuracy']))
k3.metric("Expected Route / Outcome",pct(stats['route_match']))
k4.metric("Candidate Chunks Removed",pct(stats['removal']),f"{stats['raw']-stats['kept']}/{stats['raw']} graded")
k5.metric("Avg Latency (CRAG / Linear)",f"{stats['crag_ms']} ms",f"Linear: {stats['naive_ms']} ms")
st.caption("Automated reference-aware pass rates; review manually. Chunk removal is not context precision.")
st.caption(f"Gold-source retrieval hit (applicable questions): Linear {pct(stats.get('naive_gold_hit'))}, "
           f"CRAG {pct(stats.get('crag_gold_hit'))}. "
           + (f"Hybrid-only control accuracy: {pct(stats['hybrid_accuracy'])} "
              f"({stats['hybrid_ms']} ms mean)." if stats.get('hybrid_accuracy') is not None else ""))

# --- SUMMARY MATRIX TABLE ---
st.markdown(f"### Master {len(results)}-Question Trace Matrix")
table_data = []
for r in results:
    table_data.append({
        "ID": r["id"],
        "Category": r["category"],
        "Query": r["query"],
        "Linear RAG": "✅ PASS" if r["naive_pass"] else "❌ FAIL",
        "Linear (ms)": r["naive_latency_ms"],
        "CRAG Route": r["crag_route"],
        "Complexity": r.get("crag_complexity", "n/a"),
        "CRAG Gold Source": r.get("crag_gold_hit"),
        "All graded chunks (Kept/Raw)": f"{r['crag_kept_chunks']}/{r['crag_raw_chunks']}",
        "CRAG Status": r["crag_status"],
        "Agentic CRAG": "✅ PASS" if r["crag_pass"] else "❌ FAIL",
        "CRAG (ms)": r["crag_latency_ms"],
    })

st.dataframe(pd.DataFrame(table_data), use_container_width=True, hide_index=True)

st.divider()

# --- PER-QUESTION DETAILED SIDE-BY-SIDE TRACES ---
filtered_results = (
    results
    if selected_cat == "All Categories"
    else [r for r in results if r["category"] == selected_cat]
)

st.markdown(f"### 🔍 Detailed Question-by-Question Execution Traces ({len(filtered_results)} shown)")

for r in filtered_results:
    crag_badge = "✅ PASS" if r["crag_pass"] else "❌ FAIL"
    naive_badge = "✅ PASS" if r["naive_pass"] else "❌ FAIL"
    header = (
        f"**{r['id']}** [{r['category']}] — *{r['query']}*  |  "
        f"Linear: {naive_badge} ({r['naive_latency_ms']} ms)  vs.  "
        f"CRAG: {crag_badge} [{r['crag_route']} -> {r['crag_status']}] ({r['crag_latency_ms']} ms)"
    )

    with st.expander(header, expanded=expand_all):
        st.caption(f"**Expected Behavior:** {r.get('expected_behavior', '')}")
        st.caption(f"**Reference Answer:** {r.get('reference_answer', '')}")

        left_col, right_col = st.columns(2)

        # LEFT: LINEAR RAG TRACE
        with left_col:
            st.markdown("#### ❌ Standard Linear RAG (Single-Pass)")
            st.markdown("**Execution Trace:**")
            st.markdown(
                f"1. 🔍 `Retrieve (ChromaDB)`: blindly fetched top-{r['naive_chunks_used']} chunks\n"
                f"2. ⚠️ `Grade / Filter`: *Skipped (no relevance check)*\n"
                f"3. 📝 `Generate`: synthesized directly from all {r['naive_chunks_used']} chunks\n"
                f"4. ⚠️ `Hallucination Check`: *Skipped*"
            )
            st.markdown("**Generated Answer:**")
            if r["naive_pass"]:
                st.info(r["naive_answer"])
            else:
                st.error(r["naive_answer"])

            if r.get("naive_sources"):
                st.markdown("**Unfiltered Chunks Fed to LLM:**")
                for s in r["naive_sources"]:
                    st.caption(f"• {s}")

        # RIGHT: AGENTIC CRAG TRACE
        with right_col:
            st.markdown("#### ✅ Agentic CRAG (6-Node Cyclical Graph)")
            st.markdown("**Execution Trace:**")
            trace_md = "\n".join(
                [f"{i}. {step}" for i, step in enumerate(r.get("crag_trace", []), start=1)]
            )
            st.markdown(trace_md if trace_md else "_No trace recorded._")

            if r.get("was_rewritten"):
                st.caption(f"**Rewritten Query:** `{r.get('optimized_query')}`")

            st.markdown("**Final Output:**")
            if r["crag_status"] in ("no_context", "hallucinated"):
                st.warning(f"🛡️ **Safe Guardrail Output:** {r['crag_answer']}")
            elif r["crag_pass"]:
                st.success(r["crag_answer"])
            else:
                st.error(r["crag_answer"])

            if r.get("crag_sources"):
                st.markdown("**Final Retrieved Chunks Used:**")
                for s in r["crag_sources"]:
                    st.caption(f"• {s}")