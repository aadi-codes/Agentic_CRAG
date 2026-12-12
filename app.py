import json
import os
import sys
import time
from pathlib import Path
import streamlit as st

FILE = Path(__file__).resolve()
ROOT = FILE.parent
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))

from src.graph import app as crag_app
from src.nodes import run_naive_rag
from src.vector_store import DATA_DIR, ingest_documents

st.set_page_config(page_title="Agentic CRAG Framework", page_icon="🤖", layout="wide")

st.title("🤖 Agentic Framework for Corrective RAG")
st.caption("Developed by Aditya Mishra (2025PAI7331) | Supervised by Dr. Manoj Kumar | NSUT M.Tech AI")


def load_demo_presets():
    preset_file = ROOT / "test_queries.json"
    if preset_file.exists():
        try:
            return json.loads(preset_file.read_text(encoding="utf-8"))
        except Exception:
            return []
    return []


# --- SIDEBAR: DEMO PRESETS & SYSTEM CONTROLS ---
with st.sidebar:
    st.header("🎯 Teacher Demo Presets")
    presets = load_demo_presets()
    selected_preset = None

    if presets:
        categories = sorted(list({p["category"] for p in presets}))
        chosen_cat = st.selectbox("1. Select Test Scenario", categories)
        cat_queries = [p for p in presets if p["category"] == chosen_cat]
        chosen_label = st.selectbox(
            "2. Select Sample Query",
            [f"{p['id']}: {p['query']}" for p in cat_queries],
        )
        selected_preset = next(
            p for p in cat_queries if f"{p['id']}: {p['query']}" == chosen_label
        )
        st.info(f"**Expected Behavior:** {selected_preset['expected_behavior']}")
        if st.button("📋 Load Preset into Query Box", use_container_width=True):
            st.session_state["query_input"] = selected_preset["query"]
    else:
        st.caption("No `test_queries.json` found. Enter custom queries directly.")

    st.divider()
    compare_mode = st.checkbox(
        "⚖️ Side-by-Side Naive RAG Comparison",
        value=True,
        help="Runs standard single-pass RAG alongside Agentic CRAG to highlight noise filtering and hallucination prevention.",
    )

    st.divider()
    st.header("⚙️ Knowledge Base Controls")
    uploaded_files = st.file_uploader(
        "Upload `.txt` or `.pdf` files",
        type=["txt", "pdf"],
        accept_multiple_files=True,
    )
    if uploaded_files:
        os.makedirs(DATA_DIR, exist_ok=True)
        for uf in uploaded_files:
            (Path(DATA_DIR) / uf.name).write_bytes(uf.getbuffer())
        st.warning(f"Saved {len(uploaded_files)} file(s) to {DATA_DIR}. This changes the benchmark corpus; run a new evaluation (do not resume an old one).")

    if st.button("🔄 Re-index ChromaDB", use_container_width=True):
        with st.spinner("Updating local vector index..."):
            db = ingest_documents()
            if db:
                st.success("Vector Database updated!")
            else:
                st.warning(f"No valid .txt or .pdf files found in {DATA_DIR}.")


# --- MAIN QUERY INTERFACE ---
if "query_input" not in st.session_state:
    st.session_state["query_input"] = (
        presets[0]["query"] if presets else "How does the CRAG framework prevent hallucinations?"
    )

user_query = st.text_input(
    "Research Question:",
    key="query_input",
    placeholder="Enter a question or load a preset from the sidebar...",
)

run_clicked = st.button("🚀 Run Evaluation", type="primary")

if run_clicked and user_query.strip():
    query_clean = user_query.strip()

    # 1. Run Naive RAG Baseline (if enabled)
    naive_result = None
    if compare_mode:
        with st.spinner("Running Standard Linear RAG baseline..."):
            naive_result = run_naive_rag(query_clean)

    # 2. Run Agentic CRAG Pipeline
    initial_state = {
        "original_question": query_clean,
        "question": query_clean,
        "documents": [],
        "raw_doc_count": 0,
        "filtered_doc_count": 0,
        "raw_context_chars": 0,
        "kept_context_chars": 0,
        "generation": "",
        "original_generation": "",
        "search_status": "",
        "retry_count": 0,
        "was_rewritten": False,
        "web_searched": False,
        "execution_trace": [],
    }

    t0 = time.perf_counter()
    with st.spinner("Executing Agentic LangGraph CRAG state machine..."):
        final_output = crag_app.invoke(initial_state)
    crag_latency_ms = int((time.perf_counter() - t0) * 1000)

    was_rewritten = final_output.get("was_rewritten", False)
    web_searched = final_output.get("web_searched", False)
    status = final_output.get("search_status", "")
    raw_count = final_output.get("raw_doc_count", 0)
    kept_count = final_output.get("filtered_doc_count", 0)
    dropped_count = max(0, raw_count - kept_count)
    raw_chars = final_output.get("raw_context_chars", 0)
    kept_chars = final_output.get("kept_context_chars", 0)

    compression_pct = (
        round((1 - (kept_chars / raw_chars)) * 100) if raw_chars > 0 and kept_chars > 0 else (100 if raw_chars > 0 and kept_chars == 0 else 0)
    )

    source_types = {d.metadata.get('source_type','local') for d in final_output.get('documents',[])}
    if status == 'verified' and 'web' in source_types:
        source_used = 'Mixed Local + Web' if 'local' in source_types else 'Web Fallback'
    elif status == "verified":
        source_used = "Local ChromaDB"
    else:
        source_used = "None (Safe Refusal)"

    # --- TOP KPI METRICS ---
    st.markdown("### 📊 Agentic CRAG Telemetry")
    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Knowledge Source", source_used)
    m2.metric("Final Batch Kept / Removed", f"{kept_count} / {dropped_count}")
    m3.metric("Final Batch Characters Removed", f"{compression_pct}%")
    m4.metric("Guardrail Outcome", status.replace("_", " ").title())
    m5.metric("CRAG Latency", f"{crag_latency_ms} ms")
    st.caption(f"Query complexity: {final_output.get('query_complexity','unknown')} | "
               f"Node times: {final_output.get('stage_ms',{})}")

    # --- VISUAL STEP-BY-STEP EXECUTION TRACE ---
    with st.expander("🧭 Agentic Graph Execution Trace (Node-by-Node Path)", expanded=True):
        trace_steps = final_output.get("execution_trace", [])
        for step_num, step_desc in enumerate(trace_steps, start=1):
            st.markdown(f"**Step {step_num}:** {step_desc}")

    st.divider()

    # --- SIDE-BY-SIDE COMPARISON VS SINGLE VIEW ---
    final_generation = final_output.get("generation", "")
    docs_used = final_output.get("documents", [])

    if compare_mode and naive_result:
        st.markdown("### ⚖️ Architectural Comparison: Standard Linear RAG vs. Agentic CRAG")
        col_left, col_right = st.columns(2)

        with col_left:
            st.subheader("❌ Standard Linear RAG (Baseline)")
            st.caption(
                f"Single-pass blind retrieval | Used all {naive_result['doc_count']} raw chunks | "
                f"No grading or hallucination check | {naive_result['latency_ms']} ms"
            )
            st.warning(naive_result["answer"])
            with st.expander(f"📄 Unfiltered Chunks Passed to LLM ({naive_result['doc_count']})"):
                for i, doc in enumerate(naive_result["documents"], start=1):
                    src = doc.metadata.get("source", "Unknown")
                    st.markdown(f"**Raw Chunk {i} (`{src}`):**\n> {doc.page_content}")

        with col_right:
            st.subheader("✅ Agentic CRAG (Proposed Framework)")
            route_notes = []
            if was_rewritten:
                route_notes.append(f"Query Rewritten -> `{final_output.get('question')}`")
            if web_searched:
                route_notes.append("DuckDuckGo Web Fallback")
            if not route_notes:
                route_notes.append("Direct Local Pass")
            st.caption(f"{' | '.join(route_notes)} | {crag_latency_ms} ms")

            if status == "hallucinated":
                st.error("🛑 **Hallucination Intercepted:** Outbound verifier blocked ungrounded draft.")
                t_safe, t_raw = st.tabs(["✅ Safe Output Shown", "❌ Blocked Draft"])
                with t_safe:
                    st.write(final_generation)
                with t_raw:
                    st.write(final_output.get("original_generation", ""))
            elif status == "no_context":
                st.info(f"🛡️ **Safe Refusal Triggered:** {final_generation}")
            else:
                st.success(final_generation)

            with st.expander(f"📚 Verified Chunks Used ({len(docs_used)})"):
                if docs_used:
                    for i, doc in enumerate(docs_used, start=1):
                        src = doc.metadata.get("source", "Unknown")
                        st.markdown(f"**Verified Chunk {i} (`{src}`):**\n> {doc.page_content}")
                else:
                    st.info("0 chunks passed relevance verification; speculation prevented.")
    else:
        st.markdown("### 📝 Agentic CRAG Output")
        if status == "hallucinated":
            st.error("🛑 **Hallucination Intercepted**")
            t_safe, t_raw = st.tabs(["✅ Safe Fallback Output", "❌ Blocked Hallucinated Draft"])
            with t_safe:
                st.write(final_generation)
            with t_raw:
                st.write(final_output.get("original_generation", ""))
        elif status == "no_context":
            st.warning(final_generation)
        else:
            st.success(final_generation)

        with st.expander("📚 View Verified Sources Used"):
            if docs_used:
                for i, doc in enumerate(docs_used, start=1):
                    src = doc.metadata.get("source", "Unknown")
                    st.markdown(f"**Source {i} (`{src}`):**\n> {doc.page_content}")
            else:
                st.info("No relevant chunks remained after filtering.")

    # --- DOWNLOADABLE CASE-STUDY REPORT ---
    report_lines = [
        "# Agentic CRAG Evaluation Case Study",
        f"**Student:** Aditya Mishra (2025PAI7331) | **Supervisor:** Dr. Manoj Kumar (NSUT)",
        f"**Original Query:** {query_clean}",
    ]
    if was_rewritten:
        report_lines.append(f"**Optimized Query:** {final_output.get('question')}")
    report_lines.extend([
        f"**Knowledge Source:** {source_used}",
        f"**Chunks Kept / Pruned:** {kept_count} / {dropped_count} ({compression_pct}% final-batch characters removed)",
        f"**Guardrail Status:** {status}",
        f"**CRAG Latency:** {crag_latency_ms} ms",
        "\n## Execution Trace",
    ])
    for s in final_output.get("execution_trace", []):
        report_lines.append(f"- {s}")
    report_lines.append(f"\n## Agentic CRAG Final Answer\n{final_generation}")
    if naive_result:
        report_lines.append(f"\n## Standard Linear RAG Baseline Answer\n{naive_result['answer']}")

    st.download_button(
        label="📥 Export Case Study Report (.md)",
        data="\n\n".join(report_lines),
        file_name="CRAG_Demo_Case_Study.md",
        mime="text/markdown",
    )