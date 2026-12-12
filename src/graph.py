import operator
import sys
from pathlib import Path
from typing import Annotated, List, TypedDict

FILE = Path(__file__).resolve()
ROOT = FILE.parents[1]
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))

from langgraph.graph import StateGraph, END

from src.nodes import (
    MAX_RETRIES,
    retrieve_node,
    grade_documents_node,
    rewrite_query_node,
    web_search_node,
    generate_node,
    check_hallucination_node,
)


class GraphState(TypedDict):
    original_question: str
    question: str
    documents: List[object]
    raw_doc_count: int
    filtered_doc_count: int
    graded_raw_total: int
    graded_kept_total: int
    raw_context_chars: int
    kept_context_chars: int
    generation: str
    original_generation: str
    query_scope: str
    search_status: str
    retry_count: int
    was_rewritten: bool
    web_searched: bool
    execution_trace: Annotated[List[str], operator.add]


def decide_to_generate(state: GraphState) -> str:
    status = state.get("search_status")
    retry_count = state.get("retry_count", 0)
    web_searched = state.get("web_searched", False)

    if status == "relevant":
        return "generate"
    elif retry_count < MAX_RETRIES and state.get("query_scope") != "private":
        return "rewrite_query"
    elif not web_searched and state.get("query_scope") == "public":
        print("🌐 [ROUTER] Local retrieval failed after rewrite. Triggering Web Search Fallback...")
        return "web_search"
    else:
        print("⏹️ [ROUTER] Permitted retrieval exhausted. Generate supported partial answer or refuse.")
        return "generate"


def build_crag_graph():
    workflow = StateGraph(GraphState)

    workflow.add_node("retrieve", retrieve_node)
    workflow.add_node("grade_docs", grade_documents_node)
    workflow.add_node("rewrite_query", rewrite_query_node)
    workflow.add_node("web_search", web_search_node)
    workflow.add_node("generate", generate_node)
    workflow.add_node("check_hallucination", check_hallucination_node)

    workflow.set_entry_point("retrieve")

    workflow.add_edge("retrieve", "grade_docs")

    workflow.add_conditional_edges(
        "grade_docs",
        decide_to_generate,
        {
            "generate": "generate",
            "rewrite_query": "rewrite_query",
            "web_search": "web_search",
        },
    )

    workflow.add_edge("rewrite_query", "retrieve")
    workflow.add_edge("web_search", "grade_docs")
    workflow.add_edge("generate", "check_hallucination")
    workflow.add_edge("check_hallucination", END)

    return workflow.compile()


app = build_crag_graph()