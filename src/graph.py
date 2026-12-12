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
    query_complexity: str
    local_k: int
    retrieved_sources: List[str]
    refined_query: str
    refinement_changed: bool
    stage_ms: dict
    execution_trace: Annotated[List[str], operator.add]


def decide_to_generate(state: GraphState) -> str:
    status = state.get('search_status')
    scope = state.get('query_scope','uncertain')
    if status == 'relevant' or scope == 'private':
        return 'generate'
    # Public, straightforward factual questions: skip needless rewrite/regrade.
    if scope == 'public' and state.get('query_complexity') == 'simple':
        return 'web_search' if not state.get('web_searched') else 'generate'
    if state.get('retry_count',0) < MAX_RETRIES and state.get('query_complexity') in ('moderate','complex'):
        if state.get('refined_query','').casefold() != state.get('question','').casefold():
            return 'rewrite_query'
    if scope == 'public' and not state.get('web_searched'):
        return 'web_search'
    return 'generate'


def decide_after_refinement(state: GraphState) -> str:
    if state.get('refinement_changed'):
        return 'retrieve'
    if state.get('query_scope') == 'public' and not state.get('web_searched'):
        return 'web_search'
    return 'generate'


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

    workflow.add_conditional_edges('rewrite_query', decide_after_refinement,
        {'retrieve':'retrieve','web_search':'web_search','generate':'generate'})
    workflow.add_edge("web_search", "generate")
    workflow.add_edge("generate", "check_hallucination")
    workflow.add_edge("check_hallucination", END)

    return workflow.compile()


app = build_crag_graph()