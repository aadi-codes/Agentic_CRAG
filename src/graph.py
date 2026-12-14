import operator
import re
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
    grader_degraded: bool
    grader_escalated: bool
    retention_rescue: bool
    lightweight_verification: dict
    grader_error: str
    web_provider: str
    web_result_state: str
    web_hit_count: int
    web_error_count: int
    execution_trace: Annotated[List[str], operator.add]


def decide_to_generate(state: GraphState) -> str:
    """Evidence-driven path: no Qwen scope override may suppress public web.

    Public missing facts -> web. Project-specific missing facts -> optional local
    refinement, then web *only* for supplementary general context; generation
    is explicitly forbidden from citing web for project configuration.
    """
    status=state.get('search_status')
    scope=state.get('query_scope','public')
    if scope=='private' or status=='relevant':
        return 'generate'
    if (scope=='project' and state.get('retry_count',0)<MAX_RETRIES
            and state.get('refined_query','').casefold()!=state.get('question','').casefold()
            and state.get('refined_query')):
        return 'rewrite_query'
    if scope=='project':
        # External sources can provide clearly requested general background,
        # never replace missing project-specific configuration/evidence.
        q=(state.get('original_question') or state.get('question') or '').casefold()
        needs_background=bool(re.search(r'\b(in general|general background|best practices|compare|comparison|versus|vs\.?|industry standard)\b',q))
        return 'web_search' if needs_background and not state.get('web_searched') else 'generate'
    if not state.get('web_searched'):
        return 'web_search'
    return 'generate'


def decide_after_refinement(state: GraphState) -> str:
    if state.get('refinement_changed'):
        return 'retrieve'
    q=(state.get('original_question') or state.get('question') or '').casefold()
    wants_background=bool(re.search(r'\b(in general|general background|best practices|compare|comparison|versus|vs\.?|industry standard)\b',q))
    if (state.get('query_scope')=='public' or wants_background) and not state.get('web_searched'):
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