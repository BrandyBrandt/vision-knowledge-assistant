from __future__ import annotations

from typing import TypedDict

from qa_engine import (
    answer_local_grounded,
    answer_with_azure,
    build_context,
    build_source_notes,
    route_query,
    verify_grounded_answer,
    verify_route_alignment,
)


class WorkflowState(TypedDict, total=False):
    query: str
    mode: str
    top_k: int
    retriever: object
    hits: list
    notes: list
    context: str
    route: object
    answer: str
    grounded_ok: bool
    grounded_message: str
    route_ok: bool
    route_message: str


def _ensure_langgraph():
    try:
        from langgraph.graph import END, StateGraph
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError("LangGraph is not installed. Install dependencies to use the graph workflow.") from exc
    return StateGraph, END


def run_agent_graph(query: str, retriever, mode: str = "azure", top_k: int = 4) -> WorkflowState:
    StateGraph, END = _ensure_langgraph()

    def retrieve_node(state: WorkflowState) -> WorkflowState:
        hits = retriever.search(state["query"], top_k=state["top_k"])
        notes = build_source_notes(hits)
        context = build_context(notes)
        return {"hits": hits, "notes": notes, "context": context}

    def route_node(state: WorkflowState) -> WorkflowState:
        route = route_query(state["query"], state["notes"])
        return {"route": route}

    def answer_node(state: WorkflowState) -> WorkflowState:
        if state["mode"] == "local":
            answer = answer_local_grounded(state["query"], state["notes"])
        else:
            answer = answer_with_azure(state["query"], state["context"], state["route"])
        return {"answer": answer}

    def verify_node(state: WorkflowState) -> WorkflowState:
        grounded_ok, grounded_message = verify_grounded_answer(state["answer"], state["notes"])
        route_ok, route_message = verify_route_alignment(state["answer"], state["notes"], state["route"])
        return {
            "grounded_ok": grounded_ok,
            "grounded_message": grounded_message,
            "route_ok": route_ok,
            "route_message": route_message,
        }

    graph = StateGraph(WorkflowState)
    graph.add_node("retrieve", retrieve_node)
    graph.add_node("route", route_node)
    graph.add_node("answer", answer_node)
    graph.add_node("verify", verify_node)
    graph.set_entry_point("retrieve")
    graph.add_edge("retrieve", "route")
    graph.add_edge("route", "answer")
    graph.add_edge("answer", "verify")
    graph.add_edge("verify", END)
    app = graph.compile()
    return app.invoke(
        {
            "query": query,
            "mode": mode,
            "top_k": top_k,
            "retriever": retriever,
        }
    )
