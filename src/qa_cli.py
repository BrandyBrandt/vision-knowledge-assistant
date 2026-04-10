from __future__ import annotations

import argparse
from pathlib import Path

from agent_graph import run_agent_graph
from qa_engine import (
    answer_local_grounded,
    build_context as format_context,
    build_source_notes,
    route_query,
    verify_grounded_answer,
    verify_route_alignment,
)
from retriever_factory import build_retriever


ROOT = Path(__file__).resolve().parents[1]
CHUNKS_PATH = ROOT / "data" / "processed" / "chunks.jsonl"


def prepare_query_payload(query: str, top_k: int = 4, backend: str = "auto") -> tuple[str, list, list, str]:
    retriever, active_backend = build_retriever(CHUNKS_PATH, backend=backend)
    hits = retriever.search(query, top_k=top_k)
    notes = build_source_notes(hits)
    context = format_context(notes)
    return context, hits, notes, active_backend


def run_local(query: str, backend: str = "auto", engine: str = "classic") -> int:
    context, hits, notes, active_backend = prepare_query_payload(query, backend=backend)
    route = route_query(query, notes)
    print("Top retrieved chunks:\n")
    for hit in hits:
        print(f"- score={hit.score:.3f} | topic={hit.topic} | section={hit.section} | title={hit.title}")
    print(f"\nRetriever backend: {active_backend}")
    if engine == "langgraph":
        state = run_agent_graph(query, retriever=build_retriever(CHUNKS_PATH, backend=backend)[0], mode="local", top_k=4)
        route = state["route"]
        answer = state["answer"]
        ok = state["grounded_ok"]
        message = state["grounded_message"]
        route_ok = state["route_ok"]
        route_message = state["route_message"]
    else:
        print(f"\nRoute: {route.label} | {route.rationale}")
        answer = answer_local_grounded(query, notes)
        ok, message = verify_grounded_answer(answer, notes)
        route_ok, route_message = verify_route_alignment(answer, notes, route)
    print("\nGrounded answer:\n")
    print(answer)
    print(f"\nVerification: {message}")
    print(f"Route verification: {route_message}")
    print("\nContext for answer drafting:\n")
    print(context[:4000])
    return 0 if ok and route_ok else 1


def main() -> int:
    parser = argparse.ArgumentParser(description="Query the ophthalmology corpus in local mode.")
    parser.add_argument("query", help="Question to ask the corpus")
    parser.add_argument("--backend", choices=["auto", "local"], default="auto")
    parser.add_argument("--engine", choices=["classic", "langgraph"], default="classic")
    args = parser.parse_args()
    return run_local(args.query, backend=args.backend, engine=args.engine)


if __name__ == "__main__":
    raise SystemExit(main())
