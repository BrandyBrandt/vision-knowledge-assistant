from __future__ import annotations

import json
import sys
from pathlib import Path

from dotenv import load_dotenv


ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

load_dotenv(ROOT / ".env")

from retrieval import ChunkRetriever
from qa_engine import (
    answer_local_grounded,
    answer_with_azure,
    build_context,
    build_source_notes,
    route_query,
    verify_grounded_answer,
    verify_route_alignment,
)
from agent_graph import run_agent_graph
from retriever_factory import build_retriever


CHUNKS_PATH = ROOT / "data" / "processed" / "chunks.jsonl"
EVAL_PATH = ROOT / "data" / "evaluation_set.json"


def main() -> int:
    mode = sys.argv[1] if len(sys.argv) > 1 else "local"
    engine = sys.argv[2] if len(sys.argv) > 2 else "classic"
    backend = sys.argv[3] if len(sys.argv) > 3 else "auto"
    if mode not in {"local", "azure"}:
        print("Usage: python .\\scripts\\evaluate_answers.py [local|azure] [classic|langgraph] [auto|local|azure-search|auto-search]")
        return 1
    if engine not in {"classic", "langgraph"}:
        print("Engine must be one of: classic, langgraph")
        return 1

    retriever, active_backend = build_retriever(CHUNKS_PATH, backend=backend)
    cases = json.loads(EVAL_PATH.read_text(encoding="utf-8"))
    results: list[dict] = []

    for case in cases:
        hits = retriever.search(case["query"], top_k=4)
        notes = build_source_notes(hits)
        context = build_context(notes)
        if engine == "langgraph":
            state = run_agent_graph(case["query"], retriever=retriever, mode=mode, top_k=4)
            route = state["route"]
            answer = state["answer"]
            grounded_ok = state["grounded_ok"]
            grounded_message = state["grounded_message"]
            route_ok = state["route_ok"]
            route_message = state["route_message"]
        else:
            route = route_query(case["query"], notes)
            if mode == "azure":
                answer = answer_with_azure(case["query"], context, route)
            else:
                answer = answer_local_grounded(case["query"], notes)
            grounded_ok, grounded_message = verify_grounded_answer(answer, notes)
            route_ok, route_message = verify_route_alignment(answer, notes, route)

        cited_topics = sorted({note.topic for note in notes})
        cited_publishers = sorted({note.publisher for note in notes})
        answer_lower = answer.lower()
        term_hits = [term for term in case["expected_terms"] if term.lower() in answer_lower]
        topic_ok = any(topic in cited_topics for topic in case["expected_topics"])
        publisher_ok = any(publisher in cited_publishers for publisher in case["expected_publishers"])
        term_score = len(term_hits) / max(len(case["expected_terms"]), 1)

        results.append(
            {
                "id": case["id"],
                "mode": mode,
                "engine": engine,
                "backend": active_backend,
                "route": route.label,
                "grounded_ok": grounded_ok,
                "route_ok": route_ok,
                "topic_ok": topic_ok,
                "publisher_ok": publisher_ok,
                "term_score": round(term_score, 2),
                "grounded_message": grounded_message,
                "route_message": route_message,
                "top_titles": [note.title for note in notes[:3]],
            }
        )

    summary = {
        "mode": mode,
        "engine": engine,
        "backend": active_backend,
        "cases": len(results),
        "grounded_pass_rate": round(sum(1 for item in results if item["grounded_ok"]) / len(results), 2),
        "route_pass_rate": round(sum(1 for item in results if item["route_ok"]) / len(results), 2),
        "topic_pass_rate": round(sum(1 for item in results if item["topic_ok"]) / len(results), 2),
        "publisher_pass_rate": round(sum(1 for item in results if item["publisher_ok"]) / len(results), 2),
        "average_term_score": round(sum(item["term_score"] for item in results) / len(results), 2),
    }

    output = {"summary": summary, "results": results}
    output_path = ROOT / "data" / f"evaluation_results_{mode}_{engine}_{active_backend}.json"
    output_path.write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(output, ensure_ascii=False, indent=2))
    print(f"\nSaved evaluation report to {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
