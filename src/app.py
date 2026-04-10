from __future__ import annotations

from pathlib import Path

import streamlit as st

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


def build_context(query: str, top_k: int = 4, backend: str = "auto"):
    retriever, active_backend = build_retriever(CHUNKS_PATH, backend=backend)
    hits = retriever.search(query, top_k=top_k)
    notes = build_source_notes(hits)
    context = format_context(notes)
    return context, hits, notes, retriever, active_backend


def inject_styles() -> None:
    st.markdown(
        """
        <style>
        .stApp {
            background:
                radial-gradient(circle at top left, rgba(38, 140, 255, 0.14), transparent 28%),
                radial-gradient(circle at top right, rgba(16, 185, 129, 0.12), transparent 24%),
                linear-gradient(180deg, #0b1020 0%, #111827 100%);
        }
        .hero-card, .answer-card, .meta-card {
            border: 1px solid rgba(255,255,255,0.08);
            background: rgba(17, 24, 39, 0.72);
            backdrop-filter: blur(10px);
            border-radius: 22px;
            padding: 1.1rem 1.2rem;
            box-shadow: 0 18px 60px rgba(0,0,0,0.22);
        }
        .hero-title {
            font-size: 3.2rem;
            line-height: 1.02;
            font-weight: 800;
            letter-spacing: -0.04em;
            margin-bottom: 0.4rem;
        }
        .hero-copy {
            color: #d1d5db;
            font-size: 1.02rem;
            margin-bottom: 0;
        }
        .badge-row {
            display: flex;
            gap: 0.6rem;
            flex-wrap: wrap;
            margin-top: 0.8rem;
        }
        .badge {
            display: inline-block;
            padding: 0.3rem 0.7rem;
            border-radius: 999px;
            background: rgba(59, 130, 246, 0.14);
            border: 1px solid rgba(96, 165, 250, 0.28);
            color: #dbeafe;
            font-size: 0.86rem;
        }
        .badge-success {
            background: rgba(16, 185, 129, 0.14);
            border: 1px solid rgba(52, 211, 153, 0.3);
            color: #d1fae5;
        }
        .small-label {
            color: #93c5fd;
            text-transform: uppercase;
            letter-spacing: 0.08em;
            font-size: 0.78rem;
            margin-bottom: 0.35rem;
            display: block;
        }
        .source-intro {
            color: #cbd5e1;
            margin-bottom: 0.35rem;
        }
        .history-card {
            border: 1px solid rgba(255,255,255,0.06);
            background: rgba(15, 23, 42, 0.72);
            border-radius: 18px;
            padding: 0.9rem 1rem;
            margin-bottom: 0.9rem;
        }
        .history-q {
            color: #bfdbfe;
            font-weight: 600;
            margin-bottom: 0.35rem;
        }
        .history-meta {
            color: #94a3b8;
            font-size: 0.88rem;
            margin-top: 0.45rem;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def main() -> None:
    st.set_page_config(page_title="Ophthalmology Knowledge Assistant", layout="wide")
    inject_styles()
    if "history" not in st.session_state:
        st.session_state.history = []

    with st.sidebar:
        st.markdown("### Runtime")
        with st.expander("Developer options", expanded=False):
            engine = st.selectbox(
                "Workflow engine",
                ["classic", "langgraph"],
                help="Classic runs the direct retrieval-answer flow. LangGraph runs the same logic as an explicit local workflow.",
            )
            backend = st.selectbox(
                "Retrieval backend",
                ["auto", "local"],
                help="The local-only package keeps retrieval on the bundled local corpus.",
            )
            top_k = st.slider("Retrieved sources", min_value=3, max_value=8, value=4)
        if st.button("Clear history"):
            st.session_state.history = []
            st.rerun()

        st.markdown("### Suggested prompts")
        prompt_examples = [
            "How is wet AMD treated?",
            "How do doctors test for dry eye?",
            "What are side effects of glaucoma medicines?",
            "What types of glaucoma surgery are available?",
        ]
        for example in prompt_examples:
            st.caption(f"- {example}")

    st.markdown(
        """
        <div class="hero-card">
            <div class="hero-title">Ophthalmology Knowledge Assistant</div>
            <p class="hero-copy">
                A local public-source demo for grounded ophthalmology answers, source inspection,
                and transparent retrieval-backed reasoning.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    query = st.text_input("Ask a question", value="What are the main treatment options for glaucoma?")

    if st.button("Run query", type="primary"):
        context, hits, notes, retriever, active_backend = build_context(query, top_k=top_k, backend=backend)
        route = route_query(query, notes)

        left, right = st.columns([1.2, 1])
        with left:
            st.markdown('<div class="answer-card">', unsafe_allow_html=True)
            st.markdown('<span class="small-label">Answer Layer</span>', unsafe_allow_html=True)
            st.subheader("Answer")
            if engine == "langgraph":
                state = run_agent_graph(query, retriever=retriever, mode="local", top_k=top_k)
                route = state["route"]
                answer = state["answer"]
                ok = state["grounded_ok"]
                message = state["grounded_message"]
                route_ok = state["route_ok"]
                route_message = state["route_message"]
            else:
                answer = answer_local_grounded(query, notes)
                ok, message = verify_grounded_answer(answer, notes)
                route_ok, route_message = verify_route_alignment(answer, notes, route)
            st.write(answer)
            if ok:
                st.success(message)
            else:
                st.warning(message)
            if route_ok:
                st.info(route_message)
            else:
                st.warning(route_message)
            st.markdown(
                f"""
                <div class="badge-row">
                    <span class="badge">Route: {route.label}</span>
                    <span class="badge">Mode: local</span>
                    <span class="badge">Engine: {engine}</span>
                    <span class="badge">Retriever: {active_backend}</span>
                    <span class="badge">Sources: {len(hits)}</span>
                </div>
                """,
                unsafe_allow_html=True,
            )
            st.caption(route.rationale)
            st.markdown("</div>", unsafe_allow_html=True)

        with right:
            st.markdown('<div class="meta-card">', unsafe_allow_html=True)
            st.markdown('<span class="small-label">Evidence</span>', unsafe_allow_html=True)
            st.subheader("Retrieved Sources")
            st.markdown(
                f'<div class="source-intro">The router selected the <strong>{route.label}</strong> path. {route.source_policy}</div>',
                unsafe_allow_html=True,
            )
            for idx, hit in enumerate(hits, start=1):
                with st.expander(f"[{idx}] {hit.title} ({hit.score:.3f})", expanded=(idx == 1)):
                    st.write(f"**Publisher:** {hit.publisher}")
                    st.write(f"**Topic:** {hit.topic}")
                    st.write(f"**Section:** {hit.section}")
                    st.write(f"**URL:** {hit.source_url}")
                    st.write(hit.text)
            st.markdown("</div>", unsafe_allow_html=True)

        with st.expander("Technical context", expanded=False):
            st.code(context[:6000])

        if answer:
            st.session_state.history.insert(
                0,
                {
                    "query": query,
                    "answer": answer,
                    "mode": "local",
                    "engine": engine,
                    "route": route.label,
                    "grounded_ok": ok,
                    "route_ok": route_ok,
                    "sources": [hit.title for hit in hits[:3]],
                },
            )

    if st.session_state.history:
        st.markdown("### Recent Queries")
        for item in st.session_state.history[:5]:
            status = "grounded" if item["grounded_ok"] else "check needed"
            st.markdown(
                f"""
                <div class="history-card">
                    <div class="history-q">{item["query"]}</div>
                    <div>{item["answer"]}</div>
                    <div class="history-meta">
                        Mode: {item["mode"]} | Engine: {item["engine"]} | Route: {item["route"]} | Status: {status}<br/>
                        Top sources: {", ".join(item["sources"])}
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )


if __name__ == "__main__":
    main()
