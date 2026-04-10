from __future__ import annotations

import os
import re
from dataclasses import dataclass


@dataclass
class SourceNote:
    index: int
    title: str
    publisher: str
    topic: str
    section: str
    url: str
    score: float
    text: str


@dataclass
class QueryRoute:
    label: str
    rationale: str
    source_policy: str
    answer_style: str
    focus_terms: list[str]


def build_source_notes(hits) -> list[SourceNote]:
    return [
        SourceNote(
            index=idx,
            title=hit.title,
            publisher=hit.publisher,
            topic=hit.topic,
            section=hit.section,
            url=hit.source_url,
            score=hit.score,
            text=hit.text,
        )
        for idx, hit in enumerate(hits, start=1)
    ]


def build_context(notes: list[SourceNote]) -> str:
    return "\n\n".join(
        f"[{note.index}] {note.title}\n"
        f"Publisher: {note.publisher}\n"
        f"Topic: {note.topic}\n"
        f"Section: {note.section}\n"
        f"URL: {note.url}\n"
        f"{note.text}"
        for note in notes
    )


def route_query(query: str, notes: list[SourceNote]) -> QueryRoute:
    query_tokens = _normalize_query_tokens(query)
    note_topics = {note.topic for note in notes}

    if query_tokens & {"device", "recall", "recalls", "classification", "classifications", "fda", "safety"}:
        return QueryRoute(
            label="device-safety",
            rationale="The question uses regulatory or device-safety language.",
            source_policy="Prefer openFDA and device-oriented sources.",
            answer_style="Answer like a safety or regulatory assistant and stay precise.",
            focus_terms=["device", "recall", "safety"],
        )
    if query_tokens & {"trial", "trials", "study", "studies", "nct", "sponsor", "enrollment"}:
        return QueryRoute(
            label="clinical-trial",
            rationale="The question appears to be about study design, sponsor, or trial status.",
            source_policy="Prefer ClinicalTrials.gov evidence and avoid broad patient education summaries unless needed.",
            answer_style="Answer like a clinical study summary with exact status and design wording.",
            focus_terms=["trial", "study", "status"],
        )
    if (query_tokens & {"side", "effect", "effects", "adverse"}) and (query_tokens & {"medicine", "medicines", "drug", "drugs", "drop", "drops"}):
        return QueryRoute(
            label="knowledge-medicine-safety",
            rationale="The question is specifically about medicine side effects and should stay focused on medication-related safety information.",
            source_policy="Prefer medicine-specific knowledge pages and avoid switching to surgery or laser side effects unless the question explicitly asks about them.",
            answer_style="Answer clearly as a medication safety summary, list the main side effects, and avoid unrelated treatment categories.",
            focus_terms=["medicine", "side effects", "eye drops", "adverse effects"],
        )
    if (query_tokens & {"surgery", "surgeries", "surgical", "implant", "laser"}) and (query_tokens & {"glaucoma", "cataract", "amd", "dry", "eye"}):
        return QueryRoute(
            label="knowledge-procedure",
            rationale="The question is focused on procedures or interventions rather than general disease overview.",
            source_policy="Prefer surgery or laser treatment pages and keep the answer focused on procedures.",
            answer_style="Answer like a concise procedural summary with the main procedure types and when they are used.",
            focus_terms=["surgery", "laser", "procedure", "implant"],
        )
    if query_tokens & {"test", "tests", "testing", "exam", "diagnosis", "diagnose", "screening", "screen"}:
        return QueryRoute(
            label="knowledge-diagnosis",
            rationale="The question is diagnostic and should stay focused on exams or testing steps.",
            source_policy="Prefer diagnostic sections and testing pages over treatment or general overview content.",
            answer_style="Answer like a diagnostic explainer and prioritize named tests or examination steps.",
            focus_terms=["test", "exam", "diagnosis", "screening"],
        )
    if note_topics & {"device-events", "device-recalls", "device-classification"}:
        return QueryRoute(
            label="device-safety",
            rationale="The highest-ranked evidence is device-oriented.",
            source_policy="Prefer openFDA and device-oriented sources.",
            answer_style="Answer like a safety or regulatory assistant and stay precise.",
            focus_terms=["device", "recall", "safety"],
        )
    return QueryRoute(
        label="knowledge",
        rationale="The question is best answered from educational ophthalmology knowledge sources.",
        source_policy="Prefer National Eye Institute style knowledge pages and grounded explanations.",
        answer_style="Answer clearly and clinically, but in plain language.",
        focus_terms=[],
    )


def _normalize_query_tokens(query: str) -> set[str]:
    tokens = set(re.findall(r"[a-z0-9]+", query.lower()))
    expanded = set(tokens)
    for token in list(tokens):
        if token.endswith("ies") and len(token) > 4:
            expanded.add(token[:-3] + "y")
        if token.endswith("es") and len(token) > 4:
            expanded.add(token[:-2])
        if token.endswith("s") and len(token) > 3:
            expanded.add(token[:-1])
        if token.endswith("ed") and len(token) > 4:
            expanded.add(token[:-2])
        if token.endswith("ing") and len(token) > 5:
            expanded.add(token[:-3])
    return expanded


def _split_sentences(text: str) -> list[str]:
    pieces: list[str] = []
    for block in re.split(r"\n+", text):
        block = block.strip()
        if not block:
            continue
        pieces.extend(sentence.strip() for sentence in re.split(r"(?<=[.!?])\s+", block) if sentence.strip())
    return pieces


def _sentence_score(sentence: str, query_tokens: set[str], note: SourceNote) -> float:
    sentence_tokens = set(re.findall(r"[a-z0-9]+", sentence.lower()))
    overlap = len(query_tokens & sentence_tokens)
    score = float(overlap)
    if overlap == 0:
        score -= 0.8
    if note.section in {"treatment", "symptoms", "risk", "diagnosis", "overview"}:
        score += 1.0
    if any(token in sentence.lower() for token in ("treatment", "symptom", "risk", "test", "surgery", "laser", "medicine", "side effect")):
        score += 0.6
    if {"side", "effect"} & query_tokens and "side effect" in sentence.lower():
        score += 1.0
    if {"medicine", "medicines", "drug", "drugs"} & query_tokens and any(token in sentence.lower() for token in ("medicine", "medicines", "eye drops", "drug", "drugs")):
        score += 0.7
    score += min(note.score, 3.0) * 0.2
    return score


def _infer_preferred_sections(query_tokens: set[str]) -> set[str]:
    if query_tokens & {"side", "effect", "effects", "adverse"}:
        return {"general", "risk", "overview"}
    if query_tokens & {"treatment", "treat", "treated", "therapy", "surgery", "laser", "medicine", "medicines"}:
        return {"treatment"}
    if query_tokens & {"symptom", "symptoms", "sign", "signs"}:
        return {"symptoms"}
    if query_tokens & {"risk", "risks", "cause", "causes", "prevention", "prevent"}:
        return {"risk"}
    if query_tokens & {"test", "tests", "testing", "exam", "diagnosis", "diagnose", "screening", "screen"}:
        return {"diagnosis"}
    return set()


def _score_note(note: SourceNote, query_tokens: set[str], preferred_sections: set[str]) -> float:
    score = note.score
    title_tokens = _normalize_query_tokens(note.title)
    score += 0.3 * len(query_tokens & title_tokens)
    if preferred_sections and note.section in preferred_sections:
        score += 0.8
    if preferred_sections and note.section not in preferred_sections:
        score -= 0.35
    note_tokens = _normalize_query_tokens(f"{note.title} {note.text[:300]}")
    if {"side", "effect", "effects", "adverse"} & query_tokens and {"side", "effect", "effects", "adverse"} & note_tokens:
        score += 0.9
    if {"medicine", "medicines", "drug", "drugs"} & query_tokens and {"medicine", "medicines", "drug", "drugs", "drops"} & note_tokens:
        score += 0.8
    if note.section in {"treatment", "symptoms", "risk", "diagnosis"}:
        score += 0.2
    return score


def _sentence_allowed(sentence: str, query_tokens: set[str]) -> bool:
    lowered = sentence.lower()
    if len(sentence) < 35:
        return False
    if sentence.endswith("?"):
        return False
    if lowered.endswith(":"):
        return False
    if "last updated" in lowered:
        return False
    if "featured resource" in lowered:
        return False
    if lowered.startswith(("what is ", "what are ", "how will ", "do i need ", "am i at risk ")):
        return False
    if lowered.startswith("the good news is"):
        return False
    if "wet" in query_tokens and "amd" in query_tokens and "wet" not in lowered and "early amd" in lowered:
        return False
    if "wet" in query_tokens and "amd" in query_tokens and "wet" not in lowered and "late dry amd" in lowered:
        return False
    return True


def answer_local_grounded(query: str, notes: list[SourceNote], max_sentences: int = 4) -> str:
    if not notes:
        return "I could not find relevant sources for this question."

    query_tokens = _normalize_query_tokens(query)
    preferred_sections = _infer_preferred_sections(query_tokens)
    ranked_notes = sorted(
        notes,
        key=lambda note: _score_note(note, query_tokens, preferred_sections),
        reverse=True,
    )
    candidates: list[tuple[float, int, str]] = []
    seen_sentences: set[str] = set()

    for note in ranked_notes[: min(len(ranked_notes), 4)]:
        for sentence in _split_sentences(note.text):
            normalized = sentence.lower()
            if not _sentence_allowed(sentence, query_tokens):
                continue
            if normalized in seen_sentences:
                continue
            seen_sentences.add(normalized)
            score = _sentence_score(sentence, query_tokens, note)
            if preferred_sections and note.section in preferred_sections:
                score += 0.8
            if preferred_sections and note.section not in preferred_sections:
                score -= 0.5
            if query_tokens & {"wet", "dry"} and query_tokens.isdisjoint(set(re.findall(r"[a-z0-9]+", normalized))):
                score -= 0.5
            if score > 0:
                candidates.append((score, note.index, sentence))

    candidates.sort(key=lambda item: item[0], reverse=True)

    selected: list[str] = []
    used_sources: set[int] = set()
    for _, source_index, sentence in candidates:
        note = next((note for note in ranked_notes if note.index == source_index), None)
        if preferred_sections and note and note.section not in preferred_sections and len(selected) >= 3:
            continue
        if used_sources and source_index in used_sources and len(selected) >= max_sentences - 1:
            continue
        selected.append(f"{sentence} [{source_index}]")
        used_sources.add(source_index)
        if len(selected) >= max_sentences:
            break

    if not selected:
        lead = ranked_notes[0]
        selected.append(f"{lead.text[:320].strip()}... [{lead.index}]")
        used_sources.add(lead.index)

    source_line = ", ".join(f"[{note.index}] {note.title}" for note in notes if note.index in used_sources)
    return (
        "Grounded answer:\n\n"
        + " ".join(selected)
        + "\n\nSources used: "
        + source_line
    )


def verify_grounded_answer(answer: str, notes: list[SourceNote]) -> tuple[bool, str]:
    if not notes:
        return False, "No retrieved sources were available."

    cited = {int(match) for match in re.findall(r"\[(\d+)\]", answer)}
    valid = {note.index for note in notes}
    if not cited:
        return False, "The answer does not cite any sources."
    if not cited <= valid:
        return False, "The answer references source numbers that are not in the retrieved context."

    answer_without_citations = re.sub(r"\[\d+\]", "", answer)
    if len(answer_without_citations.strip()) < 40:
        return False, "The answer is too short to be useful."

    return True, f"Groundedness check passed with citations: {sorted(cited)}"


def verify_route_alignment(answer: str, notes: list[SourceNote], route: QueryRoute) -> tuple[bool, str]:
    cited = {int(match) for match in re.findall(r"\[(\d+)\]", answer)}
    cited_notes = [note for note in notes if note.index in cited]
    if not cited_notes:
        return False, "Route check could not verify cited source types."

    if route.label == "device-safety":
        if any(note.topic in {"device-events", "device-recalls", "device-classification"} for note in cited_notes):
            return True, "Route check passed for device-safety evidence."
        return False, "The answer route expected device-safety evidence, but cited sources were not device-oriented."

    if route.label == "clinical-trial":
        if any(note.publisher == "ClinicalTrials.gov" for note in cited_notes):
            return True, "Route check passed for clinical-trial evidence."
        return False, "The answer route expected trial evidence, but cited sources were not trial-oriented."

    if route.label == "knowledge-medicine-safety":
        medicine_like = [
            note for note in cited_notes
            if any(term in (note.title + " " + note.text[:400]).lower() for term in ["medicine", "medicines", "eye drops", "drug", "drugs", "side effect"])
        ]
        if medicine_like:
            return True, "Route check passed for medicine-side-effect evidence."
        return False, "The answer route expected medicine-specific safety evidence, but cited sources were too general."

    if any(note.publisher == "National Eye Institute" for note in cited_notes):
        return True, "Route check passed for knowledge-source evidence."
    return False, "The answer route expected educational knowledge sources, but cited sources did not match."


def answer_with_azure(query: str, context: str, route: QueryRoute) -> str:
    try:
        from langchain_core.prompts import ChatPromptTemplate
        from langchain_openai import AzureChatOpenAI
    except ImportError as exc:
        raise RuntimeError("LangChain dependencies are not installed yet.") from exc

    deployment = os.environ.get("AZURE_OPENAI_CHAT_DEPLOYMENT")
    endpoint = os.environ.get("AZURE_OPENAI_ENDPOINT")
    api_key = os.environ.get("AZURE_OPENAI_API_KEY")
    api_version = os.environ.get("AZURE_OPENAI_API_VERSION", "2024-10-21")

    missing = [
        name
        for name, value in [
            ("AZURE_OPENAI_CHAT_DEPLOYMENT", deployment),
            ("AZURE_OPENAI_ENDPOINT", endpoint),
            ("AZURE_OPENAI_API_KEY", api_key),
        ]
        if not value
    ]
    if missing:
        raise RuntimeError(f"Missing environment variables: {', '.join(missing)}")

    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "You are an ophthalmology knowledge assistant. Answer only from the provided context. "
                "Do not use outside knowledge. If the context is insufficient, say so clearly. "
                "Cite source numbers in square brackets like [1] or [2]. "
                "Prefer concise synthesis over copying full sentences. "
                "Current route: {route_label}. "
                "Source policy: {source_policy}. "
                "Answer style: {answer_style}. "
                "Focus terms: {focus_terms}. "
                "If the route is medicine safety, do not mention surgery or laser side effects unless the user explicitly asks for them.",
            ),
            (
                "human",
                "Question: {question}\n\nContext:\n{context}\n\n"
                "Return a grounded answer with citations and no unsupported claims. "
                "Use only the evidence most relevant to the question focus.",
            ),
        ]
    )
    llm = AzureChatOpenAI(
        azure_deployment=deployment,
        azure_endpoint=endpoint,
        api_key=api_key,
        api_version=api_version,
        temperature=0,
    )
    chain = prompt | llm
    result = chain.invoke(
        {
            "question": query,
            "context": context,
            "route_label": route.label,
            "source_policy": route.source_policy,
            "answer_style": route.answer_style,
            "focus_terms": ", ".join(route.focus_terms) if route.focus_terms else "none",
        }
    )
    return result.content
