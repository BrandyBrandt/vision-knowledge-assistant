from __future__ import annotations

import os
import json
import re
import hashlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np
os.environ.setdefault("TRANSFORMERS_NO_TF", "1")
os.environ.setdefault("USE_TF", "0")
import torch
from transformers import AutoModel, AutoTokenizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import normalize


@dataclass
class RetrievalHit:
    score: float
    chunk_id: str
    title: str
    text: str
    section: str
    topic: str
    publisher: str
    source_url: str


class ChunkRetriever:
    EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
    TREATMENT_TERMS = {"treatment", "treatments", "treat", "treated", "therapy", "therapies", "medicine", "medicines", "surgery", "laser", "drops"}
    SYMPTOM_TERMS = {"symptom", "symptoms", "sign", "signs"}
    RISK_TERMS = {"risk", "risks", "cause", "causes", "prevent", "prevention"}
    SURGERY_TERMS = {"surgery", "surgeries", "surgical", "operation", "operative", "implant", "implants", "trabeculectomy", "stent", "shunt"}
    LASER_TERMS = {"laser", "trabeculoplasty", "iridotomy", "capsulotomy", "photocoagulation"}
    MEDICINE_TERMS = {"medicine", "medicines", "drug", "drugs", "drop", "drops", "prescription", "medication", "medications"}
    SIDE_EFFECT_TERMS = {"side", "effect", "effects", "adverse", "complication", "complications", "safety"}
    DIAGNOSIS_TERMS = {"diagnosis", "diagnose", "test", "tests", "testing", "exam", "exams", "screening", "screen", "detect", "detection"}
    TOPIC_ALIASES = {
        "glaucoma": {"glaucoma", "ocular", "hypertension"},
        "cataract": {"cataract", "cataracts"},
        "amd": {"amd", "macular", "degeneration"},
        "dry-eye": {"dry", "eye", "tears"},
        "diabetic-retinopathy": {"diabetic", "retinopathy", "dme"},
    }

    def __init__(self, chunks_path: str | Path) -> None:
        path = Path(chunks_path)
        self.root = path.resolve().parents[1]
        self.cache_dir = self.root / "processed"
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.chunks = [
            json.loads(line)
            for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        self.vectorizer = TfidfVectorizer(
            stop_words="english",
            ngram_range=(1, 2),
            sublinear_tf=True,
        )
        self.index_texts = [self._build_index_text(chunk) for chunk in self.chunks]
        self.matrix = self.vectorizer.fit_transform(self.index_texts)
        n_components = max(2, min(128, self.matrix.shape[0] - 1, self.matrix.shape[1] - 1))
        self.svd = TruncatedSVD(n_components=n_components, random_state=42)
        self.semantic_matrix = normalize(self.svd.fit_transform(self.matrix))
        self.device = "cpu"
        self.tokenizer = AutoTokenizer.from_pretrained(self.EMBEDDING_MODEL, local_files_only=True)
        self.embedding_model = AutoModel.from_pretrained(self.EMBEDDING_MODEL, local_files_only=True)
        self.embedding_model.eval()
        self.dense_matrix = self._load_or_build_dense_matrix()

    @staticmethod
    def _normalize_tokens(text: str) -> set[str]:
        raw_tokens = re.findall(r"[a-z0-9]+", text.lower())
        normalized: set[str] = set()
        for token in raw_tokens:
            normalized.add(token)
            if token.endswith("ies") and len(token) > 4:
                normalized.add(token[:-3] + "y")
            if token.endswith("es") and len(token) > 4:
                normalized.add(token[:-2])
            if token.endswith("s") and len(token) > 3:
                normalized.add(token[:-1])
            if token.endswith("ed") and len(token) > 4:
                normalized.add(token[:-2])
            if token.endswith("ing") and len(token) > 5:
                normalized.add(token[:-3])
        return normalized

    def _build_index_text(self, chunk: dict) -> str:
        title = chunk["title"]
        topic = chunk["topic"].replace("-", " ")
        kind = chunk["document_kind"].replace("_", " ")
        section = chunk.get("section", "general").replace("_", " ")
        heading = chunk.get("section_heading") or ""
        text = chunk["text"]
        # Repeat informative metadata to make it count more strongly in sparse retrieval.
        return f"{title}\n{title}\n{topic}\n{kind}\n{section}\n{heading}\n{text}"

    def search(self, query: str, top_k: int = 5) -> list[RetrievalHit]:
        query_matrix = self.vectorizer.transform([query])
        lexical_scores = cosine_similarity(query_matrix, self.matrix).ravel()
        semantic_query = normalize(self.svd.transform(query_matrix))
        semantic_scores = cosine_similarity(semantic_query, self.semantic_matrix).ravel()
        dense_query = self._encode_texts([query], batch_size=1)
        dense_scores = cosine_similarity(dense_query, self.dense_matrix).ravel()
        query_tokens = self._normalize_tokens(query)
        device_intent = any(
            word in query_tokens
            for word in {"device", "devices", "recall", "recalls", "classification", "classifications", "fda", "safety"}
        )
        disease_intent = any(
            word in query_tokens
            for word in {
                "glaucoma",
                "cataract",
                "cataracts",
                "amd",
                "macular",
                "degeneration",
                "dry",
                "eye",
                "retinopathy",
                "treatment",
                "treatments",
                "symptoms",
                "causes",
                "risks",
            }
        )
        treatment_intent = any(word in query_tokens for word in self.TREATMENT_TERMS)
        symptom_intent = any(word in query_tokens for word in self.SYMPTOM_TERMS)
        risk_intent = any(word in query_tokens for word in self.RISK_TERMS)
        surgery_intent = any(word in query_tokens for word in self.SURGERY_TERMS)
        laser_intent = any(word in query_tokens for word in self.LASER_TERMS)
        medicine_intent = any(word in query_tokens for word in self.MEDICINE_TERMS)
        side_effect_intent = any(word in query_tokens for word in self.SIDE_EFFECT_TERMS)
        diagnosis_intent = any(word in query_tokens for word in self.DIAGNOSIS_TERMS)
        focused_topics = {
            topic
            for topic, aliases in self.TOPIC_ALIASES.items()
            if query_tokens & aliases
        }

        lexical_norm = self._minmax(lexical_scores)
        semantic_norm = self._minmax(semantic_scores)
        dense_norm = self._minmax(dense_scores)
        boosted_scores = 0.40 * lexical_norm + 0.20 * semantic_norm + 0.40 * dense_norm
        for idx, chunk in enumerate(self.chunks):
            title_tokens = self._normalize_tokens(chunk["title"])
            topic_tokens = self._normalize_tokens(chunk["topic"])
            text_tokens = self._normalize_tokens(chunk["text"][:800])
            heading_tokens = self._normalize_tokens(chunk.get("section_heading") or "")
            kind = chunk["document_kind"]
            chunk_topic = chunk["topic"]
            section = chunk.get("section", "general")
            publisher = chunk["publisher"]

            title_overlap = len(query_tokens & title_tokens)
            topic_overlap = len(query_tokens & topic_tokens)
            text_overlap = len(query_tokens & text_tokens)

            boosted_scores[idx] += 0.08 * title_overlap
            boosted_scores[idx] += 0.05 * topic_overlap
            boosted_scores[idx] += 0.015 * text_overlap

            if treatment_intent:
                boosted_scores[idx] += 0.05 * len(self.TREATMENT_TERMS & text_tokens)
                if section == "treatment":
                    boosted_scores[idx] += 0.26
                if any(phrase in chunk["text"].lower() for phrase in ["what's the treatment", "treatment for", "surgery is the only way", "home treatment", "laser treatment"]):
                    boosted_scores[idx] += 0.12

            if surgery_intent:
                boosted_scores[idx] += 0.06 * len(self.SURGERY_TERMS & text_tokens)
                if any(term in title_tokens for term in self.SURGERY_TERMS):
                    boosted_scores[idx] += 0.16
                if any(term in heading_tokens for term in self.SURGERY_TERMS):
                    boosted_scores[idx] += 0.12
                if any(phrase in chunk["text"].lower() for phrase in ["glaucoma surgery", "cataract surgery", "types of surgery", "surgical treatment"]):
                    boosted_scores[idx] += 0.16
                if not (self.SURGERY_TERMS & (title_tokens | heading_tokens)) and section not in {"treatment"}:
                    boosted_scores[idx] -= 0.10

            if laser_intent:
                boosted_scores[idx] += 0.06 * len(self.LASER_TERMS & text_tokens)
                if any(term in title_tokens for term in self.LASER_TERMS):
                    boosted_scores[idx] += 0.16
                if any(term in heading_tokens for term in self.LASER_TERMS):
                    boosted_scores[idx] += 0.12
                if "laser treatment" in chunk["text"].lower():
                    boosted_scores[idx] += 0.16
                if not (self.LASER_TERMS & (title_tokens | heading_tokens)) and section not in {"treatment"}:
                    boosted_scores[idx] -= 0.10

            if medicine_intent:
                boosted_scores[idx] += 0.06 * len(self.MEDICINE_TERMS & text_tokens)
                if any(term in title_tokens for term in self.MEDICINE_TERMS):
                    boosted_scores[idx] += 0.16
                if any(term in heading_tokens for term in self.MEDICINE_TERMS):
                    boosted_scores[idx] += 0.12
                if not (self.MEDICINE_TERMS & (title_tokens | heading_tokens)) and section not in {"treatment"}:
                    boosted_scores[idx] -= 0.10
                if side_effect_intent and not (self.MEDICINE_TERMS & (title_tokens | heading_tokens | text_tokens)):
                    boosted_scores[idx] -= 0.16

            if side_effect_intent:
                boosted_scores[idx] += 0.06 * len(self.SIDE_EFFECT_TERMS & text_tokens)
                if any(term in title_tokens for term in self.SIDE_EFFECT_TERMS):
                    boosted_scores[idx] += 0.16
                if any(term in heading_tokens for term in self.SIDE_EFFECT_TERMS):
                    boosted_scores[idx] += 0.12
                if any(phrase in chunk["text"].lower() for phrase in ["side effects", "adverse effects", "possible side effects", "risks and side effects"]):
                    boosted_scores[idx] += 0.16
                if not (self.SIDE_EFFECT_TERMS & (title_tokens | heading_tokens | text_tokens)):
                    boosted_scores[idx] -= 0.08

            if diagnosis_intent:
                boosted_scores[idx] += 0.06 * len(self.DIAGNOSIS_TERMS & text_tokens)
                if section == "diagnosis":
                    boosted_scores[idx] += 0.26
                if any(term in title_tokens for term in self.DIAGNOSIS_TERMS):
                    boosted_scores[idx] += 0.16
                if any(term in heading_tokens for term in self.DIAGNOSIS_TERMS):
                    boosted_scores[idx] += 0.12
                if any(phrase in chunk["text"].lower() for phrase in ["how doctors test", "tests for", "eye exam", "diagnose"]):
                    boosted_scores[idx] += 0.14
                if not (self.DIAGNOSIS_TERMS & (title_tokens | heading_tokens)) and section != "diagnosis":
                    boosted_scores[idx] -= 0.12

            if symptom_intent:
                boosted_scores[idx] += 0.05 * len(self.SYMPTOM_TERMS & text_tokens)
                if section == "symptoms":
                    boosted_scores[idx] += 0.26
                if any(phrase in chunk["text"].lower() for phrase in ["what are the symptoms", "early symptoms", "later symptoms", "symptoms:"]):
                    boosted_scores[idx] += 0.10

            if risk_intent:
                boosted_scores[idx] += 0.05 * len(self.RISK_TERMS & text_tokens)
                if section == "risk":
                    boosted_scores[idx] += 0.26
                if any(phrase in chunk["text"].lower() for phrase in ["at risk", "higher risk", "what causes", "prevent"]):
                    boosted_scores[idx] += 0.10

            if surgery_intent and section not in {"treatment", "overview", "general"}:
                boosted_scores[idx] -= 0.04
            if laser_intent and section not in {"treatment", "overview", "general"}:
                boosted_scores[idx] -= 0.04
            if medicine_intent and section not in {"treatment", "overview", "general"}:
                boosted_scores[idx] -= 0.04
            if side_effect_intent and section not in {"risk", "treatment", "overview", "general"}:
                boosted_scores[idx] -= 0.04
            if diagnosis_intent and section not in {"diagnosis", "overview", "general"}:
                boosted_scores[idx] -= 0.06
            if treatment_intent and section not in {"treatment", "overview"}:
                boosted_scores[idx] -= 0.06
            if symptom_intent and section not in {"symptoms", "overview"}:
                boosted_scores[idx] -= 0.06
            if risk_intent and section not in {"risk", "overview"}:
                boosted_scores[idx] -= 0.06

            if disease_intent and kind in {"device_recall", "device_classification"} and not device_intent:
                boosted_scores[idx] -= 0.20

            if device_intent and kind in {"device_recall", "device_classification", "device_event"}:
                boosted_scores[idx] += 0.12

            if (treatment_intent or symptom_intent or risk_intent) and publisher == "ClinicalTrials.gov":
                boosted_scores[idx] -= 0.12
            if (treatment_intent or symptom_intent or risk_intent) and kind == "knowledge_page":
                boosted_scores[idx] += 0.06
            if symptom_intent and section in {"research", "general"} and publisher == "ClinicalTrials.gov":
                boosted_scores[idx] -= 0.18

            if focused_topics:
                if chunk_topic in focused_topics:
                    boosted_scores[idx] += 0.25
                elif chunk_topic in self.TOPIC_ALIASES and not device_intent:
                    boosted_scores[idx] -= 0.32

        candidate_indices = boosted_scores.argsort()[::-1][: max(top_k * 8, 30)]
        if focused_topics:
            focused_candidate_indices = [
                int(idx)
                for idx in candidate_indices
                if self.chunks[int(idx)]["topic"] in focused_topics
            ]
            if len(focused_candidate_indices) >= top_k:
                candidate_indices = np.array(focused_candidate_indices, dtype=int)
        if treatment_intent or symptom_intent or risk_intent or diagnosis_intent:
            knowledge_candidate_indices = [
                int(idx)
                for idx in candidate_indices
                if self.chunks[int(idx)]["document_kind"] == "knowledge_page"
            ]
            if len(knowledge_candidate_indices) >= top_k:
                candidate_indices = np.array(knowledge_candidate_indices, dtype=int)
        if medicine_intent and side_effect_intent:
            medicine_candidate_indices = [
                int(idx)
                for idx in candidate_indices
                if self.MEDICINE_TERMS
                & (
                    self._normalize_tokens(self.chunks[int(idx)]["title"])
                    | self._normalize_tokens(self.chunks[int(idx)].get("section_heading") or "")
                    | self._normalize_tokens(self.chunks[int(idx)]["text"][:600])
                )
            ]
            if len(medicine_candidate_indices) >= top_k:
                candidate_indices = np.array(medicine_candidate_indices, dtype=int)
        reranked_scores = self._rerank_candidates(candidate_indices, boosted_scores, query, dense_query)
        candidate_indices = np.array(
            sorted(
                (int(idx) for idx in candidate_indices),
                key=lambda idx: float(reranked_scores[idx]),
                reverse=True,
            ),
            dtype=int,
        )
        indices = self._select_diverse_results(candidate_indices, reranked_scores, top_k)
        hits: list[RetrievalHit] = []
        for idx in indices:
            chunk = self.chunks[idx]
            hits.append(
                RetrievalHit(
                    score=float(reranked_scores[idx]),
                    chunk_id=chunk["chunk_id"],
                    title=chunk["title"],
                    text=chunk["text"],
                    section=chunk.get("section", "general"),
                    topic=chunk["topic"],
                    publisher=chunk["publisher"],
                    source_url=chunk["source_url"],
                )
            )
        return hits

    def _load_or_build_dense_matrix(self) -> np.ndarray:
        cache_path = self.cache_dir / "dense_embeddings_minilm.npy"
        meta_path = self.cache_dir / "dense_embeddings_minilm.meta.json"
        fingerprint = self._dense_cache_fingerprint()
        if cache_path.exists():
            matrix = np.load(cache_path)
            if matrix.shape[0] == len(self.chunks) and meta_path.exists():
                try:
                    meta = json.loads(meta_path.read_text(encoding="utf-8"))
                    if meta.get("fingerprint") == fingerprint:
                        return matrix
                except json.JSONDecodeError:
                    pass

        texts = [
            f"{chunk['title']}\nSection: {chunk.get('section', 'general')}\n{chunk['text']}"
            for chunk in self.chunks
        ]
        matrix = self._encode_texts(texts, batch_size=32)
        np.save(cache_path, matrix)
        meta_path.write_text(
            json.dumps({"fingerprint": fingerprint, "rows": len(self.chunks)}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        return matrix

    def _dense_cache_fingerprint(self) -> str:
        digest = hashlib.sha256()
        for chunk in self.chunks:
            digest.update(chunk["chunk_id"].encode("utf-8"))
            digest.update(b"\x1f")
            digest.update(chunk["title"].encode("utf-8"))
            digest.update(b"\x1f")
            digest.update(chunk.get("section", "general").encode("utf-8"))
            digest.update(b"\x1f")
            digest.update(chunk["text"].encode("utf-8"))
            digest.update(b"\x1e")
        return digest.hexdigest()

    def _encode_texts(self, texts: list[str], batch_size: int = 16) -> np.ndarray:
        all_embeddings: list[np.ndarray] = []
        with torch.inference_mode():
            for start in range(0, len(texts), batch_size):
                batch = texts[start : start + batch_size]
                inputs = self.tokenizer(
                    batch,
                    padding=True,
                    truncation=True,
                    max_length=256,
                    return_tensors="pt",
                )
                outputs = self.embedding_model(**inputs)
                token_embeddings = outputs.last_hidden_state
                attention_mask = inputs["attention_mask"].unsqueeze(-1)
                masked = token_embeddings * attention_mask
                summed = masked.sum(dim=1)
                counts = attention_mask.sum(dim=1).clamp(min=1)
                embeddings = summed / counts
                embeddings = torch.nn.functional.normalize(embeddings, p=2, dim=1)
                all_embeddings.append(embeddings.cpu().numpy())
        return np.vstack(all_embeddings)

    @staticmethod
    def _minmax(values: np.ndarray) -> np.ndarray:
        min_v = float(values.min())
        max_v = float(values.max())
        if max_v - min_v < 1e-9:
            return np.zeros_like(values)
        return (values - min_v) / (max_v - min_v)

    def _select_diverse_results(self, candidate_indices: np.ndarray, scores: np.ndarray, top_k: int) -> list[int]:
        selected: list[int] = []
        selected_doc_ids: set[str] = set()
        selected_doc_sections: set[tuple[str, str]] = set()

        for idx in candidate_indices:
            chunk = self.chunks[int(idx)]
            doc_id = chunk["doc_id"]
            section = chunk.get("section", "general")
            if (doc_id, section) in selected_doc_sections:
                continue
            if doc_id in selected_doc_ids and len(selected) < top_k // 2:
                continue

            if selected:
                similarity_to_selected = max(
                    float(cosine_similarity(self.matrix[idx], self.matrix[chosen])[0, 0])
                    for chosen in selected
                )
                mmr_score = 0.78 * scores[idx] - 0.22 * similarity_to_selected
            else:
                mmr_score = float(scores[idx])

            if mmr_score > -1:
                selected.append(int(idx))
                selected_doc_ids.add(doc_id)
                selected_doc_sections.add((doc_id, section))
            if len(selected) == top_k:
                break

        if len(selected) < top_k:
            for idx in candidate_indices:
                if int(idx) not in selected:
                    selected.append(int(idx))
                if len(selected) == top_k:
                    break
        return selected

    def _rerank_candidates(
        self,
        candidate_indices: np.ndarray,
        scores: np.ndarray,
        query: str,
        dense_query: np.ndarray,
    ) -> np.ndarray:
        reranked = np.array(scores, copy=True)
        query_tokens = self._normalize_tokens(query)

        for idx in candidate_indices:
            chunk = self.chunks[int(idx)]
            dense_sim = float(cosine_similarity(dense_query, self.dense_matrix[int(idx)].reshape(1, -1))[0, 0])
            reranked[int(idx)] += 0.25 * dense_sim

            section = chunk.get("section", "general")
            if section in {"treatment", "symptoms", "risk", "overview"}:
                reranked[int(idx)] += 0.04

            heading = (chunk.get("section_heading") or "").lower()
            if "treatment" in query_tokens and "treatment" in heading:
                reranked[int(idx)] += 0.10
            if "symptom" in query_tokens and "symptom" in heading:
                reranked[int(idx)] += 0.10
            if "risk" in query_tokens and "risk" in heading:
                reranked[int(idx)] += 0.10
            if "surgery" in query_tokens and "surgery" in heading:
                reranked[int(idx)] += 0.12
            if "laser" in query_tokens and "laser" in heading:
                reranked[int(idx)] += 0.12
            if ("medicine" in query_tokens or "medicines" in query_tokens) and "medicine" in heading:
                reranked[int(idx)] += 0.12
            if ("effect" in query_tokens or "effects" in query_tokens) and "effect" in heading:
                reranked[int(idx)] += 0.12
            if ("test" in query_tokens or "testing" in query_tokens or "diagnosis" in query_tokens) and any(term in heading for term in ["test", "exam", "diagnos"]):
                reranked[int(idx)] += 0.12

        return reranked
