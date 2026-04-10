from __future__ import annotations

import os
from dataclasses import dataclass

from retrieval import RetrievalHit


@dataclass
class AzureSearchConfig:
    endpoint: str
    key: str
    index_name: str


def load_azure_search_config() -> AzureSearchConfig | None:
    endpoint = os.environ.get("AZURE_SEARCH_ENDPOINT")
    key = os.environ.get("AZURE_SEARCH_KEY")
    index_name = os.environ.get("AZURE_SEARCH_INDEX")
    if not endpoint or not key or not index_name:
        return None
    return AzureSearchConfig(endpoint=endpoint, key=key, index_name=index_name)


class AzureSearchRetriever:
    def __init__(self, config: AzureSearchConfig) -> None:
        self.config = config
        try:
            from azure.core.credentials import AzureKeyCredential
            from azure.search.documents import SearchClient
        except ImportError as exc:  # pragma: no cover
            raise RuntimeError(
                "azure-search-documents is not installed. Install dependencies to use Azure AI Search."
            ) from exc

        self._client = SearchClient(
            endpoint=config.endpoint,
            index_name=config.index_name,
            credential=AzureKeyCredential(config.key),
        )

    def search(self, query: str, top_k: int = 5) -> list[RetrievalHit]:
        try:
            results = self._client.search(
                search_text=query,
                top=top_k,
                query_type="semantic",
                semantic_configuration_name="default",
                search_fields=["title", "text", "section_heading", "topic", "publisher", "document_kind"],
                select=[
                    "chunk_id",
                    "original_chunk_id",
                    "doc_id",
                    "title",
                    "text",
                    "section",
                    "section_heading",
                    "topic",
                    "publisher",
                    "document_kind",
                    "source_url",
                ],
            )
        except Exception:
            results = self._client.search(
                search_text=query,
                top=top_k,
                search_fields=["title", "text", "section_heading", "topic", "publisher", "document_kind"],
                select=[
                    "chunk_id",
                    "original_chunk_id",
                    "doc_id",
                    "title",
                    "text",
                    "section",
                    "section_heading",
                    "topic",
                    "publisher",
                    "document_kind",
                    "source_url",
                ],
            )
        hits: list[RetrievalHit] = []
        for item in results:
            hits.append(
                RetrievalHit(
                    score=float(item.get("@search.reranker_score") or item.get("@search.score") or 0.0),
                    chunk_id=str(item.get("original_chunk_id") or item.get("chunk_id") or ""),
                    title=str(item.get("title") or "Untitled"),
                    text=str(item.get("text") or ""),
                    section=str(item.get("section") or "general"),
                    topic=str(item.get("topic") or "unknown"),
                    publisher=str(item.get("publisher") or "unknown"),
                    source_url=str(item.get("source_url") or ""),
                )
            )
        return hits
