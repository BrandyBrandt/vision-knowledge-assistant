from __future__ import annotations

import os
from pathlib import Path

from azure_search import AzureSearchRetriever, load_azure_search_config
from retrieval import ChunkRetriever


def build_retriever(chunks_path: str | Path, backend: str = "auto"):
    requested = (backend or "auto").lower()
    env_backend = os.environ.get("RETRIEVAL_BACKEND", "local").lower()

    if requested == "auto":
        requested = env_backend

    if requested in {"azure-search", "azure_search"}:
        config = load_azure_search_config()
        if config is None:
            raise RuntimeError(
                "Azure AI Search backend was requested, but AZURE_SEARCH_ENDPOINT, AZURE_SEARCH_KEY, or AZURE_SEARCH_INDEX is missing."
            )
        return AzureSearchRetriever(config), "azure-search"

    if requested == "auto-search":
        config = load_azure_search_config()
        if config is not None:
            return AzureSearchRetriever(config), "azure-search"
        return ChunkRetriever(chunks_path), "local"

    return ChunkRetriever(chunks_path), "local"
