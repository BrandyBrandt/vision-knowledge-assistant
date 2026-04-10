from __future__ import annotations

import base64
import json
import os
import sys
from pathlib import Path

from dotenv import load_dotenv


ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

load_dotenv(ROOT / ".env")


CHUNKS_PATH = ROOT / "data" / "processed" / "chunks.jsonl"


def load_chunks() -> list[dict]:
    return [
        json.loads(line)
        for line in CHUNKS_PATH.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def safe_key(value: str) -> str:
    return base64.urlsafe_b64encode(value.encode("utf-8")).decode("ascii").rstrip("=")


def main() -> int:
    endpoint = os.environ.get("AZURE_SEARCH_ENDPOINT")
    key = os.environ.get("AZURE_SEARCH_KEY")
    index_name = os.environ.get("AZURE_SEARCH_INDEX", "ophthalmology-chunks")
    missing = [
        name
        for name, value in [
            ("AZURE_SEARCH_ENDPOINT", endpoint),
            ("AZURE_SEARCH_KEY", key),
            ("AZURE_SEARCH_INDEX", index_name),
        ]
        if not value
    ]
    if missing:
        print(f"Missing environment variables: {', '.join(missing)}")
        return 1

    try:
        from azure.core.credentials import AzureKeyCredential
        from azure.search.documents import SearchClient
        from azure.search.documents.indexes import SearchIndexClient
        from azure.search.documents.indexes.models import (
            SearchFieldDataType,
            SearchIndex,
            SearchableField,
            SemanticConfiguration,
            SemanticField,
            SemanticPrioritizedFields,
            SemanticSearch,
            SimpleField,
        )
        from azure.core.exceptions import ResourceNotFoundError
    except ImportError as exc:
        print("azure-search-documents is not installed.")
        raise SystemExit(1) from exc

    credential = AzureKeyCredential(key)
    index_client = SearchIndexClient(endpoint=endpoint, credential=credential)
    search_client = SearchClient(endpoint=endpoint, index_name=index_name, credential=credential)

    fields = [
        SimpleField(name="chunk_id", type=SearchFieldDataType.String, key=True, filterable=True, sortable=True),
        SimpleField(name="original_chunk_id", type=SearchFieldDataType.String, filterable=True),
        SimpleField(name="doc_id", type=SearchFieldDataType.String, filterable=True, facetable=True),
        SearchableField(name="title", type=SearchFieldDataType.String),
        SearchableField(name="text", type=SearchFieldDataType.String),
        SimpleField(name="section", type=SearchFieldDataType.String, filterable=True, facetable=True),
        SearchableField(name="section_heading", type=SearchFieldDataType.String),
        SearchableField(name="topic", type=SearchFieldDataType.String, filterable=True, facetable=True),
        SearchableField(name="publisher", type=SearchFieldDataType.String, filterable=True, facetable=True),
        SearchableField(name="document_kind", type=SearchFieldDataType.String, filterable=True, facetable=True),
        SimpleField(name="source_url", type=SearchFieldDataType.String),
    ]

    semantic_search = SemanticSearch(
        default_configuration_name="default",
        configurations=[
            SemanticConfiguration(
                name="default",
                prioritized_fields=SemanticPrioritizedFields(
                    title_field=SemanticField(field_name="title"),
                    content_fields=[
                        SemanticField(field_name="text"),
                        SemanticField(field_name="section_heading"),
                    ],
                    keywords_fields=[
                        SemanticField(field_name="topic"),
                        SemanticField(field_name="publisher"),
                        SemanticField(field_name="document_kind"),
                    ],
                ),
            )
        ],
    )

    index = SearchIndex(name=index_name, fields=fields, semantic_search=semantic_search)
    try:
        index_client.delete_index(index_name)
        print(f"Deleted existing index: {index_name}")
    except ResourceNotFoundError:
        pass
    index_client.create_or_update_index(index=index)
    print(f"Index ready: {index_name}")

    chunks = load_chunks()
    documents = []
    for chunk in chunks:
        doc = dict(chunk)
        doc["original_chunk_id"] = chunk["chunk_id"]
        doc["chunk_id"] = safe_key(chunk["chunk_id"])
        documents.append(doc)
    batch_size = 200
    uploaded = 0
    for start in range(0, len(documents), batch_size):
        batch = documents[start : start + batch_size]
        results = search_client.upload_documents(documents=batch)
        succeeded = sum(1 for item in results if item.succeeded)
        failures = [item.key for item in results if not item.succeeded]
        uploaded += succeeded
        print(f"Uploaded {uploaded}/{len(documents)}")
        if failures:
            print(f"Failed keys in batch: {failures[:5]}")

    count = search_client.get_document_count()
    print(f"Indexed documents: {count}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
