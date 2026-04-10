from __future__ import annotations

from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from retrieval import ChunkRetriever


QUERIES = [
    "What are the main treatment options for glaucoma?",
    "What types of glaucoma surgery are available?",
    "What are side effects of glaucoma medicines?",
    "What symptoms are associated with dry eye?",
    "How do doctors test for dry eye?",
    "How is cataract treated?",
    "What is age-related macular degeneration?",
    "How is wet AMD treated?",
    "What are common causes or risks of diabetic retinopathy?",
    "Show ophthalmic device recalls.",
]


def main() -> int:
    retriever = ChunkRetriever(ROOT / "data" / "processed" / "chunks.jsonl")
    for query in QUERIES:
        print(f"\n=== {query} ===")
        hits = retriever.search(query, top_k=3)
        for hit in hits:
            print(f"- {hit.score:.3f} | {hit.topic} | {hit.title}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
