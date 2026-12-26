"""Ingest a local text/markdown file into the OpenSearch hybrid index.

Usage:
  uv run python scripts/ingest_local_text.py --file data/paper.txt --arxiv-id 1706.03762 --title "Attention Is All You Need"

This is a lightweight local ingestion path (no arXiv download, no PDF parsing).
It chunks the text, embeds chunks, and indexes them into the existing OpenSearch
hybrid index so the RAG API can answer questions immediately.
"""
from __future__ import annotations

import argparse
import asyncio
import logging
import sys
from pathlib import Path

# Ensure project root is on sys.path when run as a script
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import get_settings
from src.services.embeddings.factory import make_embeddings_client
from src.services.indexing.text_chunker import TextChunker
from src.services.opensearch.client import OpenSearchClient

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
logger = logging.getLogger("ingest_local_text")


async def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest local text into OpenSearch")
    parser.add_argument("--file", required=True, help="Path to local .txt/.md file")
    parser.add_argument("--arxiv-id", required=True, help="arXiv ID (e.g. 1706.03762)")
    parser.add_argument("--title", default="", help="Paper title")
    parser.add_argument("--authors", default="", help="Comma-separated authors")
    parser.add_argument("--chunk-size", type=int, default=600, help="Target words per chunk")
    parser.add_argument("--overlap", type=int, default=100, help="Overlap words")
    args = parser.parse_args()

    path = Path(args.file)
    if not path.exists():
        raise SystemExit(f"File not found: {path}")

    text = path.read_text(encoding="utf-8", errors="ignore")
    if not text.strip():
        raise SystemExit("File is empty")

    settings = get_settings()
    chunker = TextChunker(
        chunk_size=args.chunk_size,
        overlap_size=args.overlap,
        min_chunk_size=60,
        section_based=True,
    )
    chunks = chunker.chunk_text(text, arxiv_id=args.arxiv_id, paper_id=args.arxiv_id, title=args.title)

    # Fallback: if section/word chunking produced nothing (very short text), make one chunk
    if not chunks:
        chunks = [{
            "arxiv_id": args.arxiv_id,
            "paper_id": args.arxiv_id,
            "chunk_index": 0,
            "chunk_text": text[: settings.opensearch.max_text_size],
            "chunk_word_count": len(text.split()),
            "title": args.title,
            "authors": args.authors,
        }]

    logger.info("Created %d chunks from %s", len(chunks), path)

    # Embeddings
    embeddings = make_embeddings_client(settings)
    texts = [c["chunk_text"] for c in chunks]
    logger.info("Embedding %d chunks...", len(texts))
    vectors = await embeddings.embed_batch(texts)

    for c, v in zip(chunks, vectors):
        c["embedding"] = v
        c.setdefault("title", args.title)
        c.setdefault("authors", args.authors)

    # Index into OpenSearch
    opensearch = OpenSearchClient(host=settings.opensearch.host, settings=settings.opensearch)
    try:
        opensearch.setup_indices(force=False)
        # Use the existing hybrid index naming (index_name + chunk_index_suffix)
        index_name = f"{settings.opensearch.index_name}-{settings.opensearch.chunk_index_suffix}"
        # Ensure index exists
        if not opensearch.client.indices.exists(index=index_name):
            # fallback to base index
            index_name = settings.opensearch.index_name
        logger.info("Indexing into %s", index_name)

        from opensearchpy import helpers
        actions = []
        for i, chunk in enumerate(chunks):
            doc = {
                "arxiv_id": chunk.get("arxiv_id", args.arxiv_id),
                "paper_id": chunk.get("paper_id", args.arxiv_id),
                "chunk_index": chunk.get("chunk_index", i),
                "chunk_text": chunk.get("chunk_text", ""),
                "title": chunk.get("title", args.title),
                "authors": chunk.get("authors", args.authors),
                "embedding": chunk.get("embedding"),
            }
            actions.append({"_index": index_name, "_source": doc})

        success, errors = helpers.bulk(opensearch.client, actions, raise_on_error=False)
        logger.info("Indexed %d chunks (errors=%s)", success, len(errors) if isinstance(errors, list) else errors)
        if errors:
            logger.warning("Bulk errors (first 3): %s", errors[:3])
    finally:
        opensearch.close()

    logger.info("Done. You can now ask questions about: %s (%s)", args.title or args.arxiv_id, args.arxiv_id)


if __name__ == "__main__":
    asyncio.run(main())
