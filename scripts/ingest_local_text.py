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
    )
    chunk_objs = chunker.chunk_text(text, arxiv_id=args.arxiv_id, paper_id=args.arxiv_id)

    # Fallback: if chunking produced nothing (very short text), make one chunk
    if not chunk_objs:
        chunk_dicts = [
            {
                "arxiv_id": args.arxiv_id,
                "paper_id": args.arxiv_id,
                "chunk_index": 0,
                "chunk_text": text[: settings.opensearch.max_text_size],
                "chunk_word_count": len(text.split()),
                "section_title": None,
            }
        ]
    else:
        chunk_dicts = []
        for c in chunk_objs:
            if hasattr(c, "model_dump"):
                chunk_dicts.append(c.model_dump())
            elif hasattr(c, "__dict__"):
                chunk_dicts.append(dict(c.__dict__))
            else:
                chunk_dicts.append(c)

    logger.info("Created %d chunks from %s", len(chunk_dicts), path)

    # Embeddings
    embeddings = make_embeddings_client(settings)
    texts = [c.get("chunk_text") or c.get("text") or "" for c in chunk_dicts]
    logger.info("Embedding %d chunks...", len(texts))
    # Support both embed_batch and embed_passages APIs
    if hasattr(embeddings, 'embed_batch'):
        vectors = await embeddings.embed_batch(texts)
    elif hasattr(embeddings, 'embed_passages'):
        vectors = await embeddings.embed_passages(texts)
    else:
        vectors = []
        for t in texts:
            v = await embeddings.embed_query(t)
            vectors.append(v)

    for c, v in zip(chunk_dicts, vectors):
        c["embedding"] = v
        c.setdefault("title", args.title)
        c.setdefault("authors", args.authors)
        c.setdefault("arxiv_id", args.arxiv_id)

    # Index into OpenSearch
    opensearch = OpenSearchClient(host=settings.opensearch.host, settings=settings)
    try:
        opensearch.setup_indices(force=False)
        index_name = f"{settings.opensearch.index_name}-{settings.opensearch.chunk_index_suffix}"
        if not opensearch.client.indices.exists(index=index_name):
            index_name = settings.opensearch.index_name
        logger.info("Indexing into %s", index_name)

        from opensearchpy import helpers

        actions = []
        for i, chunk in enumerate(chunk_dicts):
            doc = {
                "arxiv_id": chunk.get("arxiv_id", args.arxiv_id),
                "paper_id": chunk.get("paper_id", args.arxiv_id),
                "chunk_index": chunk.get("chunk_index", i),
                "chunk_text": chunk.get("chunk_text") or chunk.get("text") or "",
                "section_title": chunk.get("section_title"),
                "title": chunk.get("title", args.title),
                "authors": chunk.get("authors", args.authors),
                "abstract": chunk.get("abstract", ""),
                "embedding": chunk.get("embedding"),
            }
            actions.append({"_index": index_name, "_source": doc})

        success, errors = helpers.bulk(opensearch.client, actions, raise_on_error=False)
        logger.info("Indexed %d chunks (errors=%s)", success, len(errors) if isinstance(errors, list) else errors)
        if errors:
            logger.warning("Bulk errors (first 3): %s", errors[:3])
    finally:
        close = getattr(opensearch, "close", None)
        if callable(close):
            close()

    logger.info("Done. You can now ask questions about: %s (%s)", args.title or args.arxiv_id, args.arxiv_id)


if __name__ == "__main__":
    asyncio.run(main())
