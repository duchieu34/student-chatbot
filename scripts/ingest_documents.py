"""
scripts/ingest_documents.py

Inspect raw documents WITHOUT building the Chroma index.
Use this to validate filenames, character counts, and chunk sizes
before committing to a full index build.

Usage:
    python scripts/ingest_documents.py
    python scripts/ingest_documents.py --data-path data/raw --chunk-size 600
"""
import argparse
import logging
import sys
from pathlib import Path

# Make the project root importable
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.core.config import settings
from app.rag.indexer import load_documents, split_documents

logging.basicConfig(level=logging.WARNING)   # suppress INFO noise for clean output


def main():
    parser = argparse.ArgumentParser(description="Inspect raw documents before indexing.")
    parser.add_argument("--data-path", default=settings.RAW_DATA_PATH)
    parser.add_argument("--chunk-size", type=int, default=800)
    parser.add_argument("--chunk-overlap", type=int, default=100)
    args = parser.parse_args()

    print(f"\nLoading documents from: {args.data_path}\n")
    documents = load_documents(args.data_path)

    if not documents:
        print("  ⚠  No documents found.  Add .txt or .pdf files to data/raw/")
        return

    print(f"{'File':<55} {'Chars':>7}")
    print("-" * 65)
    total_chars = 0
    for doc in documents:
        source = Path(doc.metadata.get("source", "unknown")).name
        chars = len(doc.page_content)
        total_chars += chars
        print(f"  {source:<53} {chars:>7,}")
    print("-" * 65)
    print(f"  {'TOTAL':<53} {total_chars:>7,}\n")

    chunks = split_documents(documents, chunk_size=args.chunk_size, chunk_overlap=args.chunk_overlap)
    print(f"After splitting → {len(chunks)} chunks  "
          f"(chunk_size={args.chunk_size}, overlap={args.chunk_overlap})\n")

    print("Sample chunks (first 3):")
    for i, chunk in enumerate(chunks[:3], 1):
        src = Path(chunk.metadata.get("source", "unknown")).name
        preview = chunk.page_content[:120].replace("\n", " ")
        print(f"\n  [{i}] {src}  ({len(chunk.page_content)} chars)")
        print(f"      {preview}…")


if __name__ == "__main__":
    main()
