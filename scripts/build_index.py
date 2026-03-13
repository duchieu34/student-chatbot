"""
scripts/build_index.py

Load raw documents → split → embed → persist into Chroma.
Run this once before starting the API server.

Usage:
    python scripts/build_index.py
    python scripts/build_index.py --force-rebuild
    python scripts/build_index.py --data-path data/raw --force-rebuild
"""
import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.core.config import settings
from app.rag.indexer import build_chroma_index

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")


def main():
    parser = argparse.ArgumentParser(description="Build the Chroma vector index.")
    parser.add_argument(
        "--data-path",
        default=settings.RAW_DATA_PATH,
        help="Directory containing raw .txt / .pdf documents.",
    )
    parser.add_argument(
        "--force-rebuild",
        action="store_true",
        help="Delete and rebuild the index even if it already exists.",
    )
    args = parser.parse_args()

    print("\n" + "=" * 55)
    print("  Building Chroma Vector Index")
    print("=" * 55)
    print(f"  Source docs : {args.data_path}")
    print(f"  Chroma DB   : {settings.CHROMA_DB_PATH}")
    print(f"  Collection  : {settings.CHROMA_COLLECTION}")
    print(f"  Embedding   : {settings.EMBEDDING_MODEL}")
    print(f"  Force build : {args.force_rebuild}")
    print("=" * 55 + "\n")

    vectorstore = build_chroma_index(
        data_path=args.data_path,
        force_rebuild=args.force_rebuild,
    )

    count = vectorstore._collection.count()
    print(f"\nDone.  Total chunks in index: {count}")
    print("   Start the API with:  uvicorn app.main:app --reload\n")


if __name__ == "__main__":
    main()
