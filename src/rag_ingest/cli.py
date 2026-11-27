"""Run a tiny offline incremental-ingestion demonstration."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .index import DocumentInput, SQLiteDocumentIndex


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the local RAG incremental-ingestion demo")
    parser.add_argument("--db", default=".data/rag-index.sqlite3", help="SQLite database path")
    parser.add_argument("--docs", default="examples/docs", help="Directory of UTF-8 .txt files")
    parser.add_argument("--query", default="document update retrieval", help="Lexical search query")
    args = parser.parse_args()
    root = Path(args.docs)
    inputs = [
        DocumentInput(path.stem, path.read_text(encoding="utf-8"), path.as_posix())
        for path in sorted(root.glob("*.txt"))
    ]
    index = SQLiteDocumentIndex(args.db)
    changes = index.sync_snapshot(inputs, prune_missing=True)
    print("Changes:")
    print(json.dumps([result.__dict__ for result in changes], indent=2))
    print("Search results:")
    print(json.dumps(index.search(args.query), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
