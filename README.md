# RAG Incremental Ingestion Lab

A local-first Python demo of the part of RAG that is easy to underestimate: keeping an index correct as source documents are added, edited, moved, or removed. It uses a small SQLite document/chunk store so you can inspect every state transition without a hosted vector database or API key.

## What it demonstrates

- Content-hash checks make repeated syncs idempotent: unchanged files do not create duplicate chunks or version events.
- A changed document replaces its entire old chunk set in a single SQLite transaction, so the index cannot expose a mixture of old and new chunks after a successful update.
- Stable source IDs and per-document versions make updates traceable; source-path-only changes update metadata without rebuilding chunks.
- Complete-snapshot sync can prune documents that disappeared from the source set, while an explicit delete leaves an audit event.
- A tiny offline lexical retriever shows that current chunks—not stale chunks—feed downstream RAG context.
- Input validation and tests cover duplicate IDs, Unicode, empty documents and repeat runs.

## Quick start

Requires Python 3.11+ and `uv`.

```bash
uv sync --extra dev
uv run ruff check .
uv run pytest -q
uv run rag-ingest-demo --query "document update transaction"
```

Run the snapshot sync again to see `unchanged` results. Edit a `.txt` file under `examples/docs` and rerun; only the changed document gets a new version. Remove a file and rerun to see `deleted` when using the complete-snapshot mode.

## API example

```python
from rag_ingest import DocumentInput, SQLiteDocumentIndex

index = SQLiteDocumentIndex(".data/index.sqlite3")
changes = index.sync_snapshot(
    [
        DocumentInput(
            document_id="policies/returns",
            text="The current return window is 30 days.",
            source_uri="file:///docs/returns.txt",
        )
    ],
    prune_missing=True,
)
passages = index.search("return window", limit=3)
```

`sync_snapshot` treats its input as the complete current source set when `prune_missing=True`. For partial updates, call `upsert_document` and `delete_document` explicitly; do not use snapshot pruning on an incomplete batch.

## Design notes

The content hash is over the exact UTF-8 text supplied by the caller. Chunking is deterministic, character-based, and intentionally simple; a real ingestion pipeline should use format-aware parsers, token-aware chunking, embedding generation and a vector or hybrid index. The event log stores hashes and version/action metadata, not full document history. The library commits each snapshot in one SQLite transaction, making the local demo easy to reason about but not a distributed ingestion queue.

The `search` method is a small lexical overlap baseline, not semantic retrieval, an answer generator, a citation verifier, or a production RAG service. The example corpus is synthetic. No network access, model API, credentials, or real customer data are required.

## Tests

The suite checks idempotency, content updates, stale-chunk removal, metadata-only changes, snapshot pruning, deletion audit, pre-write validation, Unicode, empty input and argument validation. GitHub Actions runs Ruff and pytest on Python 3.11, 3.12 and 3.13.

## License

Apache-2.0. See [LICENSE](LICENSE).
