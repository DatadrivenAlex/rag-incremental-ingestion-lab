"""Transactional SQLite-backed document/chunk index for an incremental-ingestion demo."""

from __future__ import annotations

import hashlib
import re
import sqlite3
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

_TOKEN_RE = re.compile(r"[^\W_]+", re.UNICODE)


@dataclass(frozen=True)
class DocumentInput:
    document_id: str
    text: str
    source_uri: str | None = None


@dataclass(frozen=True)
class IngestResult:
    document_id: str
    action: str
    version: int
    chunk_count: int


def _sha256(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def split_text(text: str, chunk_size: int = 600, overlap: int = 80) -> list[str]:
    """Split text deterministically by characters; overlap is intentionally explicit."""
    if chunk_size < 1 or overlap < 0 or overlap >= chunk_size:
        raise ValueError("chunk_size must be positive and overlap in [0, chunk_size)")
    if not text:
        return []
    step = chunk_size - overlap
    return [text[start : start + chunk_size] for start in range(0, len(text), step)]


class SQLiteDocumentIndex:
    """Small local demo index with atomic upserts, pruning, version events and lexical search.

    Each operation opens its own SQLite connection so the database file can be reused by
    short-lived CLI/API processes. A document update replaces its chunk set in one transaction.
    """

    def __init__(self, db_path: str | Path, chunk_size: int = 600, overlap: int = 80) -> None:
        self.db_path = str(db_path)
        self.chunk_size = chunk_size
        self.overlap = overlap
        if chunk_size < 1 or overlap < 0 or overlap >= chunk_size:
            raise ValueError("chunk_size must be positive and overlap in [0, chunk_size)")
        Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as connection:
            connection.executescript(
                """
                PRAGMA foreign_keys = ON;
                CREATE TABLE IF NOT EXISTS documents (
                    document_id TEXT PRIMARY KEY,
                    content_sha256 TEXT NOT NULL,
                    source_uri TEXT,
                    version INTEGER NOT NULL CHECK (version > 0),
                    updated_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ','now'))
                );
                CREATE TABLE IF NOT EXISTS chunks (
                    chunk_id TEXT PRIMARY KEY,
                    document_id TEXT NOT NULL REFERENCES documents(document_id) ON DELETE CASCADE,
                    ordinal INTEGER NOT NULL CHECK (ordinal >= 0),
                    content TEXT NOT NULL,
                    content_sha256 TEXT NOT NULL,
                    UNIQUE (document_id, ordinal)
                );
                CREATE INDEX IF NOT EXISTS chunks_by_document ON chunks(document_id, ordinal);
                CREATE TABLE IF NOT EXISTS document_events (
                    event_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    document_id TEXT NOT NULL,
                    action TEXT NOT NULL CHECK (action IN ('created','updated','metadata_updated','deleted')),
                    version INTEGER NOT NULL,
                    previous_sha256 TEXT,
                    content_sha256 TEXT,
                    created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ','now'))
                );
                """
            )

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.db_path, timeout=10)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        return connection

    def _prepare(self, document: DocumentInput) -> tuple[str, list[str]]:
        if not isinstance(document.document_id, str) or not document.document_id.strip():
            raise ValueError("document_id must be a non-empty string")
        if not isinstance(document.text, str):
            raise TypeError("document text must be a string")
        return _sha256(document.text), split_text(document.text, self.chunk_size, self.overlap)

    @staticmethod
    def _chunk_id(document_id: str, ordinal: int, content: str) -> str:
        return _sha256(f"{document_id}\0{ordinal}\0{content}")

    def _apply_prepared(
        self,
        connection: sqlite3.Connection,
        document: DocumentInput,
        content_hash: str,
        chunks: list[str],
    ) -> IngestResult:
        existing = connection.execute(
            "SELECT content_sha256, source_uri, version FROM documents WHERE document_id = ?",
            (document.document_id,),
        ).fetchone()
        if existing and existing["content_sha256"] == content_hash:
            if existing["source_uri"] == document.source_uri:
                return IngestResult(
                    document.document_id, "unchanged", existing["version"], len(chunks)
                )
            version = existing["version"] + 1
            connection.execute(
                "UPDATE documents SET source_uri = ?, version = ?, updated_at = strftime('%Y-%m-%dT%H:%M:%fZ','now') WHERE document_id = ?",
                (document.source_uri, version, document.document_id),
            )
            connection.execute(
                "INSERT INTO document_events(document_id, action, version, previous_sha256, content_sha256) VALUES (?, 'metadata_updated', ?, ?, ?)",
                (document.document_id, version, content_hash, content_hash),
            )
            return IngestResult(document.document_id, "metadata_updated", version, len(chunks))

        action = "created" if existing is None else "updated"
        previous_hash = existing["content_sha256"] if existing else None
        version = 1 if existing is None else existing["version"] + 1
        if existing:
            connection.execute("DELETE FROM chunks WHERE document_id = ?", (document.document_id,))
            connection.execute(
                "UPDATE documents SET content_sha256 = ?, source_uri = ?, version = ?, updated_at = strftime('%Y-%m-%dT%H:%M:%fZ','now') WHERE document_id = ?",
                (content_hash, document.source_uri, version, document.document_id),
            )
        else:
            connection.execute(
                "INSERT INTO documents(document_id, content_sha256, source_uri, version) VALUES (?, ?, ?, ?)",
                (document.document_id, content_hash, document.source_uri, version),
            )
        connection.executemany(
            "INSERT INTO chunks(chunk_id, document_id, ordinal, content, content_sha256) VALUES (?, ?, ?, ?, ?)",
            [
                (
                    self._chunk_id(document.document_id, ordinal, content),
                    document.document_id,
                    ordinal,
                    content,
                    _sha256(content),
                )
                for ordinal, content in enumerate(chunks)
            ],
        )
        connection.execute(
            "INSERT INTO document_events(document_id, action, version, previous_sha256, content_sha256) VALUES (?, ?, ?, ?, ?)",
            (document.document_id, action, version, previous_hash, content_hash),
        )
        return IngestResult(document.document_id, action, version, len(chunks))

    def upsert_document(self, document: DocumentInput) -> IngestResult:
        content_hash, chunks = self._prepare(document)
        with self._connect() as connection:
            with connection:
                return self._apply_prepared(connection, document, content_hash, chunks)

    def sync_snapshot(
        self, documents: Iterable[DocumentInput], *, prune_missing: bool = True
    ) -> list[IngestResult]:
        """Atomically apply a complete source snapshot; optionally remove absent documents."""
        prepared: list[tuple[DocumentInput, str, list[str]]] = []
        seen: set[str] = set()
        for document in documents:
            if document.document_id in seen:
                raise ValueError(f"duplicate document_id in snapshot: {document.document_id}")
            seen.add(document.document_id)
            content_hash, chunks = self._prepare(document)
            prepared.append((document, content_hash, chunks))
        results: list[IngestResult] = []
        with self._connect() as connection:
            with connection:
                for document, content_hash, chunks in prepared:
                    results.append(self._apply_prepared(connection, document, content_hash, chunks))
                if prune_missing:
                    rows = connection.execute(
                        "SELECT document_id, content_sha256, version FROM documents"
                    ).fetchall()
                    for row in rows:
                        if row["document_id"] not in seen:
                            next_version = row["version"] + 1
                            connection.execute(
                                "INSERT INTO document_events(document_id, action, version, previous_sha256, content_sha256) VALUES (?, 'deleted', ?, ?, NULL)",
                                (row["document_id"], next_version, row["content_sha256"]),
                            )
                            connection.execute(
                                "DELETE FROM documents WHERE document_id = ?", (row["document_id"],)
                            )
                            results.append(
                                IngestResult(row["document_id"], "deleted", next_version, 0)
                            )
        return results

    def delete_document(self, document_id: str) -> bool:
        with self._connect() as connection:
            with connection:
                row = connection.execute(
                    "SELECT content_sha256, version FROM documents WHERE document_id = ?",
                    (document_id,),
                ).fetchone()
                if row is None:
                    return False
                connection.execute(
                    "INSERT INTO document_events(document_id, action, version, previous_sha256, content_sha256) VALUES (?, 'deleted', ?, ?, NULL)",
                    (document_id, row["version"] + 1, row["content_sha256"]),
                )
                connection.execute("DELETE FROM documents WHERE document_id = ?", (document_id,))
        return True

    def get_chunks(self, document_id: str) -> list[str]:
        with self._connect() as connection:
            rows = connection.execute(
                "SELECT content FROM chunks WHERE document_id = ? ORDER BY ordinal", (document_id,)
            ).fetchall()
        return [row["content"] for row in rows]

    def list_documents(self) -> list[dict[str, object]]:
        with self._connect() as connection:
            rows = connection.execute(
                "SELECT d.document_id, d.source_uri, d.version, d.content_sha256, COUNT(c.chunk_id) AS chunk_count "
                "FROM documents d LEFT JOIN chunks c USING(document_id) GROUP BY d.document_id ORDER BY d.document_id"
            ).fetchall()
        return [dict(row) for row in rows]

    def search(self, query: str, limit: int = 5) -> list[dict[str, object]]:
        """Tiny offline lexical retriever to demonstrate that updates affect RAG context."""
        terms = {token.casefold() for token in _TOKEN_RE.findall(query)}
        if not terms:
            return []
        if limit < 1:
            raise ValueError("limit must be positive")
        with self._connect() as connection:
            rows = connection.execute(
                "SELECT c.chunk_id, c.document_id, c.content, d.source_uri FROM chunks c "
                "JOIN documents d USING(document_id)"
            ).fetchall()
        ranked: list[dict[str, object]] = []
        for row in rows:
            found = {token.casefold() for token in _TOKEN_RE.findall(row["content"])}
            score = len(terms & found) / len(terms)
            if score > 0:
                ranked.append({**dict(row), "score": score})
        ranked.sort(
            key=lambda item: (
                -float(item["score"]),
                str(item["document_id"]),
                str(item["chunk_id"]),
            )
        )
        return ranked[:limit]

    def event_log(self, document_id: str | None = None) -> list[dict[str, object]]:
        query = "SELECT document_id, action, version, previous_sha256, content_sha256, created_at FROM document_events"
        params: tuple[object, ...] = ()
        if document_id is not None:
            query += " WHERE document_id = ?"
            params = (document_id,)
        query += " ORDER BY event_id"
        with self._connect() as connection:
            rows = connection.execute(query, params).fetchall()
        return [dict(row) for row in rows]
