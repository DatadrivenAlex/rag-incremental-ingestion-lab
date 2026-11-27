"""Reliable incremental document ingestion primitives for small RAG systems."""

from .index import DocumentInput, IngestResult, SQLiteDocumentIndex

__all__ = ["DocumentInput", "IngestResult", "SQLiteDocumentIndex"]
