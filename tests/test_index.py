from __future__ import annotations

import pytest

from rag_ingest import DocumentInput, SQLiteDocumentIndex


def test_upsert_is_idempotent_and_logs_only_real_changes(tmp_path):
    index = SQLiteDocumentIndex(tmp_path / "index.db", chunk_size=40, overlap=5)
    doc = DocumentInput("guide", "A stable document explains atomic updates.", "docs/guide.txt")

    first = index.upsert_document(doc)
    second = index.upsert_document(doc)

    assert (first.action, first.version) == ("created", 1)
    assert (second.action, second.version) == ("unchanged", 1)
    assert [event["action"] for event in index.event_log("guide")] == ["created"]


def test_update_atomically_replaces_chunks_and_old_content_is_not_retrievable(tmp_path):
    index = SQLiteDocumentIndex(tmp_path / "index.db", chunk_size=28, overlap=4)
    index.upsert_document(DocumentInput("policy", "old obsolete cobalt policy text " * 4))

    result = index.upsert_document(
        DocumentInput("policy", "new emerald policy explains current rules")
    )

    assert (result.action, result.version, result.chunk_count) == ("updated", 2, 2)
    assert index.get_chunks("policy") == [
        "new emerald policy explains current rules"[:28],
        "new emerald policy explains current rules"[24:],
    ]
    assert index.search("cobalt obsolete") == []
    assert index.search("emerald current")[0]["document_id"] == "policy"
    assert [event["action"] for event in index.event_log("policy")] == ["created", "updated"]


def test_source_metadata_change_does_not_rebuild_chunks(tmp_path):
    index = SQLiteDocumentIndex(tmp_path / "index.db")
    index.upsert_document(DocumentInput("manual", "Same bytes", "old/path.txt"))
    before = index.get_chunks("manual")

    result = index.upsert_document(DocumentInput("manual", "Same bytes", "new/path.txt"))

    assert result.action == "metadata_updated"
    assert result.version == 2
    assert index.get_chunks("manual") == before
    assert [event["action"] for event in index.event_log("manual")] == [
        "created",
        "metadata_updated",
    ]


def test_snapshot_sync_is_idempotent_and_prunes_removed_documents(tmp_path):
    index = SQLiteDocumentIndex(tmp_path / "index.db")
    first = [DocumentInput("a", "alpha"), DocumentInput("b", "beta")]
    assert [row.action for row in index.sync_snapshot(first)] == ["created", "created"]
    assert all(row.action == "unchanged" for row in index.sync_snapshot(first))

    results = index.sync_snapshot([DocumentInput("b", "beta revised")])

    assert [(row.document_id, row.action) for row in results] == [
        ("b", "updated"),
        ("a", "deleted"),
    ]
    assert [row["document_id"] for row in index.list_documents()] == ["b"]
    assert index.get_chunks("a") == []


def test_snapshot_validation_happens_before_any_write(tmp_path):
    index = SQLiteDocumentIndex(tmp_path / "index.db")
    index.upsert_document(DocumentInput("keep", "original"))

    with pytest.raises(ValueError, match="duplicate document_id"):
        index.sync_snapshot([DocumentInput("new", "valid"), DocumentInput("new", "duplicate")])
    with pytest.raises(TypeError, match="must be a string"):
        index.sync_snapshot([DocumentInput("new", "valid"), DocumentInput("bad", None)])  # type: ignore[arg-type]

    assert [row["document_id"] for row in index.list_documents()] == ["keep"]
    assert index.get_chunks("keep") == ["original"]


def test_delete_is_audited_and_idempotent(tmp_path):
    index = SQLiteDocumentIndex(tmp_path / "index.db")
    index.upsert_document(DocumentInput("gone", "remove me"))

    assert index.delete_document("gone") is True
    assert index.delete_document("gone") is False
    assert index.get_chunks("gone") == []
    assert [event["action"] for event in index.event_log("gone")] == ["created", "deleted"]


def test_empty_text_and_unicode_are_supported(tmp_path):
    index = SQLiteDocumentIndex(tmp_path / "index.db", chunk_size=3, overlap=1)
    result = index.upsert_document(DocumentInput("emoji", "🙂é漢字"))
    empty = index.upsert_document(DocumentInput("empty", ""))

    assert result.chunk_count == 2
    assert index.get_chunks("emoji") == ["🙂é漢", "漢字"]
    assert empty.chunk_count == 0


def test_chunk_configuration_and_search_limit_are_validated(tmp_path):
    with pytest.raises(ValueError):
        SQLiteDocumentIndex(tmp_path / "bad.db", chunk_size=4, overlap=4)
    index = SQLiteDocumentIndex(tmp_path / "ok.db")
    with pytest.raises(ValueError, match="limit must be positive"):
        index.search("query", limit=0)
