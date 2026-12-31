import pytest

from vectorstore import Chunk, TfidfRetriever, simple_chunk_text


def test_empty_vocabulary_upload_can_recover_without_retaining_failed_chunks():
    retriever = TfidfRetriever()
    # Nonblank input passes our text guard but cannot produce TF-IDF terms.
    with pytest.raises(ValueError, match="empty vocabulary"):
        retriever.add_documents([Chunk(id="upload", text="the and or", source="upload")])

    assert retriever.chunks == []
    assert retriever.retrieve("refund") == []
    # Reuse the rejected ID to prove failed ingestion did not reserve it.
    retriever.add_documents([Chunk(id="upload", text="refund policy", source="upload")])
    hits = retriever.retrieve("refund")
    assert len(hits) == 1
    assert hits[0].chunk.text == "refund policy"


def test_failed_index_update_preserves_existing_retrieval():
    retriever = TfidfRetriever()
    retriever.add_documents([Chunk(id="policy", text="refund policy", source="handbook")])
    before = retriever.retrieve("refund")

    with pytest.raises(ValueError, match="Chunks must contain text"):
        retriever.add_documents([Chunk(id="blank", text="  ", source="upload")])

    after = retriever.retrieve("refund")
    assert [(hit.chunk.id, hit.score) for hit in after] == [
        (hit.chunk.id, hit.score) for hit in before
    ]
    retriever.add_documents([Chunk(id="shipping", text="shipping policy", source="faq")])
    assert retriever.retrieve("shipping")[0].chunk.id == "shipping"


def test_sentence_cut_does_not_shrink_chunk_below_requested_overlap():
    chunks = simple_chunk_text("abcdefgh. ijklmnopqrstuv", "handbook", chunk_size=12, overlap=10)

    assert chunks[0].text == "abcdefgh. ij"
    assert chunks[0].text[-10:] == chunks[1].text[:10]


def test_equal_scores_keep_ingestion_order_at_top_k_cutoff():
    retriever = TfidfRetriever()
    retriever.add_documents([
        Chunk(id="first", text="refund policy", source="handbook"),
        Chunk(id="second", text="refund policy", source="faq"),
        Chunk(id="third", text="refund policy", source="archive"),
    ])

    assert [hit.chunk.id for hit in retriever.retrieve("refund", k=2)] == [
        "first", "second",
    ]


def test_chunk_ids_preserve_uuid_entropy(monkeypatch):
    import uuid

    # Distinct UUIDs may share the same first eight hexadecimal characters.
    ids = [
        uuid.UUID("12345678-0000-4000-8000-000000000001"),
        uuid.UUID("12345678-0000-4000-8000-000000000002"),
    ]
    generated = iter(ids)
    monkeypatch.setattr("vectorstore.uuid.uuid4", lambda: next(generated))

    chunks = simple_chunk_text("refund policy shipping details", "handbook",
                               chunk_size=15, overlap=0)

    assert [chunk.id for chunk in chunks] == [str(value) for value in ids]
    retriever = TfidfRetriever()
    retriever.add_documents(chunks)
    assert retriever.retrieve("refund")[0].chunk.id == str(ids[0])
