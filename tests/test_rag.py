from agentic_finsight.rag import CHUNK_SIZE, split_risk_factors


def test_splits_into_bounded_chunks_with_ids():
    text = "\n".join(f"Risk paragraph {n}. " + "Details. " * 40 for n in range(10))

    chunks = split_risk_factors(text, "MSFT", "https://example.com/10k.htm")

    assert len(chunks) > 1
    assert all(len(chunk.text) <= CHUNK_SIZE for chunk in chunks)
    assert [chunk.id for chunk in chunks] == [
        f"risk:{n}" for n in range(1, len(chunks) + 1)
    ]
    assert "Risk paragraph 9." in chunks[-1].text
    assert chunks[0].source_url == "https://example.com/10k.htm"
