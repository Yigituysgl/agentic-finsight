import chromadb
import numpy as np

from agentic_finsight.rag import CHUNK_SIZE, RiskChunk, RiskIndex, split_risk_factors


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


class KeywordModel:
    """Stands in for the embedding model: one dimension per keyword, so results are predictable."""

    KEYWORDS = ("supply", "tax", "cyber")

    def encode(self, texts, normalize_embeddings=True):
        return np.array(
            [[float(word in text.lower()) for word in self.KEYWORDS] for text in texts]
        )


def make_chunks():
    texts = [
        "Supply chain disruptions could delay products.",
        "Tax law changes could raise our costs.",
        "Cyber attacks could expose customer data.",
    ]
    return [
        RiskChunk(f"risk:{n}", text, "TEST", "https://example.com")
        for n, text in enumerate(texts, 1)
    ]


def test_search_returns_closest_chunk():
    index = RiskIndex(KeywordModel(), chromadb.EphemeralClient())
    index.index("test-search", make_chunks())

    results = index.search("test-search", "problems in our supply network", k=1)

    assert [chunk.id for chunk in results] == ["risk:1"]
    assert results[0].source_url == "https://example.com"


def test_indexing_twice_does_not_duplicate():
    client = chromadb.EphemeralClient()
    index = RiskIndex(KeywordModel(), client)

    index.index("test-twice", make_chunks())
    index.index("test-twice", make_chunks())

    assert client.get_collection("test-twice").count() == 3


def test_sentence_splits_keep_the_period_with_its_sentence():
    text = "".join(f"Sentence number {n} describes a risk. " for n in range(100))

    chunks = split_risk_factors(text, "MSFT", "https://example.com/10k.htm")

    assert len(chunks) > 1
    assert all(chunk.text.startswith("Sentence") for chunk in chunks)
