"""Split Item 1A into chunks and search them by meaning (RAG)."""

"""Split Item 1A into chunks and search them by meaning (RAG)."""

from dataclasses import dataclass

import chromadb
from chromadb.config import Settings
from langchain_text_splitters import RecursiveCharacterTextSplitter


# About 300 tokens per chunk, so a handful of chunks fits the Analyst's token budget.
CHUNK_SIZE = 1_200
CHUNK_OVERLAP = 150
EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"
# BGE models expect this prefix on search queries, not on the stored passages.
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
CHROMA_DIR = "data/chroma"
# Part of every collection name. Bump it when chunking or the embedding model changes,
# so stale vectors from an older index are never reused.
INDEX_VERSION = 1


def collection_name(ticker: str, accession_number: str) -> str:
    """Name a filing's collection by ticker, SEC accession number and index version."""
    return f"{ticker.lower()}-{accession_number}-v{INDEX_VERSION}"


@dataclass(frozen=True)
class RiskChunk:
    id: str
    text: str
    ticker: str
    source_url: str


def split_risk_factors(text: str, ticker: str, source_url: str) -> list[RiskChunk]:
    """Split a cleaned Item 1A section into overlapping chunks with stable ids."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n", ". ", " ", ""],
        keep_separator="end",
    )
    return [
        RiskChunk(id=f"risk:{number}", text=chunk, ticker=ticker, source_url=source_url)
        for number, chunk in enumerate(splitter.split_text(text), start=1)
    ]


class RiskIndex:
    """Embed one filing's risk chunks into a Chroma collection and search them by meaning."""

    def __init__(self, model, client) -> None:
        self.model = model
        self.client = client

    def index(self, name: str, chunks: list[RiskChunk]) -> None:
        """Store the chunks once; a collection that already holds them is left as it is."""
        collection = self.client.get_or_create_collection(name)
        if collection.count() == len(chunks):
            return
        embeddings = self.model.encode(
            [chunk.text for chunk in chunks], normalize_embeddings=True
        )
        collection.upsert(
            ids=[chunk.id for chunk in chunks],
            documents=[chunk.text for chunk in chunks],
            embeddings=embeddings.tolist(),
            metadatas=[
                {"ticker": chunk.ticker, "source_url": chunk.source_url}
                for chunk in chunks
            ],
        )

    def search(self, name: str, query: str, k: int = 5) -> list[RiskChunk]:
        """Return the k chunks closest in meaning to the query."""
        collection = self.client.get_collection(name)
        embedding = self.model.encode([QUERY_PREFIX + query], normalize_embeddings=True)
        result = collection.query(query_embeddings=embedding.tolist(), n_results=k)
        return [
            RiskChunk(
                id=chunk_id,
                text=text,
                ticker=meta["ticker"],
                source_url=meta["source_url"],
            )
            for chunk_id, text, meta in zip(
                result["ids"][0], result["documents"][0], result["metadatas"][0]
            )
        ]


def open_index(path: str = CHROMA_DIR) -> RiskIndex:
    """Load the embedding model and the on-disk Chroma store."""
    # Imported here because it loads PyTorch, which takes seconds; tests use a fake model.
    from sentence_transformers import SentenceTransformer

    client = chromadb.PersistentClient(
        path=path, settings=Settings(anonymized_telemetry=False)
    )
    return RiskIndex(SentenceTransformer(EMBEDDING_MODEL), client)
