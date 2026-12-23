"""Split Item 1A into chunks and search them by meaning (RAG)."""

from dataclasses import dataclass

from langchain_text_splitters import RecursiveCharacterTextSplitter

# About 300 tokens per chunk, so a handful of chunks fits the Analyst's token budget.
CHUNK_SIZE = 1_200
CHUNK_OVERLAP = 150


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
    )
    return [
        RiskChunk(id=f"risk:{number}", text=chunk, ticker=ticker, source_url=source_url)
        for number, chunk in enumerate(splitter.split_text(text), start=1)
    ]
