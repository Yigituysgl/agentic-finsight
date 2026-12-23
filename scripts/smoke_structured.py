"""Smoke test: ask a Groq model for a structured list of risk search queries (one request)."""

from dotenv import load_dotenv
from langchain_groq import ChatGroq
from pydantic import BaseModel, Field


class RiskQuery(BaseModel):
    topic: str = Field(
        description="Short name of the risk, for example 'AI regulation'"
    )
    query: str = Field(
        description="Search query that finds this risk in the 10-K risk factors"
    )


class RiskPlan(BaseModel):
    queries: list[RiskQuery] = Field(
        description="Exactly five risk topics to search for"
    )


def main() -> None:
    load_dotenv()
    llm = ChatGroq(model="openai/gpt-oss-20b", temperature=0)
    planner = llm.with_structured_output(RiskPlan, include_raw=True)

    result = planner.invoke(
        "Microsoft Corp: cloud, AI and software. Which five risks should an analyst "
        "look up in its latest 10-K risk factors?"
    )

    print("Parsed:", result["parsed"])
    print("Parsing error:", result["parsing_error"])
    print("Tokens:", result["raw"].usage_metadata)


if __name__ == "__main__":
    main()
