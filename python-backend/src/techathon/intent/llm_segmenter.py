"""LLM segmenter — splits a user prompt into atomic clauses via local LangGraph scripts."""

from __future__ import annotations

import sys

from pydantic import BaseModel, ConfigDict, Field, model_validator

from techathon.graph.langgraph_scripts import LangGraphSegmenterClient
from techathon.llm import LLMClient


class SegmentClause(BaseModel):
    model_config = ConfigDict(populate_by_name=True)

    clause_id: str = Field(alias="Clause_id")
    text: str


class SegmenterOutput(BaseModel):
    model_config = ConfigDict(populate_by_name=True)

    clause_count: int
    clauses: list[SegmentClause] = Field(alias="Clauses")

    @model_validator(mode="after")
    def counts_match(self) -> "SegmenterOutput":
        if self.clause_count != len(self.clauses):
            raise ValueError(
                f"clause_count ({self.clause_count}) != len(Clauses) ({len(self.clauses)})"
            )
        return self


def to_clause_texts(output: SegmenterOutput) -> list[str]:
    """Return ordered clause texts from segmenter output."""
    return [c.text for c in output.clauses]


class LLMSegmenter:
    """Calls a local LangGraph segmenter script to split prompts into clauses."""

    def __init__(self, llm: LLMClient | None = None):
        if llm is None:
            llm = LangGraphSegmenterClient()
        self._llm = llm

    async def segment(self, prompt: str) -> SegmenterOutput:
        """Split *prompt* into atomic clauses. Falls back to a single clause on failure."""
        user_msg = prompt.strip()
        try:
            raw = await self._llm.structured(user_msg, {})
            return SegmenterOutput.model_validate(raw)
        except Exception as exc:
            print(
                f"[segmenter] ERROR ({type(exc).__name__}: {exc}) -> fallback to single clause",
                file=sys.stderr,
            )
            return SegmenterOutput(
                clause_count=1,
                clauses=[SegmentClause(Clause_id="c1", text=prompt.strip())],
            )
