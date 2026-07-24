"""LLM classifier — labels each segmented clause with domain and ambiguity level."""

from __future__ import annotations

import sys
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from techathon.graph.langgraph_scripts import LangGraphClassifierClient
from techathon.intent.llm_segmenter import SegmenterOutput
from techathon.llm import LLMClient
from techathon.schemas import Domain


class ClassifierClauseIntent(BaseModel):
    model_config = ConfigDict(populate_by_name=True)

    clause_id: str = Field(alias="Clause_id")
    domain: Domain
    ambiguity_level: Literal["low", "high"]
    rationale: str | None = None

    @field_validator("rationale")
    @classmethod
    def truncate_rationale(cls, v: str | None) -> str | None:
        if v is not None and len(v) > 240:
            return v[:237] + "..."
        return v


class ClassifierOutput(BaseModel):
    intent_count: int
    intents: list[ClassifierClauseIntent]

    @model_validator(mode="after")
    def counts_match(self) -> "ClassifierOutput":
        if self.intent_count != len(self.intents):
            raise ValueError(
                f"intent_count ({self.intent_count}) != len(intents) ({len(self.intents)})"
            )
        return self


class LLMIntentClassifier:
    """Calls a local LangGraph classifier script for each segmented clause."""

    def __init__(self, llm: LLMClient | None = None):
        if llm is None:
            llm = LangGraphClassifierClient()
        self._llm = llm

    async def classify(
        self,
        original_prompt: str,
        segments: SegmenterOutput,
        *,
        clarification_context: str | None = None,
    ) -> ClassifierOutput:
        """Label each clause with domain and ambiguity_level."""
        lines = [
            f'Original prompt: "{original_prompt.strip()}"',
            "",
            "Segmented clauses:",
        ]
        for clause in segments.clauses:
            lines.append(f'- {clause.clause_id}: "{clause.text}"')
        if clarification_context:
            lines.extend(["", "Disambiguation context:", clarification_context])
        user_msg = "\n".join(lines)

        raw = await self._llm.structured(user_msg, {})
        output = ClassifierOutput.model_validate(raw)
        segment_ids = {c.clause_id for c in segments.clauses}
        intent_ids = {i.clause_id for i in output.intents}
        missing = segment_ids - intent_ids
        extra = intent_ids - segment_ids
        if missing or extra:
            print(
                f"[classifier] Clause_id mismatch (missing={missing!r}, extra={extra!r}); "
                "downstream may fall back to embedder for unmatched clauses",
                file=sys.stderr,
            )
        return output
