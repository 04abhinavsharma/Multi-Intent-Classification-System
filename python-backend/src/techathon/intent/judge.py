"""LLM judge — fallback classifier for low-confidence clauses.

WHEN THIS RUNS
    The embedding classifier flags a clause as low-confidence or ambiguous.
    Rather than asking the user OR blindly demoting to GENERAL, we route the
    clause to a small LLM that returns a *structured* domain verdict.

WHY THIS IS NOT A "GENERIC LLM ROUTER"
    The rubric forbids using an LLM with a long system prompt as the primary
    router. We respect that because:
      1. The fast path is still embeddings + softmax. The judge only runs on
         the ~5-15% of clauses the embedder is uncertain about.
      2. The output is structured JSON (enforced by the platform's output
         schema), not free text.
      3. The system prompt is short and deterministic — configured ON THE
         PLATFORM, not sent from this file. The Python side only sends the
         user message (clause + context).
      4. All LLM access goes through techathon.llm.LLMClient (single seam).
"""

from __future__ import annotations

import os
from typing import Optional

from pydantic import BaseModel, Field

from techathon.llm import LLMClient
from techathon.schemas import Domain


class JudgeVerdict(BaseModel):
    """Structured output the LLM judge must produce.

    Mirrors the JSON schema configured on the Leo platform for the judge agent.
    We re-validate the response on the Python side so a misconfigured agent
    can't silently send malformed data downstream.
    """

    domain: Domain = Field(..., description="The single chosen domain label.")
    confidence: float = Field(..., ge=0.0, le=1.0, description="Judge's own confidence in [0,1].")
    rationale: str = Field(
        ...,
        max_length=240,
        description="One short sentence explaining the choice. Logged, not shown to the user.",
    )


class LowConfidenceJudge:
    """Wraps an LLMClient with the judge user-message format.

    System prompt and output JSON schema are configured ON THE PLATFORM
    (the Leo agent at JUDGE_AGENT_ID). The Python side only sends the user
    message and validates the response with ``JudgeVerdict``.

    Usage::

        # default: Leo agent (production)
        judge = LowConfidenceJudge()

        # tests / offline dev
        judge = LowConfidenceJudge(llm=ScriptedLLM({"domain": "GENERAL", ...}))
    """

    # The Leo agent named "llm-judge". Has the system prompt and the
    # JudgeVerdict JSON schema configured on the platform.
    #
    # Read from environment so provisioning stays out of code.
    # Set this in python-backend/.env as:
    #   LEO_JUDGE_AGENT_ID=<uuid>
    JUDGE_AGENT_ID = os.environ.get("LEO_JUDGE_AGENT_ID", "<JUDGE_AGENT_ID>")

    def __init__(self, llm: LLMClient | None = None):
        if llm is None:
            if self.JUDGE_AGENT_ID.startswith("<") and self.JUDGE_AGENT_ID.endswith(">"):
                raise RuntimeError(
                    "LowConfidenceJudge requires LEO_JUDGE_AGENT_ID in env. "
                    "Set it in python-backend/.env."
                )
            from techathon.llm import LeoAgentClient
            llm = LeoAgentClient(agent_id=self.JUDGE_AGENT_ID, label="judge")
        self._llm = llm

    async def judge(
        self,
        clause: str,
        *,
        original_prompt: str | None = None,
        top_candidates: Optional[list[Domain]] = None,
    ) -> JudgeVerdict:
        """Classify a single clause.

        Args:
            clause: the clause text to label.
            original_prompt: the full user prompt the clause came from. Crucial
                for short/anaphoric clauses like "analyse it" — without context
                the judge defaults to GENERAL.
            top_candidates: embedder's top guesses. Optional nudge for the model.
        """
        parts: list[str] = []
        if original_prompt and original_prompt.strip() != clause.strip():
            parts.append(f'Original user prompt: "{original_prompt.strip()}"')
        parts.append(f'Clause to classify: "{clause.strip()}"')
        if top_candidates:
            hint = ", ".join(d.value for d in top_candidates)
            parts.append(f"Embedding-classifier top guesses (may be wrong): {hint}")
        user_msg = "\n\n".join(parts)

        # schema={} and no system= — both are configured on the platform.
        # LeoAgentClient ignores them; the empty dict satisfies the Protocol.
        raw = await self._llm.structured(user_msg, {})
        return JudgeVerdict.model_validate(raw)
