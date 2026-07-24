"""Shared types — THE INTEGRATION CONTRACT between teams.

Downstream code (planner, dispatcher, merger) should import from here and treat
these as a stable surface. Add new fields rather than renaming/removing existing
ones unless you've coordinated the change.
"""

from __future__ import annotations

from enum import Enum
from typing import Literal, Optional

from pydantic import BaseModel, Field


class Domain(str, Enum):
    """Intent domains. Mirrors keys in src/techathon/intent/domain_examples.yaml."""

    DATA_QUERY = "DATA_QUERY"
    DOC_QA = "DOC_QA"
    WEB_RETRIEVAL = "WEB_RETRIEVAL"
    CODE = "CODE"
    COMPUTE_REASON = "COMPUTE_REASON"
    CONTENT_GEN = "CONTENT_GEN"
    GENERAL = "GENERAL"


class DomainScore(BaseModel):
    """A single (domain, score) pair. Scores are in [0, 1]."""

    domain: Domain
    score: float = Field(ge=0.0, le=1.0)


class Intent(BaseModel):
    """One detected intent within the user prompt.

    A single prompt may contain multiple intents (e.g.,
    "fetch latest news on Tesla and write a summary").
    """

    text: str = Field(..., description="The clause / span this intent was derived from.")
    domain: Domain = Field(..., description="The winning domain classification.")
    confidence: float = Field(
        ...,
        ge=0.0,
        le=1.0,
        description="Softmax-calibrated probability for the winning domain (sums to ~1 across all domains).",
    )
    alternatives: list[DomainScore] = Field(
        default_factory=list,
        description="Other candidate domains, sorted by score descending. Excludes the winner.",
    )
    is_ambiguous: bool = Field(
        False,
        description="True when (top1_prob - top2_prob) is below the ambiguity margin.",
    )
    matched_example: Optional[str] = Field(
        None,
        description=(
            "The canonical example sentence (from domain_examples.yaml) that best matched "
            "this clause. Useful for demo-time explainability and for debugging "
            "misclassifications. None if a non-embedding classifier was used."
        ),
    )


class ClassificationResult(BaseModel):
    """Output of the intent classifier — input the planner consumes.

    Routing rules (also implemented in techathon.graph.route_after_classify):
      - if `needs_clarification`               -> ask the user `clarification_question`, then call refine()
      - elif `is_general_fallback`             -> route the whole prompt to the GENERAL agent
      - elif `is_single_intent`                -> route directly to that single domain's agent
      - else (multi-intent)                    -> hand `intents` to the planner to build a DAG
    """

    original_prompt: str
    refined_prompt: str = Field(
        ...,
        description=(
            "The prompt the rest of the system should plan against. "
            "Equals original_prompt unless refine() was called."
        ),
    )
    intents: list[Intent] = Field(default_factory=list)
    needs_clarification: bool = False
    clarification_question: Optional[str] = None
    clarification_reason: Optional[str] = Field(
        None,
        description="Internal: why clarification was needed (for logs / debugging).",
    )
    used_fallback: bool = Field(
        False,
        description="True when regex/spacy + embedder-only path ran (Leo segmenter/classifier unavailable).",
    )
    used_llm_pipeline: bool = Field(
        False,
        description="True when the LLM segmenter + classifier hybrid pipeline ran.",
    )

    @property
    def is_single_intent(self) -> bool:
        return len(self.intents) == 1

    @property
    def is_general_fallback(self) -> bool:
        return bool(self.intents) and all(i.domain == Domain.GENERAL for i in self.intents)

    @property
    def domains(self) -> list[Domain]:
        """Convenience: just the domain labels, in order."""
        return [i.domain for i in self.intents]


# ---------------------------------------------------------------------------
# Planner contracts — THE INTERFACE between Planner and Dispatcher
# ---------------------------------------------------------------------------


class AgentSpec(BaseModel):
    """A lightweight agent descriptor the Planner uses to build its decomposition prompt.

    The Dispatcher registers agents by populating a list of these; the Planner
    never imports concrete agent classes, only iterates this list.
    """

    name: str = Field(..., description="Short identifier, e.g. 'data_query', 'web_retrieval'.")
    description: str = Field(..., description="One sentence: what this agent does. Injected into the LLM prompt.")


class PlanNode(BaseModel):
    """One subtask in the execution DAG.

    `task` is self-contained — it must include all context the executing agent
    needs. Upstream outputs are referenced as ``{{t1.output}}`` template tokens;
    the Dispatcher substitutes real values before calling the agent.
    """

    id: str = Field(..., description="Stable node identifier, e.g. 't1'. Used as dep reference.")
    agent: str = Field(..., description="Name of the registered agent that handles this node.")
    task: str = Field(..., description="Self-contained subtask description. May contain {{tN.output}} refs.")
    deps: list[str] = Field(
        default_factory=list,
        description="IDs of nodes that must complete before this one starts.",
    )
    complexity: Literal["low", "medium", "high"] = Field(
        "medium",
        description="Coarse complexity estimate — drives model-tier selection in the Dispatcher.",
    )


class Plan(BaseModel):
    """Full execution plan produced by the Planner — consumed by the Dispatcher.

    The graph is always acyclic (verified by the Planner). Independent nodes
    (no shared deps) can be executed in parallel; use ``execution_waves()``
    from ``techathon.planner`` to compute batches.
    """

    nodes: list[PlanNode]
    is_trivial: bool = Field(
        False,
        description="True when the prompt was single-intent and no LLM decomposition call was made.",
    )
    trace_id: Optional[str] = Field(None, description="Propagated from the classifier trace for end-to-end logging.")


# ---------------------------------------------------------------------------
# Dispatcher contracts — THE INTERFACE between Dispatcher and Merger
# ---------------------------------------------------------------------------


class DispatchResult(BaseModel):
    """Output of the Dispatcher — input the Merger consumes.

    ``task_outputs`` maps each PlanNode id (e.g. ``"t1"``) to the raw string
    output the executing agent returned. ``trace_id`` is threaded through from
    the originating ``Plan`` so log aggregators can correlate the full pipeline.
    """

    task_outputs: dict[str, str] = Field(
        default_factory=dict,
        description="Maps node id → agent output string.",
    )
    trace_id: Optional[str] = Field(
        None,
        description="Propagated from Plan.trace_id for end-to-end log correlation.",
    )


# ---------------------------------------------------------------------------
# Merger contracts — THE INTERFACE between Merger and the graph / server
# ---------------------------------------------------------------------------


class MergeResult(BaseModel):
    """Output of the Merger — the terminal output of the full pipeline.

    ``final_answer`` is the synthesized natural-language response suitable for
    returning directly to the user. ``trace_id`` threads through from the
    originating ``DispatchResult``. ``is_trivial`` mirrors ``Plan.is_trivial``:
    True when the synthesis LLM call was skipped (single-node dispatch result).
    ``is_fallback`` is True when the LLM synthesis call failed and the answer
    was assembled by concatenating raw agent outputs.
    """

    final_answer: str = Field(..., description="Synthesized answer for the user.")
    is_trivial: bool = Field(
        False,
        description="True when only one agent ran and the output was returned directly.",
    )
    is_fallback: bool = Field(
        False,
        description="True when LLM synthesis failed and outputs were concatenated verbatim.",
    )
    trace_id: Optional[str] = Field(
        None,
        description="Propagated from DispatchResult.trace_id for end-to-end log correlation.",
    )
