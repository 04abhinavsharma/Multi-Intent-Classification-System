"""Planner — Phase 2 of the Intent Router & Specialized Agent Dispatcher.

The Planner sits between the Classifier and the Dispatcher:

    Classifier  ->  [ PLANNER ]  ->  Dispatcher  ->  Merger

Its job: turn a ``ClassificationResult`` into a validated ``Plan`` (a DAG of
``PlanNode`` objects) that the Dispatcher can execute.

Design guarantees made to the Dispatcher. Every ``Plan`` returned by ``plan()`` is:
  * schema-valid (Pydantic-checked),
  * acyclic (verified with Kahn's topological sort),
  * references only known agent names (unknown agents remapped to ``"general"``),
  * has every ``{{tX.output}}`` template backed by a real dependency edge,
  * capped in size (MAX_NODES guard against runaway decomposition).

It never crashes the pipeline: on malformed LLM output it degrades to a safe
single-node fallback rather than raising.

The Planner calls the LLM ONLY when the prompt is multi-intent
(``not classification.is_single_intent``). Single-intent prompts short-circuit
to a trivial one-node plan with zero LLM cost.

Run ``python -m techathon.planner.planner`` for an offline demo using ScriptedLLM.
"""

from __future__ import annotations

import asyncio
import json
import re
import warnings
from typing import Literal

from techathon.llm import LLMClient, ScriptedLLM
from techathon.schemas import AgentSpec, ClassificationResult, Domain, Plan, PlanNode


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class PlannerError(Exception):
    """Base class for planner failures."""


class PlanCycleError(PlannerError):
    """The decomposed graph contained a cycle."""


class PlanTooLargeError(PlannerError):
    """The LLM over-decomposed beyond the effort cap."""


# ---------------------------------------------------------------------------
# Domain → agent name mapping
# Maps each classifier Domain to the canonical agent name the Dispatcher uses.
# ---------------------------------------------------------------------------

DOMAIN_TO_AGENT: dict[Domain, str] = {
    Domain.DATA_QUERY:     "data_query",
    Domain.DOC_QA:         "doc_qa",
    Domain.WEB_RETRIEVAL:  "web_retrieval",
    Domain.CODE:           "code",
    Domain.COMPUTE_REASON: "compute_reason",
    Domain.CONTENT_GEN:    "content_gen",
    Domain.GENERAL:        "general",
}

# Default agent catalogue injected into the LLM decomposition prompt when the
# caller does not supply a custom list. The Dispatcher team can override this
# by passing their own ``agents`` list to ``Planner.plan()``.
DEFAULT_AGENTS: list[AgentSpec] = [
    AgentSpec(name="data_query",     description="answers questions over databases, runs SQL queries, data analysis"),
    AgentSpec(name="doc_qa",         description="summarizes documents and answers questions about uploaded files via RAG"),
    AgentSpec(name="web_retrieval",  description="retrieves current information from the web, searches for recent news and prices"),
    AgentSpec(name="code",           description="writes, explains, reviews, and debugs code in any language"),
    AgentSpec(name="compute_reason", description="performs calculations, mathematical reasoning, and step-by-step problem solving"),
    AgentSpec(name="content_gen",    description="drafts emails, reports, summaries, and other structured written content"),
    AgentSpec(name="general",        description="handles requests that don't fit other categories; broad tool access including web search"),
]

# Flat JSON Schema for the planner's output — safe to paste into the Leo platform UI.
# Avoids keywords the Leo schema validator rejects ($defs, $ref, anyOf, minItems).
# LeoAgentClient ignores this arg at runtime; it lives here as the canonical reference
# for platform configuration and for any future backend that does honour the schema arg.
PLAN_LEO_SCHEMA: dict = {
    "type": "object",
    "properties": {
        "nodes": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "id":         {"type": "string"},
                    "agent":      {"type": "string"},
                    "task":       {"type": "string"},
                    "deps":       {"type": "array", "items": {"type": "string"}},
                    "complexity": {"type": "string", "enum": ["low", "medium", "high"]},
                },
                "required": ["id", "agent", "task"],
            },
        },
        "is_trivial": {"type": "boolean"},
        "trace_id":   {"type": "string"},
    },
    "required": ["nodes"],
}


# ---------------------------------------------------------------------------
# The Planner
# ---------------------------------------------------------------------------


class Planner:
    """Turns a ``ClassificationResult`` + available agents into a validated ``Plan``.

    Control flow of ``plan()``:
        gate → decompose → size-check → validate/repair → (on failure) fallback
    """

    MAX_NODES = 12
    FALLBACK_AGENT = "general"

    def __init__(self, llm: LLMClient, log_decisions: bool = True):
        self._llm = llm
        self._log = log_decisions

    # ---- public entry point ------------------------------------------------

    async def plan(
        self,
        classification: ClassificationResult,
        agents: list[AgentSpec] | None = None,
    ) -> Plan:
        """Return a validated Plan for the given classification.

        Args:
            classification: output of ``IntentClassifier.classify()`` or ``refine()``.
            agents: available agent specs. Uses DEFAULT_AGENTS if None.

        Returns:
            A ``Plan`` whose nodes are always acyclic and reference only valid agents.
        """
        resolved_agents = agents if agents is not None else DEFAULT_AGENTS
        agent_names = {a.name for a in resolved_agents}

        # GATE: single-intent or pure-general prompts don't need planning.
        # Return a trivial one-node plan with zero LLM cost.
        if classification.is_single_intent or classification.is_general_fallback:
            plan = self._trivial_plan(classification)
        else:
            try:
                plan = await self._decompose(classification, resolved_agents)
                if len(plan.nodes) == 0:
                    raise PlannerError("LLM returned zero nodes")
                if len(plan.nodes) > self.MAX_NODES:
                    raise PlanTooLargeError(len(plan.nodes))
                plan = self._validate(plan, agent_names)
            except Exception as exc:  # noqa: BLE001
                warnings.warn(
                    f"Planner decompose failed (falling back to general): "
                    f"{type(exc).__name__}: {exc}",
                    RuntimeWarning,
                    stacklevel=2,
                )
                plan = self._fallback_plan(classification)

        if self._log:
            from techathon.instrumentation import log_plan
            log_plan(plan, trace_id=classification.refined_prompt[:8])

        return plan

    # ---- (1) trivial short-circuit -----------------------------------------

    def _trivial_plan(self, classification: ClassificationResult) -> Plan:
        """Single intent (or all-GENERAL) → one node, no LLM call."""
        domain = classification.intents[0].domain if classification.intents else Domain.GENERAL
        agent_name = DOMAIN_TO_AGENT.get(domain, self.FALLBACK_AGENT)
        node = PlanNode(
            id="t1",
            agent=agent_name,
            task=classification.refined_prompt,
            deps=[],
            complexity=self._coarse_tier(classification),
        )
        return Plan(nodes=[node], is_trivial=True)

    def _coarse_tier(self, classification: ClassificationResult) -> Literal["low", "medium", "high"]:
        """Map top-intent confidence to a coarse complexity tier."""
        if not classification.intents:
            return "medium"
        conf = classification.intents[0].confidence
        if conf >= 0.80:
            return "low"
        if conf >= 0.60:
            return "medium"
        return "high"

    # ---- (2) decomposition message -----------------------------------------

    @staticmethod
    def _build_message(classification: ClassificationResult) -> str:
        """Serialize only the data the Leo planner agent needs.

        The agent roster, decomposition rules, and output format are configured
        on the Leo platform as the planner agent's system prompt. We send only:
          - user_request: the refined prompt to decompose
          - detected_intents: domain, confidence, and source clause per intent
        """
        payload = {
            "user_request": classification.refined_prompt,
            "detected_intents": [
                {
                    "domain": i.domain.value,
                    "agent": DOMAIN_TO_AGENT.get(i.domain, Planner.FALLBACK_AGENT),
                    "confidence": round(i.confidence, 4),
                    "text": i.text,
                }
                for i in classification.intents
            ],
        }
        return json.dumps(payload, ensure_ascii=False)

    # ---- (3) LLM call ------------------------------------------------------

    async def _decompose(
        self,
        classification: ClassificationResult,
        agents: list[AgentSpec],
    ) -> Plan:
        agent_id = getattr(self._llm, "agent_id", None)
        if agent_id and "<" in str(agent_id):
            raise PlannerError(
                f"Planner agent ID is an unconfigured placeholder: {agent_id!r}. "
                "Set LEO_PLANNER_AGENT_ID in your .env file."
            )
        raw = await self._llm.structured(
            self._build_message(classification),
            PLAN_LEO_SCHEMA,
        )
        # model_validate enforces schema shape even if constrained decoding guarantees it.
        return Plan.model_validate({**raw, "is_trivial": False})

    # ---- (4) validation & repair -------------------------------------------

    @staticmethod
    def _resolve_agent_name(raw: str, agent_names: set[str]) -> str:
        """Map planner LLM output to a known dispatcher agent slug.

        The Leo planner often echoes classifier domain enums (``WEB_RETRIEVAL``)
        instead of agent slugs (``web_retrieval``). Normalize before falling back
        to ``general``.
        """
        if raw in agent_names:
            return raw

        try:
            slug = DOMAIN_TO_AGENT.get(Domain(raw))
            if slug and slug in agent_names:
                return slug
        except ValueError:
            pass

        normalized = raw.strip().lower().replace(" ", "_").replace("-", "_")
        if normalized in agent_names:
            return normalized

        return Planner.FALLBACK_AGENT

    def _validate(self, plan: Plan, agent_names: set[str]) -> Plan:
        ids = {n.id for n in plan.nodes}

        for n in plan.nodes:
            # (a) Drop deps that reference non-existent nodes.
            n.deps = [d for d in n.deps if d in ids]

            # (b) Every {{tX.output}} reference in the task text must be a declared dep.
            #     Repair silently — better than failing at dispatch time.
            for ref in set(re.findall(r"\{\{(\w+)\.output\}\}", n.task)):
                if ref in ids and ref not in n.deps and ref != n.id:
                    n.deps.append(ref)

            # (c) Normalize domain enums / aliases; unknown names → general fallback.
            n.agent = self._resolve_agent_name(n.agent, agent_names)

        # (d) Hard requirement: the graph must be acyclic.
        if not self._is_acyclic(plan.nodes):
            raise PlanCycleError("planner produced a cyclic dependency graph")

        return plan

    @staticmethod
    def _is_acyclic(nodes: list[PlanNode]) -> bool:
        """Kahn's algorithm: drain zero-in-degree nodes. Cycle ↔ some nodes remain."""
        ids = {n.id for n in nodes}
        indeg = {n.id: sum(1 for d in n.deps if d in ids) for n in nodes}
        dependents: dict[str, list[str]] = {i: [] for i in ids}
        for n in nodes:
            for d in n.deps:
                if d in ids:
                    dependents[d].append(n.id)
        queue = [i for i, deg in indeg.items() if deg == 0]
        seen = 0
        while queue:
            u = queue.pop()
            seen += 1
            for v in dependents[u]:
                indeg[v] -= 1
                if indeg[v] == 0:
                    queue.append(v)
        return seen == len(nodes)

    # ---- (5) fallback -------------------------------------------------------

    def _fallback_plan(self, classification: ClassificationResult) -> Plan:
        """Last resort: hand the whole prompt to the generalist as one node.

        A slightly-overpowered single node beats a hard failure: the asymmetric
        cost of a wrong answer is much lower than a crashed pipeline.
        """
        return Plan(
            nodes=[
                PlanNode(
                    id="t1",
                    agent=self.FALLBACK_AGENT,
                    task=classification.refined_prompt,
                    deps=[],
                    complexity="high",
                )
            ],
            is_trivial=False,
        )


# ---------------------------------------------------------------------------
# execution_waves — utility for the Dispatcher
# ---------------------------------------------------------------------------


def execution_waves(plan: Plan) -> list[list[str]]:
    """Return topological execution waves for the plan.

    Each inner list contains node ids that can run **in parallel** (all their
    deps are satisfied by earlier waves). Waves must be executed sequentially.

    Example::

        waves = execution_waves(plan)
        for wave in waves:
            await asyncio.gather(*[execute(node_id) for node_id in wave])
    """
    nodes = {n.id: n for n in plan.nodes}
    remaining = set(nodes)
    done: set[str] = set()
    waves: list[list[str]] = []
    while remaining:
        ready = sorted(i for i in remaining if all(d in done for d in nodes[i].deps))
        if not ready:
            # Cycle present — should never happen after _validate, but guard anyway.
            break
        waves.append(ready)
        done.update(ready)
        remaining.difference_update(ready)
    return waves


# ---------------------------------------------------------------------------
# CLI demo: python -m techathon.planner.planner
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    from techathon.intent import IntentClassifier

    async def demo() -> None:
        clf = IntentClassifier(log_decisions=False)
        llm = ScriptedLLM({
            "nodes": [
                {"id": "t1", "agent": "data_query",    "task": "find top 3 best-selling albums", "deps": [], "complexity": "low"},
                {"id": "t2", "agent": "web_retrieval", "task": "search recent reviews of {{t1.output}}", "deps": ["t1"], "complexity": "medium"},
                {"id": "t3", "agent": "doc_qa",        "task": "summarize the reviews: {{t2.output}}", "deps": ["t2"], "complexity": "medium"},
            ]
        })
        planner = Planner(llm, log_decisions=False)

        prompts = [
            "write a python function to reverse a string",
            "fetch the latest NVDA price and summarise today's earnings call",
            "find our top 3 albums, search web reviews, and summarize them",
        ]

        for prompt in prompts:
            result = clf.classify(prompt)
            plan = await planner.plan(result)
            print(f"\nPrompt : {prompt}")
            print(f"Trivial: {plan.is_trivial}")
            print(f"Nodes  : {[(n.id, n.agent, n.deps) for n in plan.nodes]}")
            print(f"Waves  : {execution_waves(plan)}")

    asyncio.run(demo())