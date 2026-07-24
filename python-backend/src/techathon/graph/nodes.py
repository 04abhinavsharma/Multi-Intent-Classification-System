"""LangGraph node adapters for the intent classifier and planner.

This module deliberately does NOT import `langgraph` itself — LangGraph consumes
plain callables via duck typing, so importing it here would be unnecessary
coupling. Drop these factories into your `StateGraph` and they Just Work.

Typical wiring (classifier + planner, with LLM judge):

    classifier = IntentClassifier(judge=LowConfidenceJudge(llm=...))
    planner    = Planner(LeoAgentClient(agent_id="<PLANNER_AGENT_ID>"))
    g = StateGraph(IntentState)
    g.add_node("classify", make_classify_node(classifier))
    g.add_node("refine",   make_refine_async_node(classifier))  # judge-enabled
    g.add_node("plan",     make_planner_node(planner))
    g.add_node("ask_user", your_human_in_the_loop_node)
    g.add_conditional_edges("classify", route_after_classify, {
        "ask_user":     "ask_user",
        "direct_agent": "your_direct_agent_node",
        "general":      "your_general_agent_node",
        "planner":      "plan",
    })
    g.add_edge("ask_user", "refine")
    g.add_conditional_edges("refine", route_after_classify, {
        "direct_agent": "your_direct_agent_node",
        "general":      "your_general_agent_node",
        "planner":      "plan",
    })
    g.add_node("dispatch", make_dispatcher_node(dispatcher))
    g.add_edge("plan", "dispatch")
    g.add_edge("dispatch", "your_merger_node")

Use ``make_refine_node`` (sync) only when no judge is configured.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Callable, Optional, TypedDict

from techathon.intent import IntentClassifier
from techathon.schemas import AgentSpec, ClassificationResult, Plan

if TYPE_CHECKING:
    from techathon.dispatcher import Dispatcher
    from techathon.merger import Merger
    from techathon.planner import Planner


class IntentState(TypedDict, total=False):
    """Shared state for all pipeline nodes (classifier → planner → dispatcher → merger).

    Each team adds its own fields here rather than creating a separate state type,
    so a single ``StateGraph`` can thread state through the full pipeline.
    """

    user_prompt: str                                # input from the user
    classification: Optional[ClassificationResult]  # populated by classify_node
    user_clarification: Optional[str]               # populated by HITL node; consumed by refine_node
    plan: Optional[Plan]                            # populated by planner_node
    task_outputs: Optional[dict[str, str]]          # populated by dispatcher_node
    final_answer: Optional[str]                     # populated by merger_node (pending)


def make_classify_async_node(classifier: IntentClassifier) -> Callable[[IntentState], dict]:
    """Returns an async LangGraph node that runs ``classify_async`` (LLM hybrid pipeline)."""

    async def classify_async_node(state: IntentState) -> dict:
        prompt = state.get("user_prompt")
        if not prompt:
            raise ValueError("classify_async_node requires `user_prompt` in state")
        if classifier._llm_pipeline_available():
            result = await classifier.classify_async(prompt)
        else:
            result = classifier.classify(prompt)
        return {"classification": result}

    return classify_async_node


def make_classify_node(classifier: IntentClassifier) -> Callable[[IntentState], dict]:
    """Returns a LangGraph node that runs the initial classification."""

    def classify_node(state: IntentState) -> dict:
        prompt = state.get("user_prompt")
        if not prompt:
            raise ValueError("classify_node requires `user_prompt` in state")
        result = classifier.classify(prompt)
        return {"classification": result}

    return classify_node


def make_refine_node(classifier: IntentClassifier) -> Callable[[IntentState], dict]:
    """Returns an async LangGraph node that runs post-clarification refinement.

    Delegates to ``refine_async`` (LLM hybrid re-classify when configured, then
    optional judge). Prefer this over a sync refine path in LangGraph wiring.
    """
    return make_refine_async_node(classifier)


def make_refine_async_node(classifier: IntentClassifier) -> Callable[[IntentState], dict]:
    """Returns an async LangGraph node that calls refine_async (consults the LLM judge).

    Use this instead of make_refine_node when the classifier was constructed with a
    LowConfidenceJudge. The node awaits every judge call to completion before writing
    the final ClassificationResult back to state — the planner node always sees a
    fully-resolved result.
    """

    async def refine_async_node(state: IntentState) -> dict:
        prior = state.get("classification")
        if prior is None:
            raise ValueError("refine_async_node requires prior `classification` in state")
        clarification = state.get("user_clarification") or ""
        result = await classifier.refine_async(prior, clarification)
        return {"classification": result, "user_clarification": None}

    return refine_async_node


def make_planner_node(
    planner: "Planner",
    agents: list[AgentSpec] | None = None,
) -> Callable[[IntentState], dict]:
    """Returns an async LangGraph node that runs the planner.

    The node reads ``classification`` from state, calls ``Planner.plan()``,
    and writes the resulting ``Plan`` back as ``{"plan": plan}``.

    Args:
        planner: a ``Planner`` instance (from ``techathon.planner``).
        agents: optional list of ``AgentSpec`` overrides. Uses ``DEFAULT_AGENTS``
            when None — same default as ``Planner.plan()``.
    """

    async def planner_node(state: IntentState) -> dict:
        result = state.get("classification")
        if result is None:
            raise ValueError("planner_node requires `classification` in state")
        plan = await planner.plan(result, agents)
        return {"plan": plan}

    return planner_node


def make_dispatcher_node(
    dispatcher: "Dispatcher",
) -> Callable[[IntentState], dict]:
    """Returns an async LangGraph node that runs the dispatcher.

    The node reads ``plan`` from state, calls ``Dispatcher.dispatch()``,
    and writes the result back as ``{"task_outputs": result.task_outputs}``.

    ``final_answer`` is left for the Merger team to populate.

    Args:
        dispatcher: a ``Dispatcher`` instance (from ``techathon.dispatcher``).
    """

    async def dispatcher_node(state: IntentState) -> dict:
        plan = state.get("plan")
        if plan is None:
            raise ValueError("dispatcher_node requires `plan` in state")
        from techathon.schemas import DispatchResult
        result: DispatchResult = await dispatcher.dispatch(plan)
        return {"task_outputs": result.task_outputs}

    return dispatcher_node


def make_merger_node(
    merger: "Merger",
) -> Callable[[IntentState], dict]:
    """Returns an async LangGraph node that runs the merger.

    The node reads ``task_outputs``, ``classification``, and ``plan`` from
    state, calls ``Merger.merge()``, and writes the result back as
    ``{"final_answer": result.final_answer}``.

    Args:
        merger: a ``Merger`` instance (from ``techathon.merger``).
    """

    async def merger_node(state: IntentState) -> dict:
        task_outputs = state.get("task_outputs")
        if not task_outputs:
            raise ValueError("merger_node requires `task_outputs` in state")
        classification = state.get("classification")
        if classification is None:
            raise ValueError("merger_node requires `classification` in state")
        plan = state.get("plan")

        from techathon.schemas import DispatchResult
        dispatch_result = DispatchResult(
            task_outputs=task_outputs,
            trace_id=plan.trace_id if plan else None,
        )
        result = await merger.merge(
            dispatch_result,
            classification.refined_prompt,
            plan=plan,
        )
        return {"final_answer": result.final_answer}

    return merger_node


def route_after_classify(state: IntentState) -> str:
    """Conditional-edge function. Returns the destination node name.

    Possible return values:
      - "ask_user"     : human-in-the-loop clarification node (then route back to refine_node)
      - "general"      : general-fallback agent
      - "direct_agent" : single confident intent — skip the planner
      - "planner"      : multi-intent — build a DAG
    """
    result = state.get("classification")
    if result is None:
        raise ValueError("route_after_classify called without `classification` in state")
    if result.needs_clarification:
        return "ask_user"
    if result.is_general_fallback:
        return "general"
    if result.is_single_intent:
        return "direct_agent"
    return "planner"
