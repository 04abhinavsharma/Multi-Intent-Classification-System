"""Tests for the Dispatcher — Phase 3 of the Intent Router.

All tests use ScriptedLLM via Dispatcher(clients=...) — no API key needed,
fully offline. Follows the same conventions as test_planner.py.
"""

from __future__ import annotations

import asyncio

import pytest

from techathon.dispatcher import AgentOutput, Dispatcher, DispatcherError
from techathon.llm import ScriptedLLM
from techathon.schemas import DispatchResult, Plan, PlanNode


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _run(coro):
    return asyncio.run(coro)


def _scripted(output: str) -> ScriptedLLM:
    return ScriptedLLM({"output": output})


def _make_plan(*nodes_raw) -> Plan:
    """Build a Plan from (id, agent, task, deps) tuples."""
    nodes = [
        PlanNode(id=nid, agent=agent, task=task, deps=deps)
        for nid, agent, task, deps in nodes_raw
    ]
    return Plan(nodes=nodes)


# ---------------------------------------------------------------------------
# AgentOutput schema
# ---------------------------------------------------------------------------

def test_agent_output_validates_string():
    ao = AgentOutput.model_validate({"output": "hello"})
    assert ao.output == "hello"


def test_agent_output_rejects_missing_output():
    with pytest.raises(Exception):
        AgentOutput.model_validate({})


# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# Single-node dispatch
# ---------------------------------------------------------------------------

def test_dispatch_single_node_returns_output():
    plan = _make_plan(("t1", "data_query", "find top albums", []))
    dispatcher = Dispatcher(clients={"data_query": _scripted("album A, album B")}, log_decisions=False)

    result = _run(dispatcher.dispatch(plan))

    assert isinstance(result, DispatchResult)
    assert result.task_outputs == {"t1": "album A, album B"}


def test_dispatch_single_node_unknown_agent_falls_back_to_general():
    """An agent name not in overrides or _AGENT_ID_MAP falls back to 'general'."""
    plan = _make_plan(("t1", "exotic_agent", "do a thing", []))
    dispatcher = Dispatcher(
        clients={"general": _scripted("general fallback output")},
        log_decisions=False,
    )

    result = _run(dispatcher.dispatch(plan))

    assert result.task_outputs["t1"] == "general fallback output"


# ---------------------------------------------------------------------------
# Parallel dispatch (wave with multiple independent nodes)
# ---------------------------------------------------------------------------

def test_dispatch_two_parallel_nodes():
    """Two independent nodes (no deps) run in one wave."""
    plan = _make_plan(
        ("t1", "data_query",    "fetch revenue",   []),
        ("t2", "web_retrieval", "search for news", []),
    )
    dq = _scripted("Q3 revenue: $1.2B")
    wr = _scripted("news: NVDA up 5%")
    dispatcher = Dispatcher(
        clients={"data_query": dq, "web_retrieval": wr},
        log_decisions=False,
    )

    result = _run(dispatcher.dispatch(plan))

    assert result.task_outputs == {"t1": "Q3 revenue: $1.2B", "t2": "news: NVDA up 5%"}
    assert dq.calls == 1
    assert wr.calls == 1


def test_dispatch_n_parallel_nodes_each_called_once():
    """N independent nodes each call their client exactly once."""
    plan = Plan(nodes=[
        PlanNode(id=f"t{i}", agent="general", task=f"step {i}", deps=[])
        for i in range(1, 5)
    ])
    stub = ScriptedLLM({"output": "done"})
    dispatcher = Dispatcher(clients={"general": stub}, log_decisions=False)

    _run(dispatcher.dispatch(plan))

    assert stub.calls == 4


# ---------------------------------------------------------------------------
# Sequential dependency and token substitution
# ---------------------------------------------------------------------------

def test_dispatch_sequential_chain_passes_upstream_outputs():
    """t1 → t2 → t3: each node receives upstream outputs in the structured JSON payload."""
    plan = _make_plan(
        ("t1", "data_query",    "find top 3 albums",                        []),
        ("t2", "web_retrieval", "search reviews of {{t1.output}}",          ["t1"]),
        ("t3", "doc_qa",        "summarize review findings: {{t2.output}}", ["t2"]),
    )

    received: dict[str, str] = {}

    class TrackingScripted(ScriptedLLM):
        def __init__(self, output: str, name: str):
            super().__init__({"output": output})
            self._name = name

        async def structured(self, prompt, schema, *, system=None):
            received[self._name] = prompt
            return await super().structured(prompt, schema, system=system)

    dispatcher = Dispatcher(
        clients={
            "data_query":    TrackingScripted("album1, album2, album3", "dq"),
            "web_retrieval": TrackingScripted("reviews: very good", "wr"),
            "doc_qa":        TrackingScripted("summary text", "dqa"),
        },
        log_decisions=False,
    )

    result = _run(dispatcher.dispatch(plan))

    assert "album1, album2, album3" in received["wr"]
    assert "reviews: very good" in received["dqa"]
    assert result.task_outputs["t3"] == "summary text"


# ---------------------------------------------------------------------------
# Diamond DAG
# ---------------------------------------------------------------------------

def test_dispatch_diamond_dag():
    """t1 → (t2, t3) → t4: t4 receives both t2 and t3 outputs in upstream_outputs."""
    plan = _make_plan(
        ("t1", "data_query",    "fetch data",                                   []),
        ("t2", "web_retrieval", "enrich {{t1.output}}",                         ["t1"]),
        ("t3", "code",          "process {{t1.output}}",                        ["t1"]),
        ("t4", "doc_qa",        "merge {{t2.output}} and {{t3.output}}",        ["t2", "t3"]),
    )
    dispatcher = Dispatcher(
        clients={
            "data_query":    _scripted("raw data"),
            "web_retrieval": _scripted("enriched data"),
            "code":          _scripted("processed data"),
            "doc_qa":        _scripted("merged output"),
        },
        log_decisions=False,
    )

    result = _run(dispatcher.dispatch(plan))

    assert set(result.task_outputs.keys()) == {"t1", "t2", "t3", "t4"}
    assert result.task_outputs["t4"] == "merged output"


# ---------------------------------------------------------------------------
# Error handling
# ---------------------------------------------------------------------------

def test_dispatch_raises_dispatcher_error_on_bad_agent_response():
    """Agent response missing 'output' key → DispatcherError."""

    class BadScripted(ScriptedLLM):
        async def structured(self, prompt, schema, *, system=None):
            return {"wrong_key": "no output field here"}

    plan = _make_plan(("t1", "data_query", "find something", []))
    dispatcher = Dispatcher(clients={"data_query": BadScripted()}, log_decisions=False)

    with pytest.raises(DispatcherError):
        _run(dispatcher.dispatch(plan))


def test_dispatch_raises_on_agent_exception():
    """Agent raising a plain exception → wrapped as DispatcherError."""

    class ExplodingScripted(ScriptedLLM):
        async def structured(self, prompt, schema, *, system=None):
            raise RuntimeError("agent exploded")

    plan = _make_plan(("t1", "general", "do a thing", []))
    dispatcher = Dispatcher(clients={"general": ExplodingScripted()}, log_decisions=False)

    with pytest.raises(DispatcherError, match="agent exploded"):
        _run(dispatcher.dispatch(plan))


# ---------------------------------------------------------------------------
# trace_id propagation
# ---------------------------------------------------------------------------

def test_dispatch_result_propagates_trace_id():
    plan = Plan(
        nodes=[PlanNode(id="t1", agent="general", task="task", deps=[])],
        trace_id="abc123",
    )
    dispatcher = Dispatcher(clients={"general": _scripted("done")}, log_decisions=False)

    result = _run(dispatcher.dispatch(plan))

    assert result.trace_id == "abc123"


def test_dispatch_result_trace_id_none_when_plan_has_none():
    plan = _make_plan(("t1", "general", "task", []))
    dispatcher = Dispatcher(clients={"general": _scripted("done")}, log_decisions=False)

    result = _run(dispatcher.dispatch(plan))

    assert result.trace_id is None


# ---------------------------------------------------------------------------
# DispatchResult schema
# ---------------------------------------------------------------------------

def test_dispatch_result_serialization_roundtrip():
    result = DispatchResult(
        task_outputs={"t1": "output A", "t2": "output B"},
        trace_id="xyz789",
    )
    payload = result.model_dump_json()
    restored = DispatchResult.model_validate_json(payload)
    assert restored.task_outputs == result.task_outputs
    assert restored.trace_id == result.trace_id


# ---------------------------------------------------------------------------
# Trivial plan (is_trivial=True, single node from Planner short-circuit)
# ---------------------------------------------------------------------------

def test_dispatch_trivial_plan():
    """Trivial 1-node plans produced by the Planner's short-circuit path work identically."""
    plan = Plan(
        nodes=[PlanNode(id="t1", agent="code", task="write a sort function", deps=[])],
        is_trivial=True,
    )
    dispatcher = Dispatcher(
        clients={"code": _scripted("def sort(lst): return sorted(lst)")},
        log_decisions=False,
    )

    result = _run(dispatcher.dispatch(plan))

    assert result.task_outputs == {"t1": "def sort(lst): return sorted(lst)"}
