"""Tests for the Merger — Phase 4 of the Intent Router.

All tests use ScriptedLLM — no API key needed, fully offline.
Follows the same conventions as test_dispatcher.py.
"""

from __future__ import annotations

import asyncio

import pytest

from techathon.merger import Merger, MergerError, MergerOutput
from techathon.llm import ScriptedLLM
from techathon.schemas import DispatchResult, MergeResult, Plan, PlanNode


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _run(coro):
    return asyncio.run(coro)


def _scripted(answer: str) -> ScriptedLLM:
    return ScriptedLLM({"answer": answer})


def _make_dispatch(*pairs, trace_id=None) -> DispatchResult:
    return DispatchResult(
        task_outputs={k: v for k, v in pairs},
        trace_id=trace_id,
    )


def _make_plan(*nodes_raw) -> Plan:
    nodes = [
        PlanNode(id=nid, agent=agent, task=task, deps=deps)
        for nid, agent, task, deps in nodes_raw
    ]
    return Plan(nodes=nodes)


# ---------------------------------------------------------------------------
# MergerOutput schema
# ---------------------------------------------------------------------------

def test_merger_output_validates_answer():
    mo = MergerOutput.model_validate({"answer": "hello"})
    assert mo.answer == "hello"


def test_merger_output_rejects_missing_answer():
    with pytest.raises(Exception):
        MergerOutput.model_validate({})


def test_merger_output_rejects_wrong_key():
    with pytest.raises(Exception):
        MergerOutput.model_validate({"output": "wrong key"})


# ---------------------------------------------------------------------------
# Trivial path — single-node dispatch result, zero LLM calls
# ---------------------------------------------------------------------------

def test_trivial_single_node_no_llm_call():
    llm = _scripted("should not be called")
    merger = Merger(llm, log_decisions=False)
    dr = _make_dispatch(("t1", "the only output"))

    result = _run(merger.merge(dr, "user prompt"))

    assert llm.calls == 0
    assert result.is_trivial is True
    assert result.final_answer == "the only output"


def test_trivial_result_is_not_fallback():
    merger = Merger(_scripted("x"), log_decisions=False)
    dr = _make_dispatch(("t1", "single agent output"))
    result = _run(merger.merge(dr, "prompt"))
    assert result.is_fallback is False


def test_trivial_propagates_trace_id():
    merger = Merger(_scripted("x"), log_decisions=False)
    dr = _make_dispatch(("t1", "out"), trace_id="abc123")
    result = _run(merger.merge(dr, "prompt"))
    assert result.trace_id == "abc123"


# ---------------------------------------------------------------------------
# Multi-node synthesis path
# ---------------------------------------------------------------------------

def test_multi_node_calls_llm_once():
    llm = _scripted("synthesized answer")
    merger = Merger(llm, log_decisions=False)
    dr = _make_dispatch(("t1", "result A"), ("t2", "result B"))

    result = _run(merger.merge(dr, "user question"))

    assert llm.calls == 1
    assert result.is_trivial is False
    assert result.is_fallback is False
    assert result.final_answer == "synthesized answer"


def test_multi_node_propagates_trace_id():
    merger = Merger(_scripted("answer"), log_decisions=False)
    dr = _make_dispatch(("t1", "a"), ("t2", "b"), trace_id="xyz789")
    result = _run(merger.merge(dr, "prompt"))
    assert result.trace_id == "xyz789"


def test_multi_node_trace_id_none_when_absent():
    merger = Merger(_scripted("answer"), log_decisions=False)
    dr = _make_dispatch(("t1", "a"), ("t2", "b"))
    result = _run(merger.merge(dr, "prompt"))
    assert result.trace_id is None


# ---------------------------------------------------------------------------
# Prompt content — verify the synthesis prompt includes expected context
# ---------------------------------------------------------------------------

class _TrackingScripted(ScriptedLLM):
    """Records the last prompt passed to structured()."""

    def __init__(self, answer: str):
        super().__init__({"answer": answer})
        self.last_prompt: str = ""

    async def structured(self, prompt, schema, *, system=None):
        self.last_prompt = prompt
        return await super().structured(prompt, schema, system=system)


def test_prompt_contains_original_prompt():
    llm = _TrackingScripted("answer")
    merger = Merger(llm, log_decisions=False)
    dr = _make_dispatch(("t1", "data"), ("t2", "more data"))

    _run(merger.merge(dr, "what is the NVDA price?"))

    assert "what is the NVDA price?" in llm.last_prompt


def test_prompt_contains_all_outputs():
    llm = _TrackingScripted("answer")
    merger = Merger(llm, log_decisions=False)
    dr = _make_dispatch(("t1", "result from agent one"), ("t2", "result from agent two"))

    _run(merger.merge(dr, "prompt"))

    assert "result from agent one" in llm.last_prompt
    assert "result from agent two" in llm.last_prompt


def test_prompt_includes_agent_and_task_when_plan_provided():
    llm = _TrackingScripted("answer")
    merger = Merger(llm, log_decisions=False)
    plan = _make_plan(
        ("t1", "web_retrieval", "search for NVDA price", []),
        ("t2", "doc_qa",        "summarize earnings call", ["t1"]),
    )
    dr = _make_dispatch(("t1", "price data"), ("t2", "earnings data"))

    _run(merger.merge(dr, "prompt", plan=plan))

    assert "web_retrieval" in llm.last_prompt
    assert "search for NVDA price" in llm.last_prompt
    assert "doc_qa" in llm.last_prompt
    assert "summarize earnings call" in llm.last_prompt


def test_prompt_uses_node_id_header_when_no_plan():
    llm = _TrackingScripted("answer")
    merger = Merger(llm, log_decisions=False)
    dr = _make_dispatch(("t1", "output1"), ("t2", "output2"))

    _run(merger.merge(dr, "prompt"))

    assert "t1" in llm.last_prompt
    assert "t2" in llm.last_prompt


# ---------------------------------------------------------------------------
# Fallback path — LLM raises an exception
# ---------------------------------------------------------------------------

class _ExplodingScripted(ScriptedLLM):
    async def structured(self, prompt, schema, *, system=None):
        raise RuntimeError("LLM is on fire")


def test_fallback_on_llm_exception():
    merger = Merger(_ExplodingScripted(), log_decisions=False)
    dr = _make_dispatch(("t1", "output A"), ("t2", "output B"))

    result = _run(merger.merge(dr, "prompt"))

    assert result.is_fallback is True
    assert "output A" in result.final_answer
    assert "output B" in result.final_answer


def test_fallback_on_bad_llm_schema():
    """LLM returns wrong key (no 'answer') → validation fails → fallback."""

    class BadScripted(ScriptedLLM):
        async def structured(self, prompt, schema, *, system=None):
            return {"output": "wrong key"}

    merger = Merger(BadScripted(), log_decisions=False)
    dr = _make_dispatch(("t1", "first"), ("t2", "second"))

    result = _run(merger.merge(dr, "prompt"))

    assert result.is_fallback is True
    assert "first" in result.final_answer
    assert "second" in result.final_answer


def test_fallback_includes_agent_labels_when_plan_provided():
    plan = _make_plan(
        ("t1", "data_query", "fetch data", []),
        ("t2", "content_gen", "write summary", ["t1"]),
    )
    merger = Merger(_ExplodingScripted(), log_decisions=False)
    dr = _make_dispatch(("t1", "raw data"), ("t2", "drafted text"))

    result = _run(merger.merge(dr, "prompt", plan=plan))

    assert result.is_fallback is True
    assert "data_query" in result.final_answer
    assert "content_gen" in result.final_answer


def test_fallback_is_trivial_false():
    merger = Merger(_ExplodingScripted(), log_decisions=False)
    dr = _make_dispatch(("t1", "a"), ("t2", "b"))
    result = _run(merger.merge(dr, "prompt"))
    assert result.is_trivial is False


# ---------------------------------------------------------------------------
# Empty task_outputs guard
# ---------------------------------------------------------------------------

def test_merge_raises_on_empty_task_outputs():
    merger = Merger(_scripted("answer"), log_decisions=False)
    dr = DispatchResult(task_outputs={})

    with pytest.raises(ValueError, match="empty task_outputs"):
        _run(merger.merge(dr, "prompt"))


# ---------------------------------------------------------------------------
# MergeResult serialization roundtrip
# ---------------------------------------------------------------------------

def test_merge_result_serialization_roundtrip():
    result = MergeResult(
        final_answer="This is the final answer.",
        is_trivial=False,
        is_fallback=False,
        trace_id="abc123",
    )
    payload = result.model_dump_json()
    restored = MergeResult.model_validate_json(payload)
    assert restored.final_answer == result.final_answer
    assert restored.is_trivial == result.is_trivial
    assert restored.is_fallback == result.is_fallback
    assert restored.trace_id == result.trace_id


def test_merge_result_defaults():
    result = MergeResult(final_answer="answer")
    assert result.is_trivial is False
    assert result.is_fallback is False
    assert result.trace_id is None


# ---------------------------------------------------------------------------
# log_decisions=False skips instrumentation (no stderr noise in tests)
# ---------------------------------------------------------------------------

def test_log_decisions_false_does_not_crash():
    """Smoke test: log_decisions=False completes without error."""
    merger = Merger(_scripted("answer"), log_decisions=False)
    dr = _make_dispatch(("t1", "a"), ("t2", "b"))
    result = _run(merger.merge(dr, "prompt"))
    assert result.final_answer == "answer"


# ---------------------------------------------------------------------------
# N-node synthesis — LLM called exactly once regardless of output count
# ---------------------------------------------------------------------------

def test_n_node_llm_called_once():
    llm = _scripted("combined answer")
    merger = Merger(llm, log_decisions=False)
    dr = DispatchResult(task_outputs={f"t{i}": f"output {i}" for i in range(1, 6)})

    result = _run(merger.merge(dr, "big request"))

    assert llm.calls == 1
    assert result.final_answer == "combined answer"
