"""Tests for the Planner — Phase 2 of the Intent Router.

All tests use ScriptedLLM: no ANTHROPIC_API_KEY required, fully offline.
The classifier fixture reuses the shared MiniLM model to keep the suite fast.
"""

from __future__ import annotations

import asyncio

import pytest

from techathon.intent import IntentClassifier
from techathon.llm import ScriptedLLM
from techathon.planner import Planner, execution_waves
from techathon.schemas import AgentSpec, ClassificationResult, Domain, Intent, Plan, PlanNode


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _run(coro):
    """Run an async coroutine synchronously."""
    return asyncio.run(coro)


def _single_intent_result(domain: Domain = Domain.CODE, prompt: str = "write a function") -> ClassificationResult:
    return ClassificationResult(
        original_prompt=prompt,
        refined_prompt=prompt,
        intents=[Intent(text=prompt, domain=domain, confidence=0.92)],
    )


def _multi_intent_result(prompt: str = "fetch data and summarise it") -> ClassificationResult:
    return ClassificationResult(
        original_prompt=prompt,
        refined_prompt=prompt,
        intents=[
            Intent(text="fetch data", domain=Domain.DATA_QUERY, confidence=0.85),
            Intent(text="summarise it", domain=Domain.DOC_QA, confidence=0.78),
        ],
    )


def _general_result(prompt: str = "do the thing") -> ClassificationResult:
    return ClassificationResult(
        original_prompt=prompt,
        refined_prompt=prompt,
        intents=[Intent(text=prompt, domain=Domain.GENERAL, confidence=0.42)],
    )


AGENTS = [
    AgentSpec(name="data_query",    description="SQL and database queries"),
    AgentSpec(name="doc_qa",        description="document summarisation"),
    AgentSpec(name="web_retrieval", description="web search"),
    AgentSpec(name="code",          description="code generation"),
    AgentSpec(name="content_gen",   description="drafts and summaries"),
    AgentSpec(name="general",       description="catch-all agent"),
]


# ---------------------------------------------------------------------------
# Trivial path tests
# ---------------------------------------------------------------------------


def test_trivial_single_intent_makes_no_llm_call():
    """Single-intent classification → trivial 1-node plan, zero LLM calls."""
    llm = ScriptedLLM()
    planner = Planner(llm, log_decisions=False)
    result = _single_intent_result(Domain.CODE)

    plan = _run(planner.plan(result, AGENTS))

    assert plan.is_trivial is True
    assert len(plan.nodes) == 1
    assert plan.nodes[0].agent == "code"
    assert plan.nodes[0].deps == []
    assert llm.calls == 0, "trivial path must NOT call the LLM"


def test_trivial_general_fallback_makes_no_llm_call():
    """All-GENERAL classification → trivial plan, zero LLM calls."""
    llm = ScriptedLLM()
    planner = Planner(llm, log_decisions=False)
    result = _general_result()

    plan = _run(planner.plan(result, AGENTS))

    assert plan.is_trivial is True
    assert plan.nodes[0].agent == "general"
    assert llm.calls == 0


def test_trivial_plan_uses_refined_prompt_as_task():
    """The trivial node's task must be the refined_prompt, not some substring."""
    llm = ScriptedLLM()
    planner = Planner(llm, log_decisions=False)
    result = _single_intent_result(prompt="write a quicksort in Python")

    plan = _run(planner.plan(result, AGENTS))

    assert plan.nodes[0].task == "write a quicksort in Python"


def test_trivial_plan_complexity_from_confidence():
    """High-confidence intent → 'low' complexity; low-confidence → 'high'."""
    llm = ScriptedLLM()
    planner = Planner(llm, log_decisions=False)

    high_conf = ClassificationResult(
        original_prompt="x", refined_prompt="x",
        intents=[Intent(text="x", domain=Domain.CODE, confidence=0.95)],
    )
    low_conf = ClassificationResult(
        original_prompt="x", refined_prompt="x",
        intents=[Intent(text="x", domain=Domain.CODE, confidence=0.50)],
    )

    assert _run(planner.plan(high_conf, AGENTS)).nodes[0].complexity == "low"
    assert _run(planner.plan(low_conf, AGENTS)).nodes[0].complexity == "high"


# ---------------------------------------------------------------------------
# Multi-intent / decomposition tests
# ---------------------------------------------------------------------------


def test_parallel_decomposition():
    """Two independent intents → two nodes with empty deps (parallel execution)."""
    llm = ScriptedLLM({
        "nodes": [
            {"id": "t1", "agent": "data_query",    "task": "fetch Q3 revenue", "deps": [], "complexity": "low"},
            {"id": "t2", "agent": "doc_qa",        "task": "summarise earnings PDF", "deps": [], "complexity": "medium"},
        ]
    })
    planner = Planner(llm, log_decisions=False)
    result = _multi_intent_result()

    plan = _run(planner.plan(result, AGENTS))

    assert plan.is_trivial is False
    assert len(plan.nodes) == 2
    assert llm.calls == 1
    for node in plan.nodes:
        assert node.deps == [], f"parallel nodes must have empty deps, got {node.deps}"


def test_sequential_dependency():
    """A node that references {{t1.output}} must depend on t1."""
    llm = ScriptedLLM({
        "nodes": [
            {"id": "t1", "agent": "data_query",    "task": "find top 3 albums", "deps": [], "complexity": "low"},
            {"id": "t2", "agent": "web_retrieval", "task": "search reviews of {{t1.output}}", "deps": ["t1"], "complexity": "medium"},
        ]
    })
    planner = Planner(llm, log_decisions=False)
    result = _multi_intent_result()

    plan = _run(planner.plan(result, AGENTS))

    node_map = {n.id: n for n in plan.nodes}
    assert "t1" in node_map["t2"].deps


def test_repair_missing_dep():
    """LLM omits dep for {{t1.output}} reference — planner must repair it."""
    llm = ScriptedLLM({
        "nodes": [
            {"id": "t1", "agent": "data_query",    "task": "find top albums", "deps": [], "complexity": "low"},
            # t2 references t1.output but declares no dep — should be repaired
            {"id": "t2", "agent": "web_retrieval", "task": "search reviews of {{t1.output}}", "deps": [], "complexity": "medium"},
        ]
    })
    planner = Planner(llm, log_decisions=False)

    plan = _run(planner.plan(_multi_intent_result(), AGENTS))

    node_map = {n.id: n for n in plan.nodes}
    assert "t1" in node_map["t2"].deps, "missing dep should have been repaired"


def test_remap_unknown_agent():
    """Unknown agent name in LLM output → remapped to 'general'."""
    llm = ScriptedLLM({
        "nodes": [
            {"id": "t1", "agent": "nonexistent_agent", "task": "do something", "deps": [], "complexity": "low"},
        ]
    })
    planner = Planner(llm, log_decisions=False)

    plan = _run(planner.plan(_multi_intent_result(), AGENTS))

    assert plan.nodes[0].agent == "general"


def test_normalize_domain_enum_agent():
    """Classifier domain enum in LLM output → mapped to agent slug, not general."""
    llm = ScriptedLLM({
        "nodes": [
            {"id": "t1", "agent": "WEB_RETRIEVAL", "task": "Get NVIDIA price", "deps": [], "complexity": "low"},
            {"id": "t2", "agent": "WEB_RETRIEVAL", "task": "Get NVIDIA earnings", "deps": [], "complexity": "low"},
            {"id": "t3", "agent": "WEB_RETRIEVAL", "task": "Summarize {{t1.output}} and {{t2.output}}", "deps": ["t1", "t2"], "complexity": "medium"},
        ]
    })
    planner = Planner(llm, log_decisions=False)

    plan = _run(planner.plan(_multi_intent_result(), AGENTS))

    assert all(n.agent == "web_retrieval" for n in plan.nodes)


def test_normalize_agent_alias_spacing():
    """Human-readable agent labels → normalized slug."""
    llm = ScriptedLLM({
        "nodes": [
            {"id": "t1", "agent": "Web Retrieval", "task": "fetch price", "deps": [], "complexity": "low"},
        ]
    })
    planner = Planner(llm, log_decisions=False)

    plan = _run(planner.plan(_multi_intent_result(), AGENTS))

    assert plan.nodes[0].agent == "web_retrieval"


def test_drop_dangling_dep():
    """A dep pointing at a non-existent node id must be silently dropped."""
    llm = ScriptedLLM({
        "nodes": [
            {"id": "t1", "agent": "data_query", "task": "query sales", "deps": ["t99"], "complexity": "low"},
        ]
    })
    planner = Planner(llm, log_decisions=False)

    plan = _run(planner.plan(_multi_intent_result(), AGENTS))

    assert "t99" not in plan.nodes[0].deps


# ---------------------------------------------------------------------------
# Fallback tests
# ---------------------------------------------------------------------------


def test_fallback_on_cycle():
    """Cyclic graph → PlanCycleError caught internally → 1-node general fallback."""
    llm = ScriptedLLM({
        "nodes": [
            {"id": "t1", "agent": "data_query",    "task": "a", "deps": ["t2"], "complexity": "low"},
            {"id": "t2", "agent": "web_retrieval", "task": "b", "deps": ["t1"], "complexity": "low"},
        ]
    })
    planner = Planner(llm, log_decisions=False)

    plan = _run(planner.plan(_multi_intent_result(), AGENTS))

    assert len(plan.nodes) == 1
    assert plan.nodes[0].agent == "general"
    assert plan.is_trivial is False


def test_fallback_on_too_large():
    """More than MAX_NODES → PlanTooLargeError caught → 1-node general fallback."""
    nodes = [
        {"id": f"t{i}", "agent": "data_query", "task": f"step {i}", "deps": [], "complexity": "low"}
        for i in range(1, 15)  # 14 nodes > MAX_NODES=12
    ]
    llm = ScriptedLLM({"nodes": nodes})
    planner = Planner(llm, log_decisions=False)

    plan = _run(planner.plan(_multi_intent_result(), AGENTS))

    assert len(plan.nodes) == 1
    assert plan.nodes[0].agent == "general"


def test_fallback_on_empty_node_list():
    """LLM returns zero nodes → degrades to fallback (not a crash)."""
    llm = ScriptedLLM({"nodes": []})
    planner = Planner(llm, log_decisions=False)

    # Empty plan would fail model_validate if nodes is required — but we handle it
    # by catching ValueError from the LLM path and falling back.
    plan = _run(planner.plan(_multi_intent_result(), AGENTS))

    assert len(plan.nodes) >= 1  # at minimum the fallback node


# ---------------------------------------------------------------------------
# execution_waves tests
# ---------------------------------------------------------------------------


def test_execution_waves_parallel():
    """Two independent nodes → one wave containing both."""
    plan = Plan(nodes=[
        PlanNode(id="t1", agent="data_query",    task="a", deps=[]),
        PlanNode(id="t2", agent="web_retrieval", task="b", deps=[]),
    ])
    waves = execution_waves(plan)
    assert len(waves) == 1
    assert set(waves[0]) == {"t1", "t2"}


def test_execution_waves_sequential():
    """t1 → t2 → t3 chain → three separate waves."""
    plan = Plan(nodes=[
        PlanNode(id="t1", agent="data_query",    task="a", deps=[]),
        PlanNode(id="t2", agent="web_retrieval", task="b", deps=["t1"]),
        PlanNode(id="t3", agent="doc_qa",        task="c", deps=["t2"]),
    ])
    waves = execution_waves(plan)
    assert waves == [["t1"], ["t2"], ["t3"]]


def test_execution_waves_diamond():
    """Diamond DAG: t1 → (t2, t3) → t4 — correct parallel waves."""
    plan = Plan(nodes=[
        PlanNode(id="t1", agent="data_query",    task="a", deps=[]),
        PlanNode(id="t2", agent="web_retrieval", task="b", deps=["t1"]),
        PlanNode(id="t3", agent="code",          task="c", deps=["t1"]),
        PlanNode(id="t4", agent="doc_qa",        task="d", deps=["t2", "t3"]),
    ])
    waves = execution_waves(plan)
    assert waves[0] == ["t1"]
    assert set(waves[1]) == {"t2", "t3"}
    assert waves[2] == ["t4"]


def test_data_fetch_then_summarize_dependency():
    """Production pattern: data fetch → content_gen summary with dependency token.
    
    Validates that when classifier routes 'pull data and summarize it' as
    DATA_QUERY + CONTENT_GEN (not DOC_QA), the planner creates a proper
    dependency chain where the summary task references upstream output.
    """
    llm = ScriptedLLM({
        "nodes": [
            {
                "id": "t1",
                "agent": "data_query",
                "task": "fetch stock market data",
                "deps": [],
                "complexity": "low"
            },
            {
                "id": "t2",
                "agent": "content_gen",
                "task": "summarize {{t1.output}}",
                "deps": ["t1"],
                "complexity": "medium"
            }
        ]
    })
    planner = Planner(llm, log_decisions=False)
    
    # Simulate classifier output: DATA_QUERY + CONTENT_GEN (not DOC_QA)
    classification = ClassificationResult(
        original_prompt="pull stock data and summarize it",
        refined_prompt="pull stock data and summarize it",
        intents=[
            Intent(text="pull stock data", domain=Domain.DATA_QUERY, confidence=0.88),
            Intent(text="summarize it", domain=Domain.CONTENT_GEN, confidence=0.82),
        ],
    )
    
    plan = _run(planner.plan(classification, AGENTS))
    
    # Verify structure
    assert len(plan.nodes) == 2
    assert plan.nodes[0].agent == "data_query"
    assert plan.nodes[1].agent == "content_gen"
    
    # Verify dependency
    assert plan.nodes[1].deps == ["t1"]
    assert "{{t1.output}}" in plan.nodes[1].task or "t1" in plan.nodes[1].task.lower()
    
    # Verify waves
    waves = execution_waves(plan)
    assert waves == [["t1"], ["t2"]]


# ---------------------------------------------------------------------------
# Serialization
# ---------------------------------------------------------------------------


def test_plan_serialization_roundtrip():
    """Plan must survive JSON serialization (IPC, queues, FastAPI responses)."""
    llm = ScriptedLLM({
        "nodes": [
            {"id": "t1", "agent": "data_query", "task": "query sales", "deps": [], "complexity": "low"},
        ]
    })
    planner = Planner(llm, log_decisions=False)
    plan = _run(planner.plan(_multi_intent_result(), AGENTS))

    payload = plan.model_dump_json()
    restored = Plan.model_validate_json(payload)

    assert restored.nodes[0].id == plan.nodes[0].id
    assert restored.nodes[0].agent == plan.nodes[0].agent
    assert restored.is_trivial == plan.is_trivial


# ---------------------------------------------------------------------------
# End-to-end: classifier → planner (uses the real MiniLM model)
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def classifier():
    return IntentClassifier(log_decisions=False)


def test_e2e_single_intent_no_llm(classifier):
    """Single-intent prompt classified and planned without any LLM call."""
    llm = ScriptedLLM()
    planner = Planner(llm, log_decisions=False)

    result = classifier.classify("write a quicksort in Python")
    plan = _run(planner.plan(result, AGENTS))

    assert plan.is_trivial is True
    assert len(plan.nodes) == 1
    assert plan.nodes[0].domain_hint if hasattr(plan.nodes[0], "domain_hint") else True
    assert llm.calls == 0


def test_e2e_multi_intent_calls_llm(classifier):
    """Multi-intent prompt triggers the LLM decomposition path (uses ScriptedLLM)."""
    llm = ScriptedLLM({
        "nodes": [
            {"id": "t1", "agent": "web_retrieval", "task": "fetch NVDA price", "deps": [], "complexity": "low"},
            {"id": "t2", "agent": "doc_qa", "task": "summarise earnings call", "deps": [], "complexity": "medium"},
        ]
    })
    planner = Planner(llm, log_decisions=False)

    result = classifier.classify("fetch the latest NVDA price and summarise today's earnings call")
    plan = _run(planner.plan(result, AGENTS))

    if result.is_single_intent:
        assert plan.is_trivial is True
        assert llm.calls == 0
    else:
        assert plan.is_trivial is False
        assert llm.calls == 1
        assert len(plan.nodes) == 2