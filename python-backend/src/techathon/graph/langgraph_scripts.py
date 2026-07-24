"""Local LangGraph runtimes for planner, domain agents, and merger.

These scripts replace external Qi/Leo orchestrations with in-process graphs.
Each runtime exposes the same ``LLMClient`` contract used in the pipeline.

LLM behavior:
- If ``OPENAI_API_KEY`` is set and ``openai`` is installed, synthesis nodes
  use that model (default: ``gpt-4o-mini`` via ``TECHATHON_LLM_MODEL``).
- Otherwise the graph falls back to deterministic tool-based synthesis.
"""

from __future__ import annotations

import ast
import json
import os
import re
from typing import Any, Callable, Literal, TypedDict

from techathon.schemas import Domain

try:
    from langgraph.graph import END, START, StateGraph

    _LANGGRAPH_AVAILABLE = True
except Exception:  # pragma: no cover - optional dependency path
    END = START = None  # type: ignore[assignment]
    StateGraph = None  # type: ignore[assignment]
    _LANGGRAPH_AVAILABLE = False


# -----------------------------
# Shared LLM resolver
# -----------------------------


def get_active_llm_model() -> str:
    """Return the active model identifier used by LangGraph synth nodes."""
    configured = (os.getenv("TECHATHON_LLM_MODEL") or os.getenv("OPENAI_MODEL") or "gpt-4o-mini").strip()
    if not configured:
        configured = "gpt-4o-mini"
    if _openai_client_available():
        return configured
    return "heuristic-fallback"


def _openai_client_available() -> bool:
    key = (os.getenv("OPENAI_API_KEY") or "").strip()
    if not key:
        return False
    try:
        import openai  # noqa: F401

        return True
    except Exception:
        return False


async def _llm_complete(system: str, prompt: str) -> str | None:
    """Call an OpenAI-compatible model when configured, else return None."""
    if not _openai_client_available():
        return None

    from openai import AsyncOpenAI

    model = (os.getenv("TECHATHON_LLM_MODEL") or os.getenv("OPENAI_MODEL") or "gpt-4o-mini").strip()
    base_url = (os.getenv("OPENAI_BASE_URL") or "").strip() or None
    client = AsyncOpenAI(api_key=os.environ["OPENAI_API_KEY"], base_url=base_url)

    response = await client.responses.create(
        model=model,
        input=[
            {"role": "system", "content": system},
            {"role": "user", "content": prompt},
        ],
        temperature=0.2,
    )

    text = getattr(response, "output_text", "")
    if text and text.strip():
        return text.strip()

    # Fallback extraction for SDK variants where output_text is empty.
    chunks: list[str] = []
    for item in getattr(response, "output", []) or []:
        for content in getattr(item, "content", []) or []:
            if getattr(content, "type", "") == "output_text":
                val = getattr(content, "text", "")
                if val:
                    chunks.append(val)
    joined = "\n".join(chunks).strip()
    return joined or None


# -----------------------------
# Intent segment/classify helpers
# -----------------------------

_DOMAIN_KEYWORDS: dict[Domain, tuple[str, ...]] = {
    Domain.DATA_QUERY: ("sql", "database", "query", "table", "price", "revenue", "sales", "kpi", "metric"),
    Domain.DOC_QA: ("pdf", "document", "file", "appendix", "uploaded", "attachment", "summarize this pdf"),
    Domain.WEB_RETRIEVAL: ("web", "internet", "latest", "news", "today", "current", "search", "recent"),
    Domain.CODE: ("code", "python", "javascript", "typescript", "function", "class", "api", "debug", "refactor"),
    Domain.COMPUTE_REASON: ("calculate", "compute", "equation", "math", "percentage", "forecast", "estimate"),
    Domain.CONTENT_GEN: ("write", "draft", "email", "summary", "report", "blog", "content"),
}


def _split_clauses(prompt: str) -> list[str]:
    parts = [p.strip() for p in re.split(r"(?:\band\b|\bthen\b|;|\n)", prompt, flags=re.IGNORECASE)]
    parts = [p for p in parts if p]
    return parts or [prompt.strip()]


def _domain_scores(text: str) -> dict[Domain, float]:
    lower = text.lower()
    scores: dict[Domain, float] = {d: 0.0 for d in Domain}
    for domain, kws in _DOMAIN_KEYWORDS.items():
        matched = sum(1 for kw in kws if kw in lower)
        if matched:
            scores[domain] = 0.35 + min(0.6, 0.12 * matched)
    if all(v == 0.0 for d, v in scores.items() if d is not Domain.GENERAL):
        scores[Domain.GENERAL] = 0.7
    else:
        scores[Domain.GENERAL] = 0.15
    return scores


def _pick_domain(text: str) -> tuple[Domain, str, float]:
    scores = _domain_scores(text)
    ordered = sorted(scores.items(), key=lambda x: x[1], reverse=True)
    top_domain, top_score = ordered[0]
    second_score = ordered[1][1] if len(ordered) > 1 else 0.0
    ambiguity = "high" if top_score - second_score < 0.12 else "low"
    return top_domain, ambiguity, min(0.95, max(0.4, top_score))


def _build_segment_output(prompt: str) -> dict[str, Any]:
    clauses = _split_clauses(prompt)
    return {
        "clause_count": len(clauses),
        "Clauses": [{"Clause_id": f"c{i}", "text": text} for i, text in enumerate(clauses, start=1)],
    }


def _parse_classifier_prompt(prompt: str) -> tuple[str, list[tuple[str, str]]]:
    original = prompt
    items: list[tuple[str, str]] = []
    for line in prompt.splitlines():
        line = line.strip()
        if line.lower().startswith("original prompt:"):
            original = line.split(":", 1)[1].strip().strip('"')
        if line.startswith("-") and ":" in line:
            left, right = line[1:].split(":", 1)
            cid = left.strip()
            text = right.strip().strip('"')
            if cid and text:
                items.append((cid, text))
    if not items:
        clauses = _split_clauses(original)
        items = [(f"c{i}", c) for i, c in enumerate(clauses, start=1)]
    return original, items


def _build_classifier_output(prompt: str) -> dict[str, Any]:
    _original, clauses = _parse_classifier_prompt(prompt)
    intents: list[dict[str, str]] = []
    for cid, text in clauses:
        domain, ambiguity, _score = _pick_domain(text)
        intents.append(
            {
                "Clause_id": cid,
                "domain": domain.value,
                "ambiguity_level": ambiguity,
                "rationale": "langgraph-local-domain-heuristic",
            }
        )
    return {"intent_count": len(intents), "intents": intents}


# -----------------------------
# Planner graph
# -----------------------------

class _PlannerState(TypedDict):
    raw_prompt: str
    payload: dict[str, Any]
    intents: list[dict[str, Any]]
    nodes: list[dict[str, Any]]


def _parse_planner_input(message_json: str) -> dict[str, Any]:
    try:
        payload = json.loads(message_json)
        if isinstance(payload, dict):
            return payload
    except Exception:
        pass
    return {"user_request": message_json, "detected_intents": []}


def _planner_seed_nodes(intents: list[dict[str, Any]], user_request: str) -> list[dict[str, Any]]:
    if not intents:
        return [
            {
                "id": "t1",
                "agent": "general",
                "task": user_request,
                "deps": [],
                "complexity": "medium",
            }
        ]

    nodes: list[dict[str, Any]] = []
    for idx, item in enumerate(intents, start=1):
        nodes.append(
            {
                "id": f"t{idx}",
                "agent": str(item.get("agent") or "general"),
                "task": str(item.get("text") or user_request),
                "deps": [],
                "complexity": "medium",
            }
        )

    if len(nodes) > 1:
        nodes.append(
            {
                "id": f"t{len(nodes) + 1}",
                "agent": "content_gen",
                "task": "Synthesize upstream findings into one coherent response.",
                "deps": [n["id"] for n in nodes],
                "complexity": "medium",
            }
        )
    return nodes


async def _planner_graph(message_json: str) -> dict[str, Any]:
    payload = _parse_planner_input(message_json)
    user_request = str(payload.get("user_request") or "").strip() or "Handle user request"
    intents = list(payload.get("detected_intents") or [])

    if not _LANGGRAPH_AVAILABLE:
        return {"nodes": _planner_seed_nodes(intents, user_request)}

    graph = StateGraph(_PlannerState)

    def _extract(state: _PlannerState) -> dict[str, Any]:
        raw_payload = _parse_planner_input(state["raw_prompt"])
        return {
            "payload": raw_payload,
            "intents": list(raw_payload.get("detected_intents") or []),
        }

    def _plan_tools(state: _PlannerState) -> dict[str, Any]:
        request = str(state["payload"].get("user_request") or "").strip() or "Handle user request"
        return {"nodes": _planner_seed_nodes(state.get("intents", []), request)}

    graph.add_node("extract", _extract)
    graph.add_node("plan_tools", _plan_tools)
    graph.add_edge(START, "extract")
    graph.add_edge("extract", "plan_tools")
    graph.add_edge("plan_tools", END)

    compiled = graph.compile()
    result = compiled.invoke({"raw_prompt": message_json, "payload": {}, "intents": [], "nodes": []})
    return {"nodes": list(result.get("nodes") or [])}


# -----------------------------
# Domain-agent tool graphs
# -----------------------------

class _AgentState(TypedDict):
    task: str
    upstream: dict[str, str]
    tool_results: list[str]
    draft: str


def _parse_agent_payload(message_json: str) -> tuple[str, dict[str, str]]:
    try:
        payload = json.loads(message_json)
        if isinstance(payload, dict):
            task = str(payload.get("task") or "")
            upstream_raw = payload.get("upstream_outputs") or {}
            if isinstance(upstream_raw, dict):
                upstream = {str(k): str(v) for k, v in upstream_raw.items()}
            else:
                upstream = {}
            return task, upstream
    except Exception:
        pass
    return message_json, {}


def _extract_numbers(text: str) -> list[float]:
    values: list[float] = []
    for token in re.findall(r"[-+]?\d*\.?\d+", text):
        try:
            values.append(float(token))
        except ValueError:
            continue
    return values


def _tool_entity_scan(task: str, upstream: dict[str, str]) -> str:
    tickers = sorted(set(re.findall(r"\b[A-Z]{2,5}\b", task)))
    nums = _extract_numbers(task + " " + " ".join(upstream.values()))
    return f"entity_scan: tickers={tickers or ['none']}, numeric_values={nums or ['none']}"


def _tool_data_query(task: str, upstream: dict[str, str]) -> str:
    keywords = [w for w in ["price", "revenue", "growth", "sales", "margin"] if w in task.lower()]
    cols = ", ".join(keywords or ["metric", "value"])
    sql = f"SELECT {cols} FROM analytics_table WHERE request = :task LIMIT 20;"
    return f"data_query_tool: proposed_sql={sql}"


def _tool_web_retrieval(task: str, upstream: dict[str, str]) -> str:
    queries = [
        f"latest update: {task[:80]}",
        f"official source: {task[:80]}",
    ]
    return "web_retrieval_tool: " + " | ".join(queries)


def _tool_code_scaffold(task: str, upstream: dict[str, str]) -> str:
    language = "python" if "python" in task.lower() else "typescript"
    if language == "python":
        snippet = "def solve(input_data):\n    # TODO: implement\n    return input_data"
    else:
        snippet = "export function solve(inputData: string): string {\n  // TODO: implement\n  return inputData;\n}"
    return f"code_scaffold_tool ({language}):\n{snippet}"


def _safe_eval_expression(task: str) -> str:
    match = re.search(r"([-+/*()\d\s\.]{5,})", task)
    if not match:
        return "compute_tool: no arithmetic expression detected"
    expr = match.group(1).strip()
    try:
        tree = ast.parse(expr, mode="eval")
    except Exception:
        return f"compute_tool: could not parse expression `{expr}`"

    allowed_nodes = (
        ast.Expression,
        ast.BinOp,
        ast.UnaryOp,
        ast.Constant,
        ast.Add,
        ast.Sub,
        ast.Mult,
        ast.Div,
        ast.Pow,
        ast.Mod,
        ast.USub,
        ast.UAdd,
        ast.Load,
    )
    if not all(isinstance(node, allowed_nodes) for node in ast.walk(tree)):
        return "compute_tool: blocked unsafe expression"

    try:
        result = eval(compile(tree, "<expr>", "eval"), {"__builtins__": {}}, {})
        return f"compute_tool: {expr} = {result}"
    except Exception as exc:
        return f"compute_tool: evaluation failed ({exc})"


def _tool_doc_qa(task: str, upstream: dict[str, str]) -> str:
    if not upstream:
        return "doc_qa_tool: no upstream document snippets provided"
    best = max(upstream.items(), key=lambda kv: len(kv[1]))
    snippet = best[1][:280].replace("\n", " ")
    return f"doc_qa_tool: top_context_from={best[0]} snippet={snippet}"


def _tool_content_outline(task: str, upstream: dict[str, str]) -> str:
    bullets = [
        "1) Objective",
        "2) Key findings",
        "3) Recommended action",
    ]
    if upstream:
        bullets.append("4) Evidence from dependencies")
    return "content_outline_tool: " + " | ".join(bullets)


def _tool_general_router(task: str, upstream: dict[str, str]) -> str:
    return f"general_tool: task_length={len(task)}, upstream_refs={len(upstream)}"


_AGENT_TO_TOOLS: dict[str, tuple[Callable[[str, dict[str, str]], str], ...]] = {
    "data_query": (_tool_entity_scan, _tool_data_query),
    "web_retrieval": (_tool_entity_scan, _tool_web_retrieval),
    "code": (_tool_entity_scan, _tool_code_scaffold),
    "compute_reason": (_tool_entity_scan, _safe_eval_expression),
    "doc_qa": (_tool_entity_scan, _tool_doc_qa),
    "content_gen": (_tool_entity_scan, _tool_content_outline),
    "general": (_tool_entity_scan, _tool_general_router),
}


async def _synthesize_agent_output(agent_name: str, task: str, tool_results: list[str], upstream: dict[str, str]) -> str:
    tool_blob = "\n".join(f"- {line}" for line in tool_results)
    upstream_blob = "\n".join(f"- {k}: {v[:180]}" for k, v in upstream.items()) or "- none"
    prompt = (
        f"Agent: {agent_name}\n"
        f"Task: {task}\n\n"
        f"Tool outputs:\n{tool_blob}\n\n"
        f"Upstream outputs:\n{upstream_blob}\n"
    )
    system = (
        "You are a specialized workflow agent. Produce a concise, actionable answer "
        "grounded only in provided tool outputs and upstream context."
    )
    llm_answer = await _llm_complete(system, prompt)
    if llm_answer:
        return llm_answer

    merged = " ".join(tool_results)
    context_note = f" Used {len(upstream)} upstream dependencies." if upstream else ""
    return f"[{agent_name}] {merged}{context_note}".strip()


async def _run_agent_graph(agent_name: str, message_json: str) -> str:
    task, upstream = _parse_agent_payload(message_json)
    tools = _AGENT_TO_TOOLS.get(agent_name, _AGENT_TO_TOOLS["general"])

    if not _LANGGRAPH_AVAILABLE:
        tool_results = [tool(task, upstream) for tool in tools]
        return await _synthesize_agent_output(agent_name, task, tool_results, upstream)

    graph = StateGraph(_AgentState)

    def _run_tools(state: _AgentState) -> dict[str, Any]:
        results = [tool(state["task"], state["upstream"]) for tool in tools]
        return {"tool_results": results}

    async def _synthesize(state: _AgentState) -> dict[str, Any]:
        answer = await _synthesize_agent_output(
            agent_name,
            state["task"],
            list(state.get("tool_results", [])),
            state["upstream"],
        )
        return {"draft": answer}

    graph.add_node("run_tools", _run_tools)
    graph.add_node("synthesize", _synthesize)
    graph.add_edge(START, "run_tools")
    graph.add_edge("run_tools", "synthesize")
    graph.add_edge("synthesize", END)

    compiled = graph.compile()
    result = await compiled.ainvoke({"task": task, "upstream": upstream, "tool_results": [], "draft": ""})
    return str(result.get("draft") or "")


# -----------------------------
# Merger graph
# -----------------------------

class _MergerState(TypedDict):
    raw_prompt: str
    user_request: str
    task_outputs: dict[str, str]
    answer: str


def _parse_merge_input(message_json: str) -> tuple[str, dict[str, str]]:
    try:
        payload = json.loads(message_json)
        if isinstance(payload, dict):
            user_request = str(payload.get("user_request") or "")
            outputs_raw = payload.get("task_outputs") or {}
            outputs = {str(k): str(v) for k, v in outputs_raw.items()} if isinstance(outputs_raw, dict) else {}
            return user_request, outputs
    except Exception:
        pass
    return "", {"t1": message_json}


async def _run_merger_graph(message_json: str) -> str:
    user_request, outputs = _parse_merge_input(message_json)
    merged_evidence = "\n".join(f"- {nid}: {text}" for nid, text in outputs.items()) or "- none"
    prompt = (
        f"User request: {user_request}\n\n"
        f"Agent outputs:\n{merged_evidence}\n\n"
        "Return one coherent, concise final answer."
    )

    if not _LANGGRAPH_AVAILABLE:
        llm_answer = await _llm_complete("You merge multi-agent responses.", prompt)
        if llm_answer:
            return llm_answer
        return f"Final response based on LangGraph pipeline execution.\n\n{merged_evidence}"

    graph = StateGraph(_MergerState)

    def _extract(state: _MergerState) -> dict[str, Any]:
        req, task_out = _parse_merge_input(state["raw_prompt"])
        return {"user_request": req, "task_outputs": task_out}

    async def _synthesize(state: _MergerState) -> dict[str, Any]:
        evidence = "\n".join(f"- {nid}: {text}" for nid, text in state["task_outputs"].items()) or "- none"
        merged_prompt = (
            f"User request: {state['user_request']}\n\n"
            f"Agent outputs:\n{evidence}\n\n"
            "Provide one final response with clear structure."
        )
        llm_answer = await _llm_complete("You merge multi-agent responses.", merged_prompt)
        if llm_answer:
            return {"answer": llm_answer}
        return {"answer": f"Final response based on LangGraph pipeline execution.\n\n{evidence}"}

    graph.add_node("extract", _extract)
    graph.add_node("synthesize", _synthesize)
    graph.add_edge(START, "extract")
    graph.add_edge("extract", "synthesize")
    graph.add_edge("synthesize", END)

    compiled = graph.compile()
    result = await compiled.ainvoke({"raw_prompt": message_json, "user_request": "", "task_outputs": {}, "answer": ""})
    return str(result.get("answer") or "")


# -----------------------------
# LLMClient adapters
# -----------------------------

class LangGraphSegmenterClient:
    """In-process segmenter client compatible with ``LLMClient``."""

    async def structured(self, prompt: str, schema: dict, *, system: str | None = None) -> dict:
        return _build_segment_output(prompt)


class LangGraphClassifierClient:
    """In-process clause classifier client compatible with ``LLMClient``."""

    async def structured(self, prompt: str, schema: dict, *, system: str | None = None) -> dict:
        return _build_classifier_output(prompt)


class LangGraphPlannerClient:
    """Planner runtime using a LangGraph workflow and decomposition tools."""

    async def structured(self, prompt: str, schema: dict, *, system: str | None = None) -> dict:
        return await _planner_graph(prompt)


class LangGraphAgentClient:
    """Domain-specific runtime using LangGraph toolchains per agent."""

    def __init__(self, agent_name: str):
        self.agent_name = agent_name

    async def structured(self, prompt: str, schema: dict, *, system: str | None = None) -> dict:
        answer = await _run_agent_graph(self.agent_name, prompt)
        return {"output": answer}


class LangGraphMergerClient:
    """Merger runtime using a LangGraph synthesis workflow."""

    async def structured(self, prompt: str, schema: dict, *, system: str | None = None) -> dict:
        answer = await _run_merger_graph(prompt)
        return {"answer": answer}
